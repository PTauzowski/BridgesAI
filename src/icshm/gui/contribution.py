"""WP6-A: exact pixel <-> Gaussian contribution decomposition of the FROZEN renderer.

DIAGNOSTIC ONLY. Nothing here changes a model, the renderer, an exported image or a metric.
Every quantity is derived from the frozen render call itself and is checked against that call's
output before it is shown; a decomposition that does not reproduce the frozen render is refused
(`DecompositionError`), never approximated.

THE FROZEN SEMANTIC RENDERER (icshm.model.semantic_render.rasterize_semantic, gsplat 1.5.3,
packed, classic, no gsplat background), for pixel p with centre (x + 0.5, y + 0.5):

    P_i        = softmax(z_i / temperature)                               per-Gaussian class probabilities
    sigma_i(p) = 0.5 (a_i dx^2 + c_i dy^2) + b_i dx dy,  (dx, dy) = mean2d_i - p,  conic_i = (a_i, b_i, c_i)
    alpha_i(p) = min(0.999, o_i exp(-sigma_i(p)))      o_i = projected opacity (= sigmoid(opacity_logit_i))
    Gaussian i is SKIPPED at p if sigma_i(p) < 0 or alpha_i(p) < 1/255
    Gaussians are visited in gsplat's per-tile depth order (the tile's `flatten_ids` range);
    T_1 = 1,  T_{j+1} = T_j (1 - alpha_j);  compositing STOPS before the first j with T_{j+1} <= 1e-4
    w_i(p)     = alpha_i(p) T_i(p)                          compositing weight (0 if skipped / after stop)
    acc(p)     = sum_i w_i(p) P_i                           gsplat render_colors
    v(p)       = acc(p) + e_bg T_final(p),   T_final = 1 - render_alpha      (composite_background)
    q(p)       = clamp_min(v(p), eps) / sum_k clamp_min(v_k(p), eps)          (clamp_and_renormalize)
    class(p)   = argmax_k q_k(p)

So the EXACT additive decomposition of the pre-normalization vector is

    v_k(p) = sum_i  w_i(p) P_ik   +   [k == background] T_final(p)
             '---- c_ik(p) ----'       '---- background component ----'

with c_ik(p) >= 0. Because sum_k P_ik = 1 and sum_i w_i + T_final = 1 (telescoping), v(p) is a
distribution already and q(p) differs from v(p) only by the epsilon clamp (sum_k clamp_min(v, eps) =
1 up to float rounding). Every share reported here is c_ik(p) / v_k(p); the renormalization factor is
recorded with each pixel so the conversion to q-units is explicit. Model opacity o_i is NOT alpha_i(p).

WHERE THE NUMBERS COME FROM (no reimplementation of projection or tiling):
  * pixel replay -- the frozen `rasterize_semantic` / `rasterize_rgb` return gsplat's `meta`: packed
    means2d, conics, opacities, depths, gaussian_ids, isect_offsets and flatten_ids. The pixel's tile
    range of `flatten_ids` IS the depth-ordered list the CUDA kernel walks; the kernel's inner loop is
    replayed on it in float32 (the only difference is exp vs the kernel's __expf).
  * region / view integrals -- the real gsplat backward kernel: with colors = ones and
    d loss / d render = region map m(p), d loss / d color_i = sum_p m(p) w_i(p) exactly (gsplat
    RasterizeToPixels3DGSBwd: v_colors += alpha T v_render). One forward + backward per request.
  * footprints (Gaussian -> pixels) -- the real forward kernel with indicator colors
    (color_i = [i == j]): render(p) = w_j(p).
Each path is checked against the frozen output (vector, alpha, meta identity) before use.
"""

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

FORMULA_VERSION = "WP6A-CONTRIBUTION-1 (gsplat 1.5.3 packed classic; exact additive decomposition of v(p))"
GSPLAT_VERSION_AUDITED = "1.5.3"
# gsplat 1.5.3 cuda/include/Common.h and RasterizeToPixels3DGSFwd.cu -- audited, not assumed.
ALPHA_THRESHOLD = np.float32(1.0 / 255.0)
ALPHA_MAX = np.float32(0.999)
TRANSMITTANCE_STOP = np.float32(1e-4)

# Reconstruction tolerances (probability units). float32 compositing of <= a few thousand terms each
# <= 1 carries ~1e-6 absolute error; the replay's exp differs from the kernel's __expf by a few ulp.
# 1e-4 is ~100x that budget. A skipped/included Gaussian that the replay got wrong would have weight
# >= (1/255) * 1e-4 only above the stop threshold -- anything structurally wrong shows up here.
PIXEL_ATOL = 1e-4
# Region integrals come from the backward kernel, which re-derives T by division (T / (1 - alpha))
# and sums with float32 atomics over up to millions of pixels.
REGION_RTOL = 1e-3

CLASS_NAMES = {0: "background", 1: "deck", 2: "stay_cable", 3: "tower", 4: "foundation"}
MAX_REGION_CHANNELS = 16          # region maps integrated in one forward + backward
MAX_FOOTPRINT_GAUSSIANS = 16      # indicator channels in one forward
DEFAULT_GPU_BUDGET_BYTES = 6 * 2**30   # hard cap for one diagnostic pass on a 24 GB card
GPU_FREE_FRACTION = 0.5                # ... and never more than half of what is free right now


class DecompositionError(RuntimeError):
    """The decomposition did not reproduce the frozen render: nothing is shown."""


class MemoryGuardError(RuntimeError):
    """A diagnostic pass would exceed the memory guard: refused (the GUI session is protected)."""


def check_gsplat_version(gsplat_module=None) -> str:
    if gsplat_module is None:
        import gsplat as gsplat_module
    version = getattr(gsplat_module, "__version__", None)
    if version != GSPLAT_VERSION_AUDITED and not getattr(gsplat_module, "_icshm_test_stand_in", False):
        raise DecompositionError(f"the compositing constants were audited for gsplat {GSPLAT_VERSION_AUDITED}, "
                                 f"this process has {version}; refusing to attribute")
    return str(version)


# --- per-view state, built from the FROZEN render call -------------------------------------------

@dataclass
class ViewState:
    """One (model, camera) render by the frozen function plus the gsplat meta it returned."""
    key: str
    role: str                         # "semantic" (probabilities) or "rgb" (radiance)
    camera_name: str
    frame_id: int
    width: int
    height: int
    output: torch.Tensor              # semantic: frozen q [K, H, W]; rgb: frozen unclamped RGB [3, H, W]
    alpha: torch.Tensor               # [H, W] render_alphas = 1 - T_final
    gaussian_ids: torch.Tensor        # [nnz] packed row -> Gaussian index
    means2d: torch.Tensor             # [nnz, 2]
    conics: torch.Tensor              # [nnz, 3]
    opacities: torch.Tensor           # [nnz] projected opacity used by the kernel
    depths: torch.Tensor              # [nnz] camera-space z
    radii: torch.Tensor               # [nnz, 2]
    flatten_ids: torch.Tensor         # [n_isects] packed rows, tile-major then depth order
    isect_offsets: torch.Tensor       # [tile_h * tile_w]
    tile_size: int
    tile_width: int
    tile_height: int
    num_gaussians: int
    probabilities: Optional[torch.Tensor] = None   # semantic: P [N, K]
    background: Optional[torch.Tensor] = None       # semantic: one-hot [K]
    epsilon: float = 0.0
    sh_degree: Optional[int] = None
    checkpoint_sha256: str = ""
    record: dict = field(default_factory=dict)

    @property
    def num_classes(self) -> int:
        return int(self.output.shape[0])

    @property
    def class_ids(self) -> np.ndarray:
        """Pinhole class map; identical to icshm.model.semantic_render.semantic_class_ids."""
        return self.output.argmax(dim=0).to(torch.int64).cpu().numpy().astype(np.uint8)

    @property
    def n_isects(self) -> int:
        return int(self.flatten_ids.shape[0])


def _meta_state(meta: dict) -> dict:
    offsets = meta["isect_offsets"]
    if offsets.dim() != 3 or offsets.shape[0] != 1:
        raise DecompositionError(f"expected one camera's isect_offsets [1, th, tw], got {tuple(offsets.shape)}")
    if meta.get("gaussian_ids") is None:
        raise DecompositionError("the frozen backend is not packed; the audited decomposition covers packed mode only")
    return dict(gaussian_ids=meta["gaussian_ids"].detach(), means2d=meta["means2d"].detach(),
                conics=meta["conics"].detach(), opacities=meta["opacities"].detach(),
                depths=meta["depths"].detach(), radii=meta["radii"].detach(),
                flatten_ids=meta["flatten_ids"].detach(), isect_offsets=offsets.detach().reshape(-1),
                tile_size=int(meta["tile_size"]), tile_width=int(meta["tile_width"]),
                tile_height=int(meta["tile_height"]))


def semantic_view_state(loaded, normalized_camera, key: str = "") -> ViewState:
    """Call the FROZEN rasterize_semantic exactly as render_pinhole does and keep its meta."""
    from icshm.model.semantic_render import background_one_hot, class_probabilities, rasterize_semantic

    if loaded.semantic_logits is None:
        raise DecompositionError(f"{key}: this model has no semantic logits")
    check_gsplat_version()
    cfg, backend = loaded.semantic_cfg, loaded.backend_cfg
    if backend.rasterize_mode != "classic" or not backend.packed:
        raise DecompositionError("the audited decomposition covers packed + classic rasterization only")
    with torch.no_grad():
        semantic = rasterize_semantic(loaded.model, loaded.semantic_logits, normalized_camera, backend,
                                      temperature=cfg.temperature, probability_epsilon=cfg.probability_epsilon,
                                      background_id=cfg.background_id)
        probs = class_probabilities(loaded.semantic_logits, cfg.temperature)
        background = background_one_hot(probs.shape[1], cfg.background_id, device=probs.device, dtype=probs.dtype)
    return ViewState(key=key, role="semantic", camera_name=normalized_camera.image_name,
                     frame_id=int(normalized_camera.frame_id), width=int(normalized_camera.width),
                     height=int(normalized_camera.height), output=semantic.probabilities.detach(),
                     alpha=semantic.alpha.detach(), num_gaussians=int(loaded.model.means.shape[0]),
                     probabilities=probs.detach(), background=background, epsilon=float(cfg.probability_epsilon),
                     sh_degree=int(backend.sh_degree_max),
                     checkpoint_sha256=str(loaded.record.get("checkpoint_sha256", "")), **_meta_state(semantic.info))


def rgb_view_state(loaded, normalized_camera, key: str = "") -> ViewState:
    """Call the FROZEN RGB render (icshm.model.render.render at sh_degree_max) and keep its meta."""
    from icshm.model.render import render

    check_gsplat_version()
    backend = loaded.backend_cfg
    if backend.rasterize_mode != "classic" or not backend.packed:
        raise DecompositionError("the audited decomposition covers packed + classic rasterization only")
    with torch.no_grad():
        output = render(loaded.model, normalized_camera, backend, sh_degree_active=backend.sh_degree_max)
    return ViewState(key=key, role="rgb", camera_name=normalized_camera.image_name,
                     frame_id=int(normalized_camera.frame_id), width=int(normalized_camera.width),
                     height=int(normalized_camera.height), output=output.rgb.detach(), alpha=output.alpha.detach(),
                     num_gaussians=int(loaded.model.means.shape[0]), sh_degree=int(backend.sh_degree_max),
                     checkpoint_sha256=str(loaded.record.get("checkpoint_sha256", "")),
                     **_meta_state(output.backend_info))


def sh_colors(loaded, normalized_camera, state: ViewState, rows: torch.Tensor) -> torch.Tensor:
    """Per-row view-dependent colour exactly as gsplat.rasterization computes it (packed SH path):
    dirs = mean - campos, spherical_harmonics(sh_degree, dirs, shs, masks=radii>0), clamp_min(+0.5, 0).
    Row-wise, so evaluating only the contributors' rows gives the same values as the full pass."""
    import gsplat

    model = loaded.model
    device = model.means.device
    viewmat = normalized_camera.world_to_camera.to(device=device, dtype=torch.float32).unsqueeze(0)
    campos = torch.inverse(viewmat)[..., :3, 3]
    gids = state.gaussian_ids[rows]
    with torch.no_grad():
        dirs = model.means[gids] - campos[0]
        shs = model.colors()[gids]
        masks = (state.radii[rows] > 0).all(dim=-1)
        colors = gsplat.spherical_harmonics(state.sh_degree, dirs, shs, masks=masks)
        return torch.clamp_min(colors + 0.5, 0.0)


# --- pixel replay ---------------------------------------------------------------------------------

@dataclass
class PixelReplay:
    x: int
    y: int
    rows: np.ndarray            # packed rows of the contributors, in compositing (depth) order
    gaussian_ids: np.ndarray
    alpha: np.ndarray           # alpha_i(p)
    transmittance: np.ndarray   # T_i(p) before Gaussian i
    weight: np.ndarray          # w_i(p) = alpha_i T_i
    depth: np.ndarray
    opacity: np.ndarray         # projected opacity o_i (model parameter after sigmoid), NOT alpha
    t_final: float
    terminated: bool            # compositing stopped at T <= 1e-4
    tile_list_length: int       # Gaussians the kernel visited in this tile (before skipping)
    skipped: int                # visited but skipped (sigma < 0 or alpha < 1/255)


def replay_pixel(state: ViewState, x: int, y: int) -> PixelReplay:
    """The CUDA forward kernel's inner loop for pixel (x, y), on the tile list the kernel walked."""
    x, y = int(x), int(y)
    if not (0 <= x < state.width and 0 <= y < state.height):
        raise ValueError(f"pixel ({x}, {y}) is outside the {state.width}x{state.height} render")
    tile = (y // state.tile_size) * state.tile_width + (x // state.tile_size)
    offsets = state.isect_offsets
    start = int(offsets[tile])
    end = int(offsets[tile + 1]) if tile + 1 < offsets.numel() else state.n_isects
    rows = state.flatten_ids[start:end].long()
    xy = state.means2d[rows].float().cpu().numpy()
    conic = state.conics[rows].float().cpu().numpy()
    opac = state.opacities[rows].float().cpu().numpy()
    px, py = np.float32(x) + np.float32(0.5), np.float32(y) + np.float32(0.5)
    dx, dy = xy[:, 0] - px, xy[:, 1] - py
    sigma = np.float32(0.5) * (conic[:, 0] * dx * dx + conic[:, 2] * dy * dy) + conic[:, 1] * dx * dy
    with np.errstate(over="ignore", under="ignore"):
        alpha = np.minimum(ALPHA_MAX, opac * np.exp(-sigma)).astype(np.float32)
    visit = np.flatnonzero(~((sigma < 0) | (alpha < ALPHA_THRESHOLD)))
    a = alpha[visit]
    next_t = np.cumprod((np.float32(1.0) - a).astype(np.float32), dtype=np.float32)  # sequential, as T = T (1 - a)
    stop = np.flatnonzero(next_t <= TRANSMITTANCE_STOP)
    kept = int(stop[0]) if stop.size else a.size          # exclusive: the stopping Gaussian is not composited
    t_before = np.concatenate([np.ones(1, np.float32), next_t[:-1]])[:kept] if kept else np.zeros(0, np.float32)
    a = a[:kept]
    t_final = float(next_t[kept - 1]) if kept else 1.0
    rows_kept = rows.cpu().numpy()[visit[:kept]]
    return PixelReplay(x=x, y=y, rows=rows_kept, gaussian_ids=state.gaussian_ids.cpu().numpy()[rows_kept] if kept
                       else np.zeros(0, np.int64),
                       alpha=a, transmittance=t_before, weight=(a * t_before).astype(np.float32),
                       depth=state.depths[torch.as_tensor(rows_kept, dtype=torch.long, device=state.depths.device)
                                          ].float().cpu().numpy() if kept else np.zeros(0, np.float32),
                       opacity=opac[visit[:kept]], t_final=t_final, terminated=bool(stop.size),
                       tile_list_length=int(rows.numel()), skipped=int(rows.numel() - visit.size))


def clamp_renormalize_np(v: np.ndarray, epsilon: float) -> tuple:
    clamped = np.maximum(v, epsilon)
    total = float(clamped.sum())
    return clamped / total, total


@dataclass
class PixelAttribution:
    key: str
    role: str
    camera_name: str
    frame_id: int
    pixel: tuple                   # (x, y) in the PINHOLE render
    replay: PixelReplay
    per_gaussian: np.ndarray       # semantic: c_ik [n, K]; rgb: w_i * color_i [n, 3]
    colors: np.ndarray             # semantic: P_i [n, K]; rgb: SH-evaluated colour [n, 3]
    reconstructed: np.ndarray      # semantic: v(p); rgb: sum_i w_i c_i (the unclamped RGB)
    background_component: np.ndarray
    frozen: np.ndarray             # the frozen renderer's value at this pixel (q or unclamped RGB)
    reconstructed_final: np.ndarray  # semantic: clamp_renorm(v); rgb: same as reconstructed
    renormalization: float
    max_abs_error: float
    alpha_error: float
    argmax_frozen: Optional[int]
    argmax_reconstructed: Optional[int]
    verified: bool

    @property
    def predicted_class(self) -> Optional[int]:
        return self.argmax_frozen


def attribute_pixel(state: ViewState, x: int, y: int, colors_fn=None) -> PixelAttribution:
    """Exact decomposition at one pinhole pixel. Raises DecompositionError if it does not reproduce
    the frozen output within PIXEL_ATOL, or (semantic) if the argmax differs."""
    replay = replay_pixel(state, x, y)
    frozen = state.output[:, int(y), int(x)].float().cpu().numpy()
    frozen_alpha = float(state.alpha[int(y), int(x)])
    if state.role == "semantic":
        colors = state.probabilities[torch.as_tensor(replay.gaussian_ids, dtype=torch.long,
                                                     device=state.probabilities.device)].float().cpu().numpy()
        per = replay.weight[:, None].astype(np.float64) * colors.astype(np.float64)
        background = state.background.float().cpu().numpy().astype(np.float64) * replay.t_final
        v = per.sum(axis=0) + background
        final, total = clamp_renormalize_np(v, state.epsilon)
        am_f, am_r = int(np.argmax(frozen)), int(np.argmax(final))
    else:
        if colors_fn is None:
            raise DecompositionError("RGB attribution needs the model's SH colours")
        rows = torch.as_tensor(replay.rows, dtype=torch.long, device=state.gaussian_ids.device)
        colors = colors_fn(rows).float().cpu().numpy() if rows.numel() else np.zeros((0, 3), np.float32)
        per = replay.weight[:, None].astype(np.float64) * colors.astype(np.float64)
        background = np.zeros(3)                   # the frozen RGB pass passes no background
        v = per.sum(axis=0)
        final, total, am_f, am_r = v, 1.0, None, None
    error = float(np.abs(final - frozen).max())
    alpha_error = abs((1.0 - replay.t_final) - frozen_alpha)
    verified = error <= PIXEL_ATOL and alpha_error <= PIXEL_ATOL and am_f == am_r
    result = PixelAttribution(key=state.key, role=state.role, camera_name=state.camera_name, frame_id=state.frame_id,
                              pixel=(int(x), int(y)), replay=replay, per_gaussian=per, colors=colors, reconstructed=v,
                              background_component=background, frozen=frozen, reconstructed_final=final,
                              renormalization=total, max_abs_error=error, alpha_error=alpha_error, argmax_frozen=am_f,
                              argmax_reconstructed=am_r, verified=verified)
    if not verified:
        raise DecompositionError(
            f"{state.key} {state.camera_name} pixel ({x}, {y}): decomposition does not reproduce the frozen render "
            f"(max |error| {error:.3g}, alpha error {alpha_error:.3g}, argmax frozen {am_f} vs reconstructed {am_r}); "
            "nothing is attributed")
    return result


# --- tables ---------------------------------------------------------------------------------------

SORT_KEYS = {"class": "contribution to the selected class", "weight": "compositing weight w_i(p)",
             "total": "total semantic contribution (= w_i(p), since sum_k P_ik = 1)"}
TOP_K_CHOICES = (10, 25, 50)
COVERAGE_RANKS = (1, 5, 10, 25, 50)


def ranking(attribution: PixelAttribution, class_id: int, sort: str = "class") -> np.ndarray:
    """Contributor order (indices into the replay). Stable: ties keep compositing order."""
    if sort not in SORT_KEYS:
        raise ValueError(f"sort must be one of {sorted(SORT_KEYS)}")
    if sort == "class" and attribution.role == "semantic":
        values = attribution.per_gaussian[:, int(class_id)]
    elif sort == "class":  # rgb: luminance-free total radiance contribution
        values = attribution.per_gaussian.sum(axis=1)
    else:
        values = attribution.replay.weight.astype(np.float64)
    return np.argsort(-values, kind="stable")


def cumulative_coverage(values_sorted: np.ndarray, total: float, ranks=COVERAGE_RANKS) -> dict:
    """Share of `total` explained by the top-n entries. Never above 1 (contributions are >= 0)."""
    cum = np.cumsum(values_sorted, dtype=np.float64)
    out = {}
    for n in ranks:
        if total <= 0:
            out[n] = None
        else:
            out[n] = float(cum[min(n, cum.size) - 1] / total) if cum.size else 0.0
    return out


def count_for_coverage(values_sorted: np.ndarray, total: float, target: float) -> int:
    if total <= 0 or values_sorted.size == 0:
        return 0
    cum = np.cumsum(values_sorted, dtype=np.float64) / total
    return int(min(np.searchsorted(cum, target - 1e-12) + 1, values_sorted.size))


def pixel_table(attribution: PixelAttribution, class_id: int, sort: str = "class", top_k: Optional[int] = 25,
                min_share: float = 0.0) -> dict:
    """Rows for display/export. `top_k=None` with `min_share` lists all contributors above that share
    of the selected class value -- a DIAGNOSTIC FILTER ONLY."""
    order = ranking(attribution, class_id, sort)
    r = attribution.replay
    semantic = attribution.role == "semantic"
    class_total = float(attribution.reconstructed[class_id]) if semantic else float(attribution.reconstructed.sum())
    gaussian_class_total = float(attribution.per_gaussian[:, class_id].sum()) if semantic else class_total
    class_values = attribution.per_gaussian[:, class_id] if semantic else attribution.per_gaussian.sum(axis=1)
    rows = []
    for rank, i in enumerate(order, start=1):
        share = float(class_values[i] / class_total) if class_total > 0 else 0.0
        if top_k is None and share < min_share:
            continue
        row = {"rank": rank, "gaussian": int(r.gaussian_ids[i]), "composite_order": int(i), "depth": float(r.depth[i]),
               "alpha": float(r.alpha[i]), "transmittance_before": float(r.transmittance[i]),
               "weight": float(r.weight[i]), "opacity_parameter": float(r.opacity[i])}
        if semantic:
            row.update({"probabilities": [float(p) for p in attribution.colors[i]],
                        "argmax": int(np.argmax(attribution.colors[i])),
                        "confidence": float(np.max(attribution.colors[i])),
                        "class_contribution": float(attribution.per_gaussian[i, class_id]),
                        "class_share": share, "total_contribution": float(r.weight[i])})
        else:
            row.update({"sh_color": [float(c) for c in attribution.colors[i]],
                        "rgb_contribution": [float(c) for c in attribution.per_gaussian[i]], "radiance_share": share})
        rows.append(row)
        if top_k is not None and len(rows) >= top_k:
            break
    sorted_class = np.sort(class_values)[::-1]
    return {"sort": sort, "sort_label": SORT_KEYS[sort], "class_id": int(class_id),
            "class_name": CLASS_NAMES.get(int(class_id), str(class_id)) if semantic else "rgb (sum of channels)",
            "contributors": int(r.weight.size), "class_value": class_total,
            "gaussian_class_value": gaussian_class_total,
            "background_class_value": float(attribution.background_component[class_id]) if semantic else 0.0,
            "coverage_of_class_value": cumulative_coverage(sorted_class, class_total),
            "count_for_90pct": count_for_coverage(sorted_class, class_total, 0.9),
            "filter": ("DIAGNOSTIC FILTER ONLY: " + (f"top {top_k}" if top_k else f"share >= {min_share:.3g}")),
            "rows": rows}


def highlight_selection(attribution: PixelAttribution, class_id: int, mode: str = "top10") -> np.ndarray:
    """Gaussian indices to highlight in 3D, most important first. Modes: top10, top50, share>1%, cover90."""
    order = ranking(attribution, class_id, "class")
    values = (attribution.per_gaussian[:, class_id] if attribution.role == "semantic"
              else attribution.per_gaussian.sum(axis=1))[order]
    total = float(attribution.reconstructed[class_id]) if attribution.role == "semantic" \
        else float(attribution.reconstructed.sum())
    if mode == "top10":
        n = 10
    elif mode == "top50":
        n = 50
    elif mode == "share>1%":
        n = int((values / total > 0.01).sum()) if total > 0 else 0
    elif mode == "cover90":
        n = count_for_coverage(values, total, 0.9)
    else:
        raise ValueError(f"unknown highlight mode {mode!r}")
    return attribution.replay.gaussian_ids[order[:n]]


def pixel_record(attribution: PixelAttribution, class_id: int, sort: str = "class", top_k: Optional[int] = 25,
                 min_share: float = 0.0, extra: Optional[dict] = None) -> dict:
    """Machine-readable record (JSON-safe)."""
    semantic = attribution.role == "semantic"
    names = [CLASS_NAMES[k] for k in range(len(attribution.frozen))] if semantic else ["r", "g", "b"]
    r = attribution.replay
    record = {
        "formula_version": FORMULA_VERSION, "role": attribution.role, "model": attribution.key,
        "camera": attribution.camera_name, "frame_id": attribution.frame_id,
        "pinhole_pixel": {"x": attribution.pixel[0], "y": attribution.pixel[1],
                          "centre": [attribution.pixel[0] + 0.5, attribution.pixel[1] + 0.5]},
        "frozen_value": dict(zip(names, map(float, attribution.frozen))),
        "reconstructed_prenormalization": dict(zip(names, map(float, attribution.reconstructed))),
        "reconstructed_final": dict(zip(names, map(float, attribution.reconstructed_final))),
        "renormalization_sum": attribution.renormalization,
        "residual_transmittance_T_final": r.t_final,
        "background_component": dict(zip(names, map(float, attribution.background_component))),
        "reconstruction": {"max_abs_error": attribution.max_abs_error, "alpha_error": attribution.alpha_error,
                           "tolerance": PIXEL_ATOL, "argmax_identical": attribution.argmax_frozen ==
                           attribution.argmax_reconstructed, "verified": attribution.verified},
        "kernel": {"tile_list_length": r.tile_list_length, "skipped": r.skipped, "contributors": int(r.weight.size),
                   "terminated_at_T_1e-4": r.terminated},
        "table": pixel_table(attribution, class_id, sort, top_k, min_share),
    }
    if semantic:
        record["predicted_class"] = CLASS_NAMES[attribution.argmax_frozen]
    if extra:
        record.update(extra)
    return record


# --- kernel-native region integrals (forward + backward) -----------------------------------------

def _backend_kwargs(backend) -> dict:
    return dict(near_plane=backend.near_plane, far_plane=backend.far_plane, radius_clip=backend.radius_clip_px,
                eps2d=backend.eps2d, packed=backend.packed, tile_size=16, channel_chunk=32, render_mode="RGB",
                rasterize_mode=backend.rasterize_mode, sh_degree=None)


def estimate_pass_bytes(state: ViewState, channels: int) -> int:
    nnz = int(state.gaussian_ids.numel())
    pixels = state.width * state.height
    padded = 1 << max(0, (channels - 1)).bit_length()
    return int(state.n_isects * 12 + nnz * padded * 4 * 4 + pixels * padded * 4 * 4
               + state.num_gaussians * padded * 4 * 3 + nnz * 64)


def check_memory(state: ViewState, channels: int, device, budget_bytes: int = DEFAULT_GPU_BUDGET_BYTES) -> dict:
    needed = estimate_pass_bytes(state, channels)
    free = None
    if str(device).startswith("cuda") and torch.cuda.is_available():
        free, _total = torch.cuda.mem_get_info()
        allowed = min(budget_bytes, int(free * GPU_FREE_FRACTION))
    else:
        allowed = budget_bytes
    if needed > allowed:
        raise MemoryGuardError(f"diagnostic pass needs ~{needed / 2**30:.2f} GiB, guard allows {allowed / 2**30:.2f} GiB "
                               f"(free {None if free is None else round(free / 2**30, 2)} GiB); refused")
    return {"estimated_bytes": needed, "allowed_bytes": allowed, "free_bytes": free}


def _identity_check(state: ViewState, alpha: torch.Tensor, meta: dict) -> None:
    """The diagnostic pass must be the SAME rasterization as the frozen call: same tile lists, same alpha."""
    same_lists = (torch.equal(meta["flatten_ids"], state.flatten_ids)
                  and torch.equal(meta["isect_offsets"].reshape(-1), state.isect_offsets)
                  and torch.equal(meta["gaussian_ids"], state.gaussian_ids))
    if not same_lists:
        raise DecompositionError("the diagnostic pass produced different tile/depth lists than the frozen call")
    if not torch.equal(alpha, state.alpha):
        diff = float((alpha - state.alpha).abs().max())
        raise DecompositionError(f"the diagnostic pass alpha differs from the frozen call's (max {diff:.3g})")


def _diagnostic_rasterize(loaded, normalized_camera, colors: torch.Tensor):
    import gsplat

    from icshm.model.semantic_render import physical_inputs

    model = loaded.model
    device = model.means.device
    physical = physical_inputs(model, detach=True)  # the frozen helper: identical tensors, no model gradient
    viewmat = normalized_camera.world_to_camera.to(device=device, dtype=torch.float32).unsqueeze(0)
    K = normalized_camera.K_raw.to(device=device, dtype=torch.float32).unsqueeze(0)
    return gsplat.rasterization(means=physical["means"], quats=physical["quats"], scales=physical["scales"],
                                opacities=physical["opacities"], colors=colors, viewmats=viewmat, Ks=K,
                                width=normalized_camera.width, height=normalized_camera.height,
                                **_backend_kwargs(loaded.backend_cfg))


@dataclass
class RegionIntegrals:
    weights: torch.Tensor          # [N, M]  W_i(R_m) = sum_p m(p) w_i(p)
    map_sums: list                 # sum_p m(p)
    alpha_sums: list               # sum_p m(p) alpha(p)
    background_sums: list          # sum_p m(p) T_final(p)   (semantic background mass)
    class_sums: Optional[np.ndarray]  # [M, K] sum_p m(p) acc_k(p) from the forward (semantic only)
    checks: dict


def integrate_regions(state: ViewState, loaded, normalized_camera, maps: torch.Tensor,
                      budget_bytes: int = DEFAULT_GPU_BUDGET_BYTES) -> RegionIntegrals:
    """W_i(R) for up to MAX_REGION_CHANNELS pinhole-space weight maps [M, H, W] via one forward and one
    backward of the real kernel. Checked: identical tile lists/alpha to the frozen call, sum_i W_i(R)
    == sum_p m alpha, and (semantic) sum_i P_ik W_i(R) == sum_p m acc_k, within REGION_RTOL."""
    maps = maps.to(device=state.alpha.device, dtype=torch.float32)
    if maps.dim() != 3 or tuple(maps.shape[1:]) != (state.height, state.width):
        raise ValueError(f"maps must be [M, {state.height}, {state.width}], got {tuple(maps.shape)}")
    m = int(maps.shape[0])
    if not 1 <= m <= MAX_REGION_CHANNELS:
        raise ValueError(f"1..{MAX_REGION_CHANNELS} region maps per pass, got {m}")
    semantic = state.role == "semantic"
    k = state.num_classes if semantic else 0
    memory = check_memory(state, k + m, maps.device, budget_bytes)
    n = state.num_gaussians
    leaf = torch.ones(n, m, device=maps.device, dtype=torch.float32, requires_grad=True)
    with torch.enable_grad():
        colors = torch.cat([state.probabilities.detach().float(), leaf], dim=1) if semantic else leaf
        rendered, alpha, meta = _diagnostic_rasterize(loaded, normalized_camera, colors)
        alpha_hw = alpha[0, ..., 0]
        _identity_check(state, alpha_hw, meta)
        weighted = rendered[0, ..., k:] * maps.permute(1, 2, 0)
        weighted.sum().backward()
    weights = leaf.grad.detach()
    del leaf
    with torch.no_grad():
        acc = rendered[0, ..., :k].detach() if semantic else None
        checks = {"memory": memory, "identity": "tile lists, gaussian ids and alpha identical to the frozen call"}
        if semantic:
            composited = acc + state.background * (1.0 - alpha_hw[..., None])
            from icshm.model.semantic_render import clamp_and_renormalize

            q = clamp_and_renormalize(composited.permute(2, 0, 1), state.epsilon, dim=0)
            checks["frozen_q_max_abs_diff"] = float((q - state.output).abs().max())
            if checks["frozen_q_max_abs_diff"] > 1e-6:
                raise DecompositionError(f"diagnostic forward q differs from the frozen q by "
                                         f"{checks['frozen_q_max_abs_diff']:.3g}")
        map_sums, alpha_sums, bg_sums, class_sums = [], [], [], []
        worst = 0.0
        for j in range(m):
            mj = maps[j].double()
            map_sums.append(float(mj.sum()))
            a_sum = float((mj * state.alpha.double()).sum())
            alpha_sums.append(a_sum)
            bg_sums.append(float((mj * (1.0 - state.alpha.double())).sum()))
            w_sum = float(weights[:, j].double().sum())
            worst = max(worst, abs(w_sum - a_sum) / max(abs(a_sum), 1e-9))
            if semantic:
                ref = (acc.double() * mj[..., None]).sum(dim=(0, 1))
                got = (state.probabilities.double() * weights[:, j:j + 1].double()).sum(dim=0)
                class_sums.append(ref.cpu().numpy())
                rel = ((got - ref).abs() / ref.abs().clamp_min(1e-9)).where(ref.abs() > 1e-6 * max(map_sums[-1], 1.0),
                                                                          torch.zeros_like(ref))
                worst = max(worst, float(rel.max()))
        checks["max_relative_error"] = worst
        checks["tolerance"] = REGION_RTOL
        if worst > REGION_RTOL:
            raise DecompositionError(f"region integrals do not reproduce the frozen render (relative error {worst:.3g})")
    return RegionIntegrals(weights=weights, map_sums=map_sums, alpha_sums=alpha_sums, background_sums=bg_sums,
                           class_sums=np.stack(class_sums) if semantic else None, checks=checks)


def region_ledger(state: ViewState, integrals: RegionIntegrals, channel: int, class_id: int, top_n: int = 100,
                  min_share: float = 0.0) -> dict:
    """C_ik(R) = P_ik W_i(R), ranked; shares are of the region's total class-k mass (Gaussians + background)."""
    w = integrals.weights[:, channel].double()
    if state.role == "semantic":
        per = (state.probabilities[:, class_id].double() * w)
        background = integrals.background_sums[channel] if class_id == int(state.background.argmax()) else 0.0
    else:
        per, background = w, 0.0
    gaussian_total = float(per.sum())
    total = gaussian_total + background
    values, order = torch.sort(per, descending=True, stable=True)
    values_np = values.cpu().numpy()
    positive = int((values_np > 0).sum())
    rows = []
    for rank in range(min(top_n, positive)):
        i = int(order[rank])
        share = float(values_np[rank] / total) if total > 0 else 0.0
        if share < min_share:
            break
        row = {"rank": rank + 1, "gaussian": i, "class_mass": float(values_np[rank]), "share_of_class_mass": share,
               "integrated_weight": float(w[i])}
        if state.role == "semantic":
            row["probabilities"] = [float(p) for p in state.probabilities[i].cpu()]
            row["argmax"] = int(state.probabilities[i].argmax())
        rows.append(row)
    return {"formula": "C_ik(R) = P_ik * sum_{p in R} m(p) w_i(p)  (m = region multiplicity map in pinhole space)",
            "class_id": int(class_id), "class_name": CLASS_NAMES.get(int(class_id), str(class_id)),
            "region_pixels": integrals.map_sums[channel], "class_mass_total": total,
            "class_mass_gaussians": gaussian_total, "class_mass_background": background,
            "contributors": positive,
            "coverage": cumulative_coverage(values_np[:positive], total, (10, 50, 100)),
            "count_for_90pct": count_for_coverage(values_np[:positive], total, 0.9),
            "rows": rows, "checks": integrals.checks,
            "filter": f"DIAGNOSTIC FILTER ONLY: top {top_n}" + (f", share >= {min_share:.3g}" if min_share else "")}


def region_top_ids(state: ViewState, integrals: RegionIntegrals, channel: int, class_id: int, n: int) -> np.ndarray:
    w = integrals.weights[:, channel].double()
    per = state.probabilities[:, class_id].double() * w if state.role == "semantic" else w
    values, order = torch.sort(per, descending=True, stable=True)
    keep = int(min(n, int((values > 0).sum())))
    return order[:keep].cpu().numpy()


# --- footprints: Gaussian -> pixels ---------------------------------------------------------------

def gaussian_footprints(state: ViewState, loaded, normalized_camera, gaussian_indices,
                        budget_bytes: int = DEFAULT_GPU_BUDGET_BYTES) -> torch.Tensor:
    """[G, H, W] w_j(p) for up to MAX_FOOTPRINT_GAUSSIANS Gaussians: the real forward kernel with
    indicator colours, so render(p) = sum_i w_i(p) [i == j] = w_j(p) exactly."""
    ids = [int(i) for i in gaussian_indices]
    if not 1 <= len(ids) <= MAX_FOOTPRINT_GAUSSIANS:
        raise ValueError(f"1..{MAX_FOOTPRINT_GAUSSIANS} Gaussians per pass")
    if any(not 0 <= i < state.num_gaussians for i in ids):
        raise ValueError("Gaussian index out of range")
    device = state.alpha.device
    check_memory(state, len(ids), device, budget_bytes)
    indicator = torch.zeros(state.num_gaussians, len(ids), device=device, dtype=torch.float32)
    indicator[torch.as_tensor(ids, device=device), torch.arange(len(ids), device=device)] = 1.0
    with torch.no_grad():
        rendered, alpha, meta = _diagnostic_rasterize(loaded, normalized_camera, indicator)
        _identity_check(state, alpha[0, ..., 0], meta)
    return rendered[0].permute(2, 0, 1).contiguous()


def footprint_stats(footprint: np.ndarray, class_probability: Optional[float], output_map=None) -> dict:
    """Summary of one Gaussian's footprint in the chosen output space (`output_map` resamples a
    pinhole map into that space; None = pinhole)."""
    shown = footprint if output_map is None else output_map(footprint)
    affected = shown > 0
    index = int(np.argmax(shown))
    y, x = divmod(index, shown.shape[1])
    stats = {"affected_pixels": int(affected.sum()), "integrated_weight": float(shown.sum(dtype=np.float64)),
             "max_weight": float(shown.max()) if shown.size else 0.0, "max_pixel": [int(x), int(y)]}
    if class_probability is not None:
        stats.update({"integrated_class_contribution": float(shown.sum(dtype=np.float64) * class_probability),
                      "max_class_contribution": float(shown.max() * class_probability)})
    return stats


# --- output-space mapping ---------------------------------------------------------------------------

class OutputSpaceMap:
    """distorted <-> pinhole, reusing the frozen re-distortion grid and redistort_labels' exact rounding.

    A distorted semantic pixel is a NEAREST-NEIGHBOUR copy of exactly one pinhole pixel, so attributing
    it at that pinhole pixel is exact. A distorted RGB pixel is a cubic B-spline blend of a pinhole
    neighbourhood; RGB attribution is reported at the same nearest pinhole sample and labelled so."""

    def __init__(self, view, output_space: str):
        from icshm.export.distortion import build_redistortion_grid

        self.output_space = output_space
        camera = view.camera
        self.width, self.height = camera.width, camera.height
        if output_space == "undistorted":
            self.rows = self.cols = None
            self.identity = True
            return
        grid = build_redistortion_grid(camera.model, view.params, camera.width, camera.height)
        self.identity = grid.identity
        self.rows = np.clip(np.floor(grid.sample_y + 0.5).astype(np.int64), 0, camera.height - 1)
        self.cols = np.clip(np.floor(grid.sample_x + 0.5).astype(np.int64), 0, camera.width - 1)
        self.max_inverse_residual_px = grid.max_inverse_residual_px

    def source_pixel(self, u: int, v: int) -> tuple:
        """Output-space (u, v) -> pinhole (x, y) whose value the output pixel carries."""
        if not (0 <= u < self.width and 0 <= v < self.height):
            raise ValueError(f"output pixel ({u}, {v}) outside {self.width}x{self.height}")
        if self.identity or self.rows is None:
            return int(u), int(v)
        return int(self.cols[v, u]), int(self.rows[v, u])

    def to_output(self, pinhole_map: np.ndarray) -> np.ndarray:
        """Resample a pinhole map into the output space (nearest, like class ids)."""
        if self.identity or self.rows is None:
            return pinhole_map
        return pinhole_map[self.rows, self.cols]

    def multiplicity(self, output_mask: np.ndarray) -> np.ndarray:
        """Output-space mask -> pinhole weight map: how many selected output pixels copy each pinhole
        pixel. A region sum over OUTPUT pixels equals the pinhole sum weighted by this map."""
        mask = np.asarray(output_mask, dtype=bool)
        if self.identity or self.rows is None:
            return mask.astype(np.float32)
        out = np.zeros((self.height, self.width), np.float32)
        np.add.at(out, (self.rows[mask], self.cols[mask]), 1.0)
        return out

    def describe(self) -> dict:
        return {"output_space": self.output_space, "identity": bool(self.identity),
                "semantic_attribution": "at the pinhole pixel the nearest-neighbour class map copies (exact)",
                "rgb_attribution": ("same pinhole pixel; the distorted RGB value itself is a cubic B-spline blend "
                                    "of its neighbourhood" if not self.identity else "pinhole pixel = output pixel")}


# --- regions ----------------------------------------------------------------------------------------

def error_masks(pred: np.ndarray, gt: np.ndarray, class_id: int) -> dict:
    p, g = pred == class_id, gt == class_id
    return {"tp": p & g, "fp": p & ~g, "fn": ~p & g}


def connected_region(mask: np.ndarray, u: int, v: int) -> np.ndarray:
    """8-connected component of `mask` containing (u, v); empty if (u, v) is not in the mask."""
    from scipy.ndimage import label

    if not mask[v, u]:
        return np.zeros_like(mask, dtype=bool)
    labels, _ = label(mask, structure=np.ones((3, 3), dtype=bool))
    return labels == labels[v, u]


def fn_pixel_pattern(attribution: PixelAttribution, class_id: int, strong_probability: float = 0.5) -> dict:
    """Descriptive evidence for a missed class-k pixel. Categories are DESCRIPTIONS of the forward pass,
    not causes; thresholds are display conventions (recorded)."""
    semantic_rows = attribution.colors[:, class_id] if attribution.colors.size else np.zeros(0)
    r = attribution.replay
    strong = semantic_rows >= strong_probability
    predicted = attribution.argmax_frozen
    k_value = float(attribution.reconstructed[class_id])
    winner = float(attribution.reconstructed[predicted])
    background_share = float(attribution.background_component[predicted] / winner) if winner > 0 else 0.0
    first_strong = int(np.flatnonzero(strong)[0]) if strong.any() else None
    t_at_strong = float(r.transmittance[first_strong]) if first_strong is not None else None
    evidence = {
        "class_value": k_value, "winning_class": CLASS_NAMES[predicted], "winning_value": winner,
        "residual_transmittance": r.t_final, "background_share_of_winner": background_share,
        "contributors": int(r.weight.size),
        "contributors_with_class_prob_ge": {"threshold": strong_probability, "count": int(strong.sum()),
                                            "their_weight": float(r.weight[strong].sum()),
                                            "their_class_contribution": float(attribution.per_gaussian[strong, class_id].sum())},
        "first_strong_contributor": None if first_strong is None else {
            "composite_order": first_strong, "gaussian": int(r.gaussian_ids[first_strong]),
            "depth": float(r.depth[first_strong]), "transmittance_before": t_at_strong,
            "alpha": float(r.alpha[first_strong]), "weight": float(r.weight[first_strong])},
    }
    if not strong.any():
        pattern = "A_NO_MEANINGFUL_CLASS_CONTRIBUTOR"
    elif t_at_strong is not None and t_at_strong < 0.1:
        pattern = "C_CLASS_CONTRIBUTORS_EXIST_BUT_ARE_BEHIND_OPAQUE_SUPPORT"
    elif predicted == int(attribution.background_component.argmax()) and background_share > 0.5:
        pattern = "D_RESIDUAL_BACKGROUND_DOMINATES"
    else:
        pattern = "B_CLASS_CONTRIBUTORS_EXIST_BUT_ARE_TOO_WEAK"
    evidence["pattern"] = pattern
    evidence["pattern_rule"] = ("A: no contributor with P_k >= threshold; C: the first such contributor sees T < 0.1; "
                                "D: winner is background and residual T supplies > 50 % of it; B: otherwise. "
                                "Descriptive only.")
    return evidence


# --- Gaussian identity across checkpoints -----------------------------------------------------------

def gaussian_correspondence(key_a: str, key_b: str, count_a: int, count_b: int, lineage: dict,
                            means_a: Optional[np.ndarray] = None, means_b: Optional[np.ndarray] = None) -> dict:
    """Index i of model A is the same Gaussian as index i of model B only if (1) the populations have
    equal size, (2) both descend from a declared common checkpoint, and (3) no densification or pruning
    ran after it. Otherwise only rendered / spatial fields may be compared."""
    record = {"models": [key_a, key_b], "counts": [int(count_a), int(count_b)]}
    group_a, group_b = lineage.get(key_a), lineage.get(key_b)
    same_group = group_a is not None and group_a == group_b
    if means_a is not None and means_b is not None and count_a == count_b:
        d = np.linalg.norm(np.asarray(means_a, np.float64) - np.asarray(means_b, np.float64), axis=1)
        record["per_index_displacement"] = {"median": float(np.median(d)), "q99": float(np.quantile(d, 0.99)),
                                            "max": float(d.max())}
    if count_a != count_b:
        verdict = "NO_INDEX_CORRESPONDENCE (population sizes differ)"
    elif not same_group:
        verdict = "NOT_ESTABLISHED (no declared common ancestor without later densification)"
    else:
        verdict = "INDEX_IDENTITY_BY_LINEAGE"
        record["lineage"] = group_a
    record["verdict"] = verdict
    record["gaussian_level_comparison_allowed"] = verdict == "INDEX_IDENTITY_BY_LINEAGE"
    return record


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value
