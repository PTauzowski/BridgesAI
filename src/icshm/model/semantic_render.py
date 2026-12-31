"""M0 semantic forward pass: one extra feature rasterization, nothing else.

Implements docs/STAGE1_IMPLEMENTATION_SPEC.md section 3.3 verbatim:

    p_i      = softmax(z_i / temperature)                      # [N, K]
    accum, a = gsplat.rasterization(SAME means/quats/scales/opacities,
                                    colors=p_i, sh_degree=None)
    p_pixel  = accum + one_hot(background_id) * (1 - a)        # see below
    p_pixel  = clamp_and_renormalize(p_pixel, eps)
    class_id = argmax(p_pixel, axis=class)

WHY A SEPARATE MODULE, not an addition to icshm.model.backend:
`src/icshm/model/backend.py` and `src/icshm/model/render.py` are part of the
FROZEN RGB surface (docs/PROJECT_RGB_FROZEN_METHOD.md section 11: "Changing ...
the renderer" produces a different method). Their bytes -- and therefore their
digests, which are what the sealed PR4-F/PR4-G evidence records -- do not move
for PR5-A. `rasterize_rgb` is not called, wrapped, or modified here.

WHAT MAKES THE PASS SHARED-SUPPORT: every geometric and opacity argument below
is read straight off the same `GaussianModel` the RGB pass renders, with no
semantic-only primitive, no second opacity, and no view conditioning. The only
argument that differs from the RGB call is `colors`, and `sh_degree=None`
because a probability vector is not a spherical-harmonic coefficient set.

WHY THE BACKGROUND IS COMPOSITED HERE AND NOT BY gsplat: residual transmittance
must land on the background class -- `out = accumulated + background * (1 - alpha)`
-- which is exactly what gsplat's own reference implementation computes (pinned
wheel, `gsplat/cuda/_torch_impl.py::_rasterize_to_pixels`). We do NOT delegate it
to `gsplat.rasterization(backgrounds=...)`, because that argument's shape contract
is inconsistent between layouts: `rasterize_to_pixels` asserts
`backgrounds.shape == means2d.shape[:-2] + (channels,)`, which is `(C, K)` when
`packed=False` but `(K,)` when `packed=True`, because packed `means2d` is
`[nnz, 2]` (pinned wheel, `gsplat/cuda/_wrapper.py`). The frozen backend config
sets `packed: true`, and passing the `(1, K)` non-packed shape is what aborted
production probe run 20260909T102222Z. Compositing the one line ourselves is
mathematically identical, removes a layout-dependent contract from the critical
path, and makes the step unit-testable on a machine with no CUDA -- which is
where this project develops.

With per-Gaussian colours on the probability simplex and a one-hot background the
result is a CONVEX COMBINATION of simplex points, so it is already a normalized
categorical distribution. That is what makes it legitimate to take `log(p_pixel)`
for NLL; an unnormalized alpha-weighted logit sum would not be.

gsplat is imported lazily, as in icshm.model.backend, so this module is
importable and unit-testable on the CPU-only development Mac.

PR5-A2 ADDITION -- `detach_physical`, default False. PR5-A established that letting
`L_sem` reach the shared physical parameters damages the frozen RGB method by
1.470/1.724 dB pooled PSNR (docs/PROJECT_SEMANTIC_PR5A_RESULTS.md section 5). PR5-A2
tests whether cutting that one edge late in training recovers RGB while semantics keep
learning. The flag is threaded through `physical_inputs()` below; with the default it
is PR5-A's executed arithmetic byte for byte, which
tests/test_project_semantic_pr5a2_gradient_routing.py asserts. Note this module's
digest therefore differs from the one the sealed PR5-A run recorded: it is not part of
FROZEN_SURFACE, no runner or test pins it, and the PR5-A default path is unchanged --
see docs/PROJECT_SEMANTIC_PR5A2_DESIGN_AUDIT.md section 3.
"""

from dataclasses import dataclass

import torch

from icshm.model.backend import BackendError

# The key this parameter occupies in the dict handed to gsplat's DefaultStrategy.
# It must NOT be one of the names gsplat's `split()` special-cases
# ("means", "scales", "opacities"), so that a split child inherits its parent's
# logits through the generic `p[sel].repeat(...)` branch.
SEMANTIC_PARAM_KEY = "sem"


@dataclass(frozen=True)
class SemanticRenderPass:
    probabilities: torch.Tensor  # [K, H, W], non-negative, sums to 1 over K
    alpha: torch.Tensor  # [H, W]
    info: dict  # raw gsplat meta for THIS pass; never handed to the strategy


def class_probabilities(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """[N, K] logits -> [N, K] per-Gaussian class probabilities (spec section 3.3)."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    return torch.softmax(logits / temperature, dim=-1)


def clamp_and_renormalize(probabilities: torch.Tensor, epsilon: float, dim: int = 0) -> torch.Tensor:
    """Spec section 3.3 `clamp_and_renormalize(p_pixel, eps=1e-8)`.

    Clamps to `epsilon` (not to zero) so that every entry of `log(p)` is finite --
    a zero-probability pixel would otherwise put `-inf` into the CE and kill the
    run -- and then divides by the sum so the result is exactly a distribution.
    """
    clamped = probabilities.clamp_min(epsilon)
    return clamped / clamped.sum(dim=dim, keepdim=True)


def background_one_hot(num_classes: int, background_id: int, device, dtype) -> torch.Tensor:
    one_hot = torch.zeros(num_classes, device=device, dtype=dtype)
    one_hot[background_id] = 1.0
    return one_hot


def composite_background(accumulated: torch.Tensor, alpha: torch.Tensor,
                         background: torch.Tensor) -> torch.Tensor:
    """`accumulated + background * (1 - alpha)` -- spec section 3.3's assignment of
    residual transmittance to the background class.

    accumulated: [H, W, K]   alpha: [H, W, 1]   background: [K]
    Identical to gsplat's own `render_colors + backgrounds * (1 - render_alphas)`.
    """
    if accumulated.shape[-1] != background.shape[-1]:
        raise ValueError(
            f"background has {background.shape[-1]} classes, render has {accumulated.shape[-1]}"
        )
    return accumulated + background * (1.0 - alpha)


def rasterize_semantic(
    model,
    semantic_logits: torch.Tensor,  # [N, K]
    camera,
    cfg,  # icshm.utils.config.BackendConfig -- the SAME frozen backend config the RGB pass uses
    temperature: float,
    probability_epsilon: float,
    background_id: int = 0,
    tile_size: int = 16,
    channel_chunk: int = 32,
    detach_physical: bool = False,
) -> SemanticRenderPass:
    """Render normalized per-pixel class probabilities from shared physical support.

    `model`, `camera` and `cfg` are exactly the objects the RGB pass receives.
    `near_plane`, `far_plane`, `radius_clip`, `eps2d`, `packed` and
    `rasterize_mode` are taken from the frozen `BackendConfig`, so the depth
    ordering and visibility convention are identical to the RGB pass by
    construction rather than by agreement.
    """
    if camera.world_to_camera is None:
        raise BackendError(
            "camera.world_to_camera is unset; call geometry.cameras.apply_scene_transform "
            "before rendering (the semantic pass uses the same normalized scene as RGB)."
        )
    if semantic_logits.shape[0] != model.means.shape[0]:
        raise BackendError(
            f"semantic/physical population mismatch: {semantic_logits.shape[0]} logits "
            f"for {model.means.shape[0]} Gaussians"
        )

    try:
        import gsplat
    except ImportError as exc:
        raise BackendError(
            "gsplat is not installed/importable. This is expected on a machine with no "
            "CUDA GPU; the semantic pass must run on the production A6000 workstation."
        ) from exc

    device = model.means.device
    viewmat = camera.world_to_camera.to(device=device, dtype=torch.float32).unsqueeze(0)  # [1, 4, 4]
    K = camera.K_raw.to(device=device, dtype=torch.float32).unsqueeze(0)  # [1, 3, 3]

    per_gaussian = class_probabilities(semantic_logits, temperature)  # [N, K]
    num_classes = per_gaussian.shape[-1]
    # PR5-A2: the ONLY difference between the coupled and late-decoupled arms.
    # `detach_physical=False` is PR5-A's executed arithmetic, unchanged.
    physical = physical_inputs(model, detach=detach_physical)

    try:
        # `backgrounds` is deliberately NOT passed -- see the module docstring.
        rendered, alpha, info = gsplat.rasterization(
            means=physical["means"],
            quats=physical["quats"],
            scales=physical["scales"],
            opacities=physical["opacities"],
            colors=per_gaussian,
            viewmats=viewmat,
            Ks=K,
            width=camera.width,
            height=camera.height,
            near_plane=cfg.near_plane,
            far_plane=cfg.far_plane,
            radius_clip=cfg.radius_clip_px,
            eps2d=cfg.eps2d,
            sh_degree=None,  # `colors` are probabilities, not SH coefficients
            packed=cfg.packed,
            tile_size=tile_size,
            channel_chunk=channel_chunk,
            render_mode="RGB",
            rasterize_mode=cfg.rasterize_mode,
        )
    except RuntimeError as exc:
        raise BackendError(f"semantic gsplat.rasterization failed (shape/device/OOM?): {exc}") from exc

    background = background_one_hot(
        num_classes, background_id, device=device, dtype=rendered.dtype
    )
    composited = composite_background(rendered[0], alpha[0], background)  # [H, W, K]
    probabilities = composited.permute(2, 0, 1)  # [H,W,K] -> [K,H,W]
    probabilities = clamp_and_renormalize(probabilities, probability_epsilon, dim=0)
    info["_icshm_semantic_pass"] = True
    return SemanticRenderPass(probabilities=probabilities, alpha=alpha[0].squeeze(-1), info=info)


def physical_inputs(model, detach: bool) -> dict:
    """The four physical tensors the semantic rasterization consumes, optionally cut
    out of the autograd graph -- PR5-A2's entire intervention, isolated so it is
    unit-testable on a machine with no CUDA.

    `detach=False` reproduces PR5-A exactly: every tensor is the live parameter (or a
    live function of it), so `L_sem` backpropagates into means/quats/log_scales/
    opacity_logits, which is what PR5-A measured and what damaged the frozen RGB
    method (docs/PROJECT_SEMANTIC_PR5A_RESULTS.md section 5).

    `detach=True` is the LATE SEMANTIC-TO-PHYSICAL STOP-GRADIENT. Detaching here --
    rather than zeroing physical `.grad` after backward -- means the semantic backward
    graph structurally cannot reach a physical parameter: there is no edge to traverse,
    so nothing depends on a later cleanup step running. The semantic logits stay fully
    differentiable in both modes; they enter through `colors`, not through this dict.

    THE SET IS EXACTLY FOUR, AND THAT IS AUDITED, NOT ASSUMED. `rasterize_semantic`
    passes `sh_degree=None` with `colors=probabilities`, so neither `sh_dc` nor
    `sh_rest` is an input to the semantic pass at all -- there is no semantic->SH edge
    to cut. `activated_scales()` and `activated_opacities()` are `exp`/`sigmoid` of the
    raw parameters, so detaching their OUTPUT severs the path to `log_scales` and
    `opacity_logits` as surely as detaching the raw tensors would.
    """
    means = model.means
    quats = model.quats
    scales = model.activated_scales()
    opacities = model.activated_opacities()
    if detach:
        means, quats, scales, opacities = (
            tensor.detach() for tensor in (means, quats, scales, opacities)
        )
    return {"means": means, "quats": quats, "scales": scales, "opacities": opacities}


def semantic_class_ids(probabilities: torch.Tensor) -> torch.Tensor:
    """[K,H,W] probabilities -> [H,W] int64 official class ids (Protocol Lock section 10:
    "Semantic predictions MUST be the argmax of normalized pixel class probabilities")."""
    return probabilities.argmax(dim=0).to(torch.int64)
