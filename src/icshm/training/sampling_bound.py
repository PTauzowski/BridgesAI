"""Candidate B -- the PR4-E training-sampling-bound intervention (Project RGB PR4-F).

This module implements ONE mechanism and nothing else: an opacity-weighted
penalty on the projected footprint a primitive would present at the nearest
TRAINING camera that never resolved it, optionally conditioned on the
training-only `exposure_margin`.

    docs/PROJECT_RGB_PR4E_INTERVENTION_DESIGN.md section 7 is the authority for
    the equations. They are reproduced here verbatim in `penalty_terms` and its
    helpers; nothing in this file was invented from a prompt.

TWO CLAIMS THAT MUST NOT BE CONFLATED
-------------------------------------
**NECESSITY** -- removing the identified pathological population improves the
frozen checkpoint -- was ESTABLISHED by `PR4E_NECESSITY_ABLATION`
(`runs/project_rgb_pr4e_necessity/20260904T130357Z`, O1 +1.903 dB pooled
extrapolation PSNR against a mass-matched random control that moved -0.004 dB).

**PREVENTABILITY** -- a training-only rule can suppress the failure mode
without knowing validation viewpoints -- is what this module exists to TEST. It
is not established, and no code comment, log field or docstring here may be read
as asserting it.

LEAKAGE BOUNDARY (absolute)
---------------------------
Every quantity below is a function of the TRAINING cameras and the model's own
parameters. `build_training_cameras` refuses, loudly, to accept a frame id that
appears in the validation split. There is no other way to give this module a
camera, and `SamplingBound` never touches an image, a metric, a semantic label
or a Gaussian identity list.

THE THREE MODES
---------------
`baseline`        the frozen reference behaviour. `build_sampling_bound`
                  returns None for it, so the trainer's arithmetic is not merely
                  equivalent -- it is untouched.
`B_global`        the same footprint penalty with `w(i) == 1`: the matched,
                  non-conditioned control required by frozen success criterion
                  level 5.
`B_conditioned`   Candidate B: the same penalty weighted by
                  `softplus(exposure_margin(i) - m0)`.

Both active arms are scaled, by the SAME inherited activation-ratio rule, so
that the penalty equals `strength_ratio` of the reference RGB objective at the
activation step. That is the "equal-initial-strength" matching that
docs/PROJECT_RGB_SCIENTIFIC_DESIGN.md section 11 level 5 already requires, and
it is symmetric: neither arm's coefficient is chosen with knowledge of the
other's result.
"""

import math
from collections import deque
from dataclasses import dataclass
from typing import Iterable, Mapping, Optional, Sequence

import torch

from icshm.utils.config import SamplingBoundConfig  # noqa: F401  (re-exported for callers)

MODE_BASELINE = "baseline"
MODE_GLOBAL = "B_global"
MODE_CONDITIONED = "B_conditioned"
MODES = (MODE_BASELINE, MODE_GLOBAL, MODE_CONDITIONED)

# Which implementation of gsplat's projection produced the visibility verdict.
# Only the CUDA kernel is a scientific path: it is the *same* projection stage
# `gsplat.rasterization` runs during training, so "observed in this view" means
# exactly "the training rasterizer drew it there". The torch reference is
# gsplat's own CPU implementation of the same function and exists here for unit
# tests and CPU dry runs; the production runner refuses a run that used it.
BACKEND_CUDA_PACKED = "gsplat_cuda_packed"
BACKEND_TORCH_REFERENCE = "gsplat_torch_reference"


class SamplingBoundError(RuntimeError):
    """Misconfiguration, desynchronised per-Gaussian state, or a missing backend."""


class SamplingBoundLeakageError(SamplingBoundError):
    """A validation camera was offered to a training-only construction."""


# ---------------------------------------------------------------------------
# training cameras -- the leakage gate
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrainingCameras:
    """Scene-normalized TRAINING cameras, and nothing else."""

    frame_ids: tuple
    world_to_camera: torch.Tensor  # [C, 4, 4] float32
    centers: torch.Tensor          # [C, 3] float32, world (normalized) camera centres
    K: torch.Tensor                # [C, 3, 3] float32
    width: int
    height: int
    focal_px: float

    @property
    def num_cameras(self) -> int:
        return int(self.world_to_camera.shape[0])


def build_training_cameras(
    cameras: Mapping,
    frame_ids: Sequence[int],
    forbidden_frame_ids: Iterable[int],
    device="cpu",
) -> TrainingCameras:
    """Assemble the training-camera tensors Candidate B is allowed to see.

    `forbidden_frame_ids` is the validation split. Passing a validation frame --
    by any route, including a caller that merges the splits by accident -- raises
    `SamplingBoundLeakageError` rather than silently training against it. This is
    the single chokepoint: `SamplingBound` accepts no other camera source.
    """
    forbidden = {int(fid) for fid in forbidden_frame_ids}
    requested = [int(fid) for fid in frame_ids]
    leaked = sorted(set(requested) & forbidden)
    if leaked:
        raise SamplingBoundLeakageError(
            f"validation frame id(s) {leaked} offered to the training-only sampling bound; "
            "Candidate B may never see a validation camera"
        )
    if not requested:
        raise SamplingBoundError("build_training_cameras needs at least one training frame")

    ordered = sorted(set(requested))
    missing = [fid for fid in ordered if fid not in cameras]
    if missing:
        raise SamplingBoundError(f"camera(s) {missing} are not in the supplied camera set")

    world_to_camera, intrinsics, centers = [], [], []
    width = height = None
    focals = set()
    for fid in ordered:
        camera = cameras[fid]
        if camera.world_to_camera is None:
            raise SamplingBoundError(
                f"camera {fid} has no scene-normalized world_to_camera; call "
                "geometry.cameras.apply_scene_transform first (the renderer uses the same matrix)"
            )
        matrix = camera.world_to_camera.to(dtype=torch.float64)
        rotation, translation = matrix[:3, :3], matrix[:3, 3]
        centers.append(-(rotation.transpose(0, 1) @ translation))
        world_to_camera.append(matrix)
        K = camera.K_raw.to(dtype=torch.float64)
        intrinsics.append(K)
        focals.add(round(float(K[0, 0]), 9))
        focals.add(round(float(K[1, 1]), 9))
        if width is None:
            width, height = int(camera.width), int(camera.height)
        elif (width, height) != (int(camera.width), int(camera.height)):
            raise SamplingBoundError("training cameras disagree on image size; Candidate B assumes one sensor")

    if len(focals) != 1:
        raise SamplingBoundError(
            f"Candidate B's footprint term assumes the single shared focal length that "
            f"docs/PROJECT_RGB_PR4E_INTERVENTION_DESIGN.md section 7.2 names; found {sorted(focals)}"
        )

    return TrainingCameras(
        frame_ids=tuple(ordered),
        world_to_camera=torch.stack(world_to_camera).to(device=device, dtype=torch.float32),
        centers=torch.stack(centers).to(device=device, dtype=torch.float32),
        K=torch.stack(intrinsics).to(device=device, dtype=torch.float32),
        width=width,
        height=height,
        focal_px=float(focals.pop()),
    )


# ---------------------------------------------------------------------------
# the mathematical rule (section 7.1 / 7.2), pure and CPU-testable
# ---------------------------------------------------------------------------

def exposure_margin(
    min_training_depth: torch.Tensor,
    nearest_training_camera_distance: torch.Tensor,
    distance_floor: float,
) -> torch.Tensor:
    """`margin(i) = d_min(i) / r_cam(i)` -- section 7.1, both terms training-only.

    `margin >> 1` means a training camera already stood much closer to this
    primitive than any camera that ever resolved it, so nothing in the training
    set constrains how it looks from there. MEASURED at 2.174 for the sealed
    catastrophic set against 1.256 for matched harmless conjunction members.

    `distance_floor` clamps `r_cam` only. It is the frozen `near_plane` (0.01),
    not a new constant: nothing closer than the near plane is ever rendered, so a
    distance below it cannot describe an observation the rasterizer could make.
    """
    depth = min_training_depth.to(torch.float32)
    distance = nearest_training_camera_distance.to(torch.float32).clamp(min=distance_floor)
    return depth / distance


def activation_threshold(margin: torch.Tensor, activation_ratio: float) -> float:
    """`m0` = the margin above which exactly `activation_ratio` of the population lies.

    This is the inherited activation-ratio rule
    (docs/PROJECT_RGB_SCIENTIFIC_DESIGN.md section 9 step 4, section 12
    Experiment 1: "scaled to the same 1.00% activation ratio"), applied to the
    conditioning threshold rather than to a coefficient. It reads only the
    training-measured margin distribution. It never reads a validation metric, a
    catastrophic frame, or a Gaussian identity list, and it is evaluated exactly
    once -- at the activation step -- and then frozen for the run.
    """
    finite = margin[torch.isfinite(margin)]
    if finite.numel() == 0:
        raise SamplingBoundError("cannot fix m0: no finite exposure margin in the population")
    return float(torch.quantile(finite.to(torch.float64), 1.0 - activation_ratio).item())


def conditioning_weight(margin: torch.Tensor, m0: float) -> torch.Tensor:
    """`w(i) = softplus(margin(i) - m0)` -- section 7.2.

    Smooth, so no primitive crosses a cliff, and strictly positive, so the
    penalty degrades gracefully rather than switching off. A Gaussian is called
    ACTIVE when `margin > m0`, i.e. `w > softplus(0) = ln 2`; that is the
    declared meaning of the activation ratio.
    """
    return torch.nn.functional.softplus(margin - m0)


def unobserved_footprint_area(
    scale_max: torch.Tensor,
    focal_px: float,
    nearest_training_camera_distance: torch.Tensor,
    distance_floor: float,
) -> torch.Tensor:
    """`A(i) = ( s_max(i) * f / r_cam(i) )^2` -- section 7.2, in px^2.

    The footprint the primitive would present at the closest camera that never
    resolved it. Gradients reach `scale_max` only: `r_cam` is a cached geometric
    context scalar and is detached by the caller, because making it
    differentiable would add a second mechanism (a "move away from cameras"
    force) to a work package that is allowed exactly one.
    """
    distance = nearest_training_camera_distance.to(scale_max.dtype).clamp(min=distance_floor)
    return (scale_max * focal_px / distance) ** 2


def penalty_terms(opacity: torch.Tensor, weight: torch.Tensor, area: torch.Tensor) -> torch.Tensor:
    """`alpha(i) * w(i) * A(i)` -- the per-Gaussian summand of section 7.2.

    `alpha` is opacity, so the penalty is on OPAQUE screen-filling primitives: a
    transparent one is harmless however large.
    """
    return opacity * weight * area


# ---------------------------------------------------------------------------
# the training-only observable sweep
# ---------------------------------------------------------------------------

def _project_chunk_cuda(model, cameras: TrainingCameras, backend_cfg, camera_slice):
    """gsplat's own packed projection -- the training rasterizer's projection stage.

    Returns `(gaussian_ids, depths, radii)` for the (camera, Gaussian) pairs the
    rasterizer would actually draw. gsplat's packed output contains ONLY valid
    entries, and its validity test is
    `det > 0 AND near < depth < far AND the projected footprint rectangle
    intersects the image` -- which is precisely the union semantics of the
    inherited `icshm.diagnostics.pr4d.covers_image`, never the centre-in-image
    test that `docs/PROJECT_RGB_PR4D_KNOWN_GAP.md` records as wrong for this
    population. `opacities` is passed for the same tighter radius bound
    `gsplat.rasterization` itself uses, so visibility here and visibility during
    training are the same verdict.
    """
    import gsplat

    results = gsplat.fully_fused_projection(
        means=model.means.detach(),
        covars=None,
        quats=model.quats.detach(),
        scales=model.activated_scales().detach(),
        viewmats=cameras.world_to_camera[camera_slice],
        Ks=cameras.K[camera_slice],
        width=cameras.width,
        height=cameras.height,
        eps2d=backend_cfg.eps2d,
        near_plane=backend_cfg.near_plane,
        far_plane=backend_cfg.far_plane,
        radius_clip=backend_cfg.radius_clip_px,
        packed=True,
        sparse_grad=False,
        calc_compensations=False,
        camera_model="pinhole",
        opacities=model.activated_opacities().detach(),
    )
    _batch_ids, _camera_ids, gaussian_ids, radii, _means2d, depths, _conics, _comp = results
    radius = radii.to(torch.float32)
    if radius.ndim == 2:  # [nnz, 2] in gsplat 1.5.3; reduce to the larger semi-axis
        radius = radius.amax(dim=1)
    return gaussian_ids.to(torch.int64), depths.to(torch.float32), radius


def _project_chunk_torch_reference(model, cameras: TrainingCameras, backend_cfg, camera_slice):
    """gsplat's pure-torch reference implementation of the same projection.

    NOT a scientific path -- it omits the opacity-tightened radius bound the CUDA
    kernel applies -- but it is gsplat's own code, runs on CPU, and lets the
    mathematical rule and the whole refresh/serialisation path be tested without
    a GPU. The production runner refuses a run whose recorded backend is this one.
    """
    from gsplat.cuda._torch_impl import _fully_fused_projection, _quat_scale_to_covar_preci

    covars, _ = _quat_scale_to_covar_preci(
        model.quats.detach(), model.activated_scales().detach(), compute_preci=False, triu=False,
    )
    radii, _means2d, depths, _conics, _comp = _fully_fused_projection(
        means=model.means.detach(),
        covars=covars,
        viewmats=cameras.world_to_camera[camera_slice],
        Ks=cameras.K[camera_slice],
        width=cameras.width,
        height=cameras.height,
        eps2d=backend_cfg.eps2d,
        near_plane=backend_cfg.near_plane,
        far_plane=backend_cfg.far_plane,
    )
    radius = radii.to(torch.float32).amax(dim=-1)          # [C, N]
    visible = radius > 0
    camera_index, gaussian_ids = torch.nonzero(visible, as_tuple=True)
    return gaussian_ids, depths[camera_index, gaussian_ids].to(torch.float32), radius[camera_index, gaussian_ids]


@torch.no_grad()
def sweep_training_observables(
    model, cameras: TrainingCameras, backend_cfg, camera_chunk: int = 16,
) -> dict:
    """`d_min`, `r_cam`, `max_projected_radius_px` and observed-view counts.

    Chunked over cameras purely for memory; min/max/count are associative, so the
    result does not depend on `camera_chunk`. Returns the backend that actually
    produced the visibility verdict so the caller can record it.
    """
    device = model.means.device
    n = int(model.means.shape[0])
    if cameras.world_to_camera.device != device:
        cameras = TrainingCameras(
            frame_ids=cameras.frame_ids,
            world_to_camera=cameras.world_to_camera.to(device),
            centers=cameras.centers.to(device),
            K=cameras.K.to(device),
            width=cameras.width, height=cameras.height, focal_px=cameras.focal_px,
        )

    d_min = torch.full((n,), float("inf"), dtype=torch.float32, device=device)
    max_radius = torch.zeros(n, dtype=torch.float32, device=device)
    observed_views = torch.zeros(n, dtype=torch.int64, device=device)
    r_cam = torch.full((n,), float("inf"), dtype=torch.float32, device=device)

    # Resolved ONCE, on the first chunk, so a mid-sweep failure can never mix two
    # visibility definitions into one set of observables.
    first = slice(0, min(camera_chunk, cameras.num_cameras))
    try:
        backend = BACKEND_CUDA_PACKED
        pending = _project_chunk_cuda(model, cameras, backend_cfg, first)
    except (ImportError, RuntimeError, AttributeError, NotImplementedError):
        backend = BACKEND_TORCH_REFERENCE
        pending = _project_chunk_torch_reference(model, cameras, backend_cfg, first)
    project = _project_chunk_cuda if backend == BACKEND_CUDA_PACKED else _project_chunk_torch_reference

    means = model.means.detach()
    for start in range(0, cameras.num_cameras, camera_chunk):
        camera_slice = slice(start, min(start + camera_chunk, cameras.num_cameras))
        if pending is not None:
            ids, depths, radius = pending
            pending = None
        else:
            ids, depths, radius = project(model, cameras, backend_cfg, camera_slice)

        if ids.numel():
            d_min.scatter_reduce_(0, ids, depths, reduce="amin")
            max_radius.scatter_reduce_(0, ids, radius, reduce="amax")
            observed_views.scatter_add_(0, ids, torch.ones_like(ids))

        # Distance to the nearest TRAINING camera centre, observed or not.
        distances = torch.cdist(means, cameras.centers[camera_slice]).amin(dim=1)
        torch.minimum(r_cam, distances, out=r_cam)

    observed = observed_views > 0
    d_min = torch.where(observed, d_min, torch.full_like(d_min, float("nan")))
    return {
        "d_min": d_min,
        "r_cam": r_cam,
        "max_projected_radius_px": max_radius,
        "observed_views": observed_views,
        "observed": observed,
        "visibility_backend": backend,
    }


# ---------------------------------------------------------------------------
# the trainer-facing component
# ---------------------------------------------------------------------------

def _quantiles(values: torch.Tensor) -> dict:
    finite = values[torch.isfinite(values)].to(torch.float32)
    if finite.numel() == 0:
        return {"n": 0}
    probs = torch.tensor([0.01, 0.10, 0.50, 0.90, 0.99, 1.0], device=finite.device)
    q = torch.quantile(finite, probs)
    return {
        "n": int(finite.numel()), "mean": float(finite.mean()),
        "q01": float(q[0]), "q10": float(q[1]), "median": float(q[2]),
        "q90": float(q[3]), "q99": float(q[4]), "max": float(q[5]),
    }


class SamplingBound:
    """One mechanism, switchable, with no path to a validation camera.

    It touches the loss and nothing else. It does not change initialization,
    does not write Gaussian scale or opacity directly, does not call into
    `DefaultStrategy`, does not alter the renderer, and contributes no gradient
    to `means2d` -- so the densification gradient statistic gsplat's strategy
    reads is produced by the RGB loss alone, exactly as in the frozen reference.
    Its effect on topology is indirect and MEASURED, never imposed.
    """

    def __init__(self, config: SamplingBoundConfig, cameras: TrainingCameras, backend_cfg,
                 camera_chunk: int = 16):
        if config.mode == MODE_BASELINE:
            raise SamplingBoundError(
                "SamplingBound must not be constructed for mode 'baseline'; use "
                "build_sampling_bound, which returns None so the frozen path is untouched"
            )
        self.config = config
        self.cameras = cameras
        self.backend_cfg = backend_cfg
        self.camera_chunk = int(camera_chunk)

        # Frozen scientific state: resolved exactly once, at the activation step.
        self.m0: Optional[float] = None
        self.lambda_b: Optional[float] = None
        self.frozen_at_step: Optional[int] = None
        self.reference_rgb_loss: Optional[float] = None
        self.reference_penalty_mass: Optional[float] = None

        # Cached per-Gaussian observables; length is checked against the live
        # population on every use, so a clone/split/prune cannot desynchronise it.
        self._d_min: Optional[torch.Tensor] = None
        self._r_cam: Optional[torch.Tensor] = None
        self._margin: Optional[torch.Tensor] = None
        self._observed: Optional[torch.Tensor] = None
        self._max_radius: Optional[torch.Tensor] = None
        self._computed_at_step: Optional[int] = None
        self._visibility_backend: Optional[str] = None
        self._refresh_count = 0

        self._rgb_loss_window = deque(maxlen=config.recompute_every)
        self._last_statistics: dict = {}

    # -- schedule ----------------------------------------------------------

    @property
    def mode(self) -> str:
        return self.config.mode

    def is_active(self, completed_step: int) -> bool:
        return completed_step >= self.config.activation_step and self.lambda_b is not None

    def _cache_is_valid(self, n: int) -> bool:
        return self._margin is not None and int(self._margin.shape[0]) == n

    def observe_rgb_loss(self, value: float) -> None:
        """Feed the RGB objective so the activation-step reference can be formed.

        The reference is the mean RGB loss over the `recompute_every` steps
        ENDING at the activation step: a deterministic, seeded, training-only
        window, and the closest available reading of "the current reference RGB
        objective at activation" without a second render sweep.
        """
        if math.isfinite(value):
            self._rgb_loss_window.append(float(value))

    def refresh(self, model, completed_step: int) -> None:
        """Recompute the cached training-only observables from the live model.

        The finiteness check on the OBSERVED subset is a tripwire, not a
        formality. `observed` means gsplat's projection returned a valid entry,
        which requires a finite depth, which requires a finite position -- so a
        non-finite margin or `r_cam` inside the observed set is impossible unless
        something upstream has already gone wrong. Once, it silently had. Costing
        one sync per refresh (300 in a 30k run, not per step) to turn that into a
        loud stop is worth it.
        """
        result = sweep_training_observables(model, self.cameras, self.backend_cfg, self.camera_chunk)
        observed = result["observed"]
        margin = exposure_margin(result["d_min"], result["r_cam"], self.config.distance_floor)
        if bool(observed.any()):
            bad_margin = int((~torch.isfinite(margin[observed])).sum())
            bad_r_cam = int((~torch.isfinite(result["r_cam"][observed])).sum())
            if bad_margin or bad_r_cam:
                raise SamplingBoundError(
                    f"at step {completed_step}, {bad_margin} observed Gaussians have a non-finite "
                    f"exposure_margin and {bad_r_cam} a non-finite r_cam. An observed primitive has a "
                    "finite depth by construction, so this means the model itself already went "
                    "non-finite upstream; refusing to build a penalty on it"
                )
        self._d_min = result["d_min"]
        self._r_cam = result["r_cam"]
        self._observed = observed
        self._max_radius = result["max_projected_radius_px"]
        self._margin = margin
        self._visibility_backend = result["visibility_backend"]
        self._computed_at_step = int(completed_step)
        self._refresh_count += 1

    def maybe_refresh(self, model, completed_step: int) -> bool:
        """Refresh on the declared cadence, or whenever the population changed.

        The cadence is Mip-Splatting's own `m = 100` (Yu et al. 2023 section 6.1,
        "we recompute the sampling rate of each 3D Gaussian every m = 100
        iterations ... as we found the 3D Gaussian centers remain relatively
        stable"), which coincides with this project's frozen `refine_every` and
        `scalar_every`. The population check is not an optimisation: it is what
        makes a clone/split/prune unable to leave stale per-Gaussian state behind.
        """
        n = int(model.means.shape[0])
        due = self._computed_at_step is None or (completed_step - self._computed_at_step) >= self.config.recompute_every
        if not (due or not self._cache_is_valid(n)):
            return False
        self.refresh(model, completed_step)
        return True

    # -- the frozen parameters --------------------------------------------

    def freeze_scientific_parameters(self, model, completed_step: int) -> dict:
        """Resolve `m0` and `lambda_B` once, from training-only statistics.

        `m0`  -- the `1 - activation_ratio` quantile of the measured margin, so
                 exactly `activation_ratio` of the population is active.
                 `B_global` does not use `m0` for its weight (its `w == 1`), but
                 resolves and records it anyway so the two arms are described by
                 the same numbers.
        `lambda_B` -- scaled so the penalty equals `strength_ratio` of the
                 reference RGB objective at this step. Applied identically to
                 both arms, which IS the equal-initial-strength matching frozen
                 success criterion level 5 requires: the arms differ only in
                 whether the strength is concentrated on the conditioned
                 population or spread over the whole one.

        No validation metric, extrapolation image, catastrophic frame or Gaussian
        identity is read. Called exactly once; calling it twice is an error, so a
        coefficient cannot be quietly re-fitted later in the run.
        """
        if self.lambda_b is not None:
            raise SamplingBoundError("sampling-bound parameters are already frozen; refusing to re-fit")
        if not self._rgb_loss_window:
            raise SamplingBoundError("cannot freeze lambda_B: no RGB loss was observed before the activation step")
        if not self._cache_is_valid(int(model.means.shape[0])):
            self.refresh(model, completed_step)

        self.m0 = activation_threshold(self._margin, self.config.activation_ratio)
        reference_rgb = sum(self._rgb_loss_window) / len(self._rgb_loss_window)

        with torch.no_grad():
            mass = float(self._penalty_mass(model).item())
        if not (mass > 0.0 and math.isfinite(mass)):
            raise SamplingBoundError(f"cannot freeze lambda_B: penalty mass at activation is {mass}")

        self.lambda_b = self.config.strength_ratio * reference_rgb / mass
        self.reference_rgb_loss = float(reference_rgb)
        self.reference_penalty_mass = mass
        self.frozen_at_step = int(completed_step)
        return self.frozen_parameters()

    def frozen_parameters(self) -> dict:
        return {
            "mode": self.config.mode,
            "m0": self.m0,
            "lambda_b": self.lambda_b,
            "frozen_at_step": self.frozen_at_step,
            "reference_rgb_loss": self.reference_rgb_loss,
            "reference_penalty_mass": self.reference_penalty_mass,
            "reference_rgb_loss_window": len(self._rgb_loss_window),
            "activation_ratio": self.config.activation_ratio,
            "strength_ratio": self.config.strength_ratio,
            "visibility_backend": self._visibility_backend,
        }

    # -- the penalty -------------------------------------------------------

    def _weights(self, margin: torch.Tensor) -> torch.Tensor:
        """`w`, detached, for the margins it is given -- never for the whole population.

        Taking the margin as an argument is not a style choice. `margin` is NaN
        for every Gaussian no training view ever drew, so a full-population `w`
        carries NaN into the graph; see `_penalty_mass`. `B_global` is `w == 1`:
        no per-Gaussian conditioning, and no softplus for a NaN to pass through.
        """
        if self.config.mode == MODE_GLOBAL:
            return torch.ones_like(margin)
        if self.m0 is None:
            raise SamplingBoundError("conditioning weight requested before m0 was frozen")
        return conditioning_weight(margin, self.m0)

    def _penalty_mass(self, model) -> torch.Tensor:
        """`mean over observed i of alpha(i) w(i) A(i)`.

        The mean runs over Gaussians observed by at least one training view, in
        BOTH arms, so the two are matched on population as well as on strength.
        A Gaussian no training view ever drew has no training observation to be
        bounded against; `exposure_margin` is undefined there by construction.

        THE PARAMETERS ARE INDEXED BEFORE THE ARITHMETIC, AND THAT IS LOAD-BEARING.
        Building the full-population terms and masking afterwards -- which is what
        this did until the 20260907T082415Z run -- keeps the FORWARD value finite
        while leaving `0 * NaN = NaN` in the BACKWARD for exactly the excluded
        Gaussians. Adam then writes NaN into their opacity and scale, `isfinite(loss)`
        sees nothing wrong because the forward is clean, and the run dies later for
        no visible reason. Indexing first means the undefined entries never enter
        the graph at all, which is what "excluded" was always supposed to mean.
        """
        n = int(model.means.shape[0])
        if not self._cache_is_valid(n):
            raise SamplingBoundError(
                f"sampling-bound state holds {0 if self._margin is None else self._margin.shape[0]} "
                f"entries for {n} Gaussians; refresh before use"
            )
        observed = self._observed
        if not bool(observed.any()):
            raise SamplingBoundError("no Gaussian is observed by any training view")

        scale_max = torch.exp(model.log_scales[observed]).amax(dim=-1)
        opacity = torch.sigmoid(model.opacity_logits[observed])
        area = unobserved_footprint_area(
            scale_max, self.cameras.focal_px, self._r_cam[observed], self.config.distance_floor,
        )
        terms = penalty_terms(opacity, self._weights(self._margin[observed]), area)
        return terms.mean()

    def penalty(self, model, completed_step: int) -> Optional[torch.Tensor]:
        """The loss term, or None when the bound is not yet active.

        None -- not zero -- so an inactive bound cannot perturb the frozen
        arithmetic even by adding a zero tensor to it.
        """
        if not self.is_active(completed_step):
            return None
        return self.lambda_b * self._penalty_mass(model)

    # -- instrumentation ---------------------------------------------------

    @torch.no_grad()
    def statistics(self, model, completed_step: int) -> dict:
        """Lightweight event statistics for the mechanistic check.

        Deliberately NOT a per-Gaussian ancestry system: PR4-D established that
        ancestry across a refine step is UNRECOVERABLE, and PR4-F is not the
        place to relitigate that. What is recorded is the prospectively defined
        risk population and its parameter distributions over time.
        """
        n = int(model.means.shape[0])
        stats = {
            "step": int(completed_step),
            "mode": self.config.mode,
            "num_gaussians": n,
            "cache_step": self._computed_at_step,
            "refresh_count": self._refresh_count,
            "visibility_backend": self._visibility_backend,
            "active_ratio": None,
            "num_active": None,
            "num_observed": None,
            "penalty": None,
            "lambda_b": self.lambda_b,
            "m0": self.m0,
        }
        if not self._cache_is_valid(n):
            return stats

        observed = self._observed
        stats["num_observed"] = int(observed.sum())
        stats["margin"] = _quantiles(self._margin[observed])
        stats["max_projected_radius_px"] = _quantiles(self._max_radius[observed])
        scale_max = torch.exp(model.log_scales).amax(dim=-1)
        opacity = torch.sigmoid(model.opacity_logits)

        if self.m0 is not None:
            active = observed & (self._margin > self.m0)
            stats["num_active"] = int(active.sum())
            stats["active_ratio"] = float(active.sum() / max(int(observed.sum()), 1))
            stats["active_opacity"] = _quantiles(opacity[active])
            stats["active_scale_max"] = _quantiles(scale_max[active])
            stats["active_margin"] = _quantiles(self._margin[active])
            stats["active_footprint_px"] = _quantiles(self._max_radius[active])
        stats["population_opacity"] = _quantiles(opacity)
        stats["population_scale_max"] = _quantiles(scale_max)
        if self.is_active(completed_step):
            stats["penalty"] = float(self.lambda_b * self._penalty_mass(model))
        self._last_statistics = stats
        return stats

    # -- serialisation -----------------------------------------------------

    def state_dict(self) -> dict:
        """Everything needed to resume the run bit-identically.

        The cached observables travel with the frozen coefficients: recomputing
        them on resume at an off-cadence step would give a resumed run a
        different trajectory from an uninterrupted one.
        """
        return {
            "version": 1,
            "mode": self.config.mode,
            "m0": self.m0,
            "lambda_b": self.lambda_b,
            "frozen_at_step": self.frozen_at_step,
            "reference_rgb_loss": self.reference_rgb_loss,
            "reference_penalty_mass": self.reference_penalty_mass,
            "rgb_loss_window": list(self._rgb_loss_window),
            "computed_at_step": self._computed_at_step,
            "refresh_count": self._refresh_count,
            "visibility_backend": self._visibility_backend,
            "d_min": None if self._d_min is None else self._d_min.detach().cpu(),
            "r_cam": None if self._r_cam is None else self._r_cam.detach().cpu(),
            "observed": None if self._observed is None else self._observed.detach().cpu(),
            "max_projected_radius_px": None if self._max_radius is None else self._max_radius.detach().cpu(),
        }

    def load_state_dict(self, state: dict, device=None) -> None:
        if state.get("mode") != self.config.mode:
            raise SamplingBoundError(
                f"checkpoint holds sampling-bound mode {state.get('mode')!r} but this run is "
                f"{self.config.mode!r}; that is a different experiment, not a resume"
            )
        self.m0 = state["m0"]
        self.lambda_b = state["lambda_b"]
        self.frozen_at_step = state["frozen_at_step"]
        self.reference_rgb_loss = state["reference_rgb_loss"]
        self.reference_penalty_mass = state["reference_penalty_mass"]
        self._rgb_loss_window = deque(state["rgb_loss_window"], maxlen=self.config.recompute_every)
        self._computed_at_step = state["computed_at_step"]
        self._refresh_count = state["refresh_count"]
        self._visibility_backend = state["visibility_backend"]
        target = device if device is not None else self.cameras.centers.device

        def _restore(key, dtype):
            value = state.get(key)
            return None if value is None else value.to(device=target, dtype=dtype)

        self._d_min = _restore("d_min", torch.float32)
        self._r_cam = _restore("r_cam", torch.float32)
        self._observed = _restore("observed", torch.bool)
        self._max_radius = _restore("max_projected_radius_px", torch.float32)
        self._margin = (
            None if self._d_min is None
            else exposure_margin(self._d_min, self._r_cam, self.config.distance_floor)
        )


def build_sampling_bound(config: SamplingBoundConfig, cameras: TrainingCameras, backend_cfg,
                         camera_chunk: int = 16) -> Optional[SamplingBound]:
    """None for `baseline`, so the frozen training path executes unmodified."""
    if config.mode == MODE_BASELINE:
        return None
    return SamplingBound(config, cameras, backend_cfg, camera_chunk=camera_chunk)


__all__ = [
    "BACKEND_CUDA_PACKED", "BACKEND_TORCH_REFERENCE", "MODES", "MODE_BASELINE",
    "MODE_CONDITIONED", "MODE_GLOBAL", "SamplingBound", "SamplingBoundConfig",
    "SamplingBoundError", "SamplingBoundLeakageError", "TrainingCameras",
    "activation_threshold", "build_sampling_bound", "build_training_cameras",
    "conditioning_weight", "exposure_margin", "penalty_terms",
    "sweep_training_observables", "unobserved_footprint_area",
]
