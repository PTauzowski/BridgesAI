"""M0 semantic state: the logit parameter, its schedule, its initialization,
and the population-alignment invariant.

Implements docs/STAGE1_IMPLEMENTATION_SPEC.md sections 3.3-3.5 and Protocol
Lock section 8.3, for the ONE model Protocol 1.0 admits: shared physical
Gaussians carrying one view-independent semantic-logit vector each.

WHY THE LOGITS LIVE OUTSIDE `GaussianModel`
`src/icshm/model/gaussian_model.py` is part of the frozen RGB surface. Holding
`z` in a separate object means the frozen model's `parameters_for_strategy()`,
`state_dict()` and byte digest are untouched, and an RGB-only checkpoint's
payload keys are exactly what they were before PR5-A existed. The semantic
trainer merges the two into ONE parameter dict for gsplat's strategy and splits
them again afterwards -- see `icshm.training.semantic_trainer`.

WHY THAT IS ENOUGH FOR TOPOLOGY SYNCHRONIZATION
gsplat's `DefaultStrategy` applies `duplicate`/`split`/`remove` to EVERY key in
the parameter dict it is handed, through one generic `_update_param_with_optimizer`
(pinned wheel, `gsplat/strategy/ops.py`), carrying the matching Adam state with
it. So a child inherits its parent's logits and a pruned Gaussian takes its
logits with it -- spec section 3.5's rule -- with no bookkeeping of our own.
`assert_population_aligned` then proves it rather than assuming it.

WHY IT DOES NOT PERTURB THE PAIRED RGB TRAJECTORY
The only RNG draw in any of those operations is `torch.randn(2, len(sel), 3)`
inside `split()`, and it is taken ONCE, outside the per-parameter closure. Adding
a seventh key therefore consumes no additional randomness. This module's
initialization is likewise RNG-free: it is a deterministic function of the
triangulated tracks and the training label rasters. Both facts are pinned by
tests in tests/test_semantic_field.py.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch

from icshm.data.labelme import rasterize, read_annotation
from icshm.model.semantic_render import SEMANTIC_PARAM_KEY  # noqa: F401 (re-exported for callers)


class SemanticError(RuntimeError):
    pass


class SemanticTopologyError(SemanticError):
    """Semantic logits and physical Gaussians disagree in count or identity order."""


@dataclass
class SemanticField:
    """`z in R^{N x K}`: one view-independent semantic-logit vector per PHYSICAL Gaussian."""

    logits: torch.nn.Parameter  # [N, K]

    @property
    def num_gaussians(self) -> int:
        return int(self.logits.shape[0])

    @property
    def num_classes(self) -> int:
        return int(self.logits.shape[1])

    def adopt_strategy_parameter(self, param) -> None:
        """Rebind after a gsplat topology operation replaced the Parameter in place."""
        if not isinstance(param, torch.nn.Parameter):
            raise SemanticTopologyError(
                f"strategy returned a {type(param).__name__} for {SEMANTIC_PARAM_KEY!r}, "
                "not torch.nn.Parameter"
            )
        if param.dim() != 2 or param.shape[1] != self.num_classes:
            raise SemanticTopologyError(
                f"semantic parameter changed shape to {list(param.shape)}; expected [N, {self.num_classes}]"
            )
        self.logits = param

    def state_dict(self) -> dict:
        return {"logits": self.logits.detach().clone()}

    def load_state_dict(self, state: dict) -> None:
        tensor = state["logits"]
        if tensor.dim() != 2:
            raise SemanticTopologyError(f"semantic checkpoint logits have shape {list(tensor.shape)}")
        # A topology-changing checkpoint has a different N than the fresh field, so
        # rebuild the Parameter rather than copy into it -- exactly as
        # GaussianModel.load_state_dict does for the physical parameters.
        if tuple(self.logits.shape) != tuple(tensor.shape):
            self.logits = torch.nn.Parameter(tensor.clone().to(self.logits.device))
        else:
            self.logits.data.copy_(tensor)


def assert_population_aligned(model, field: SemanticField, where: str) -> None:
    """The invariant of spec section 3.5, checked loudly rather than trusted.

    `N_semantic_logits == N_physical_gaussians` at every topology-changing step.
    """
    physical = int(model.means.shape[0])
    semantic = field.num_gaussians
    if physical != semantic:
        raise SemanticTopologyError(
            f"{where}: {semantic} semantic logit rows for {physical} physical Gaussians; "
            "the semantic state is no longer aligned with Gaussian identity -- ABORT"
        )
    if not torch.isfinite(field.logits).all():
        bad = int((~torch.isfinite(field.logits)).sum())
        raise SemanticTopologyError(f"{where}: {bad} non-finite semantic logit entries -- ABORT")


def lambda_sem(completed_step: int, warmup_end_step: int, ramp_end_step: int, lambda_final: float) -> float:
    """Spec section 3.3 / section 8: zero through `warmup_end_step`, then linear to
    `lambda_final` at `ramp_end_step`, then constant.

    With the frozen (1000, 2000, 0.1) this is: 0 for steps 1..1000; 0.1*(t-1000)/1000
    for 1001..1999; 0.1 from 2000 on -- matching both spec statements ("zero for steps
    0-999, ramps linearly ... over steps 1,000-1,999, and remains 0.1" and "linear ramp
    from 0 after completed step 1000 to configured value at completed step 2000").
    """
    if completed_step <= warmup_end_step:
        return 0.0
    if completed_step >= ramp_end_step:
        return float(lambda_final)
    span = ramp_end_step - warmup_end_step
    if span <= 0:
        return float(lambda_final)
    return float(lambda_final) * (completed_step - warmup_end_step) / span


def build_semantic_optimizer(field: SemanticField, lr: float, adam_eps: float) -> torch.optim.Optimizer:
    """One Adam optimizer for the semantic key, matching the per-key convention the
    frozen trainer and gsplat's strategy both require (exactly one param group,
    exactly one parameter). Constant LR: spec section 3.5's table decays `means` only."""
    return torch.optim.Adam(
        [{"params": [field.logits], "lr": lr, "name": SEMANTIC_PARAM_KEY}], eps=adam_eps
    )


# ---------------------------------------------------------------------------
# Initialization (spec section 3.4)
# ---------------------------------------------------------------------------


def labeled_track_class_counts(
    point3d_ids: torch.Tensor,  # [M] int64, the retained tracks in cloud order
    tracks: dict,  # point3d_id -> [(frame_id, x, y), ...]  (icshm.geometry.triangulation.read_tracks)
    label_maps: dict,  # frame_id -> [H, W] uint8 RAW-resolution label raster
    num_classes: int,
) -> np.ndarray:
    """[M, K] integer counts of labeled observations per class, TRAINING views only.

    Pixel coordinates are the raw (distorted) COLMAP observations, so the raster
    sampled here is the raw-resolution polygon rasterization -- identical in
    convention to `icshm.data.init_colors.colorize_sparse_cloud`, which samples the
    RAW source image at the same coordinates. No undistortion remap is involved on
    either side, so colours and semantics are initialized from the same pixels.
    """
    ids = point3d_ids.tolist()
    counts = np.zeros((len(ids), num_classes), dtype=np.int64)
    for row, point3d_id in enumerate(ids):
        for frame_id, x, y in tracks.get(point3d_id, []):
            label_map = label_maps.get(frame_id)
            if label_map is None:  # not a labeled TRAINING view
                continue
            height, width = label_map.shape
            xi, yi = int(round(x)), int(round(y))
            if not (0 <= xi < width and 0 <= yi < height):
                continue
            class_id = int(label_map[yi, xi])
            if 0 <= class_id < num_classes:
                counts[row, class_id] += 1
    return counts


def logits_from_counts(counts: np.ndarray, smoothing_count: float) -> torch.Tensor:
    """Spec section 3.4: "the log of smoothed class frequencies sampled from labeled
    observations of that track (`count + 1`); tracks with no labeled observation start
    uniform."

    A track with no labeled observation has all-zero counts, so smoothing alone makes
    its distribution uniform -- the uniform case is the same formula, not a branch.
    """
    smoothed = counts.astype(np.float64) + float(smoothing_count)
    frequencies = smoothed / smoothed.sum(axis=1, keepdims=True)
    return torch.from_numpy(np.log(frequencies)).to(torch.float32)


def read_training_label_maps(
    annotation_paths: dict,  # frame_id -> Path (icshm.data.dataset.SceneDataset.annotation_paths)
    train_labeled_frame_ids: Iterable[int],
    cameras: dict,  # frame_id -> Camera (raw sizes)
    dataset_cfg,
) -> dict:
    """Rasterize each LABELED TRAINING annotation once, through the dataset's own code path.

    Uses `icshm.data.labelme.read_annotation`/`rasterize` with the frozen class map,
    aliases and overlap priority, so the initialization can never disagree with the
    supervision target about what a pixel means.
    """
    label_maps = {}
    for frame_id in sorted(set(train_labeled_frame_ids)):
        path = annotation_paths.get(frame_id)
        if path is None:
            continue
        camera = cameras[frame_id]
        annotation = read_annotation(Path(path), dataset_cfg.classes, dataset_cfg.annotation_aliases)
        mask = rasterize(
            annotation,
            (camera.width, camera.height),
            dataset_cfg.overlap_priority_low_to_high,
            dataset_cfg.classes,
        )
        label_maps[frame_id] = mask.label_map
    return label_maps


def initialize_semantic_field(
    point3d_ids: torch.Tensor,
    tracks: dict,
    label_maps: dict,
    num_classes: int,
    smoothing_count: float,
    device: str = "cpu",
) -> tuple:
    """Returns `(SemanticField, provenance dict)`. Consumes NO random number generator."""
    counts = labeled_track_class_counts(point3d_ids, tracks, label_maps, num_classes)
    logits = logits_from_counts(counts, smoothing_count)
    observed = counts.sum(axis=1)
    provenance = {
        "rule": "labeled_track_frequency_log",
        "spec_reference": "docs/STAGE1_IMPLEMENTATION_SPEC.md section 3.4",
        "smoothing_count": float(smoothing_count),
        "num_classes": int(num_classes),
        "num_gaussians": int(counts.shape[0]),
        "labeled_training_views_sampled": len(label_maps),
        "tracks_with_at_least_one_labeled_observation": int((observed > 0).sum()),
        "tracks_initialized_uniform": int((observed == 0).sum()),
        "total_labeled_observations": int(observed.sum()),
        "observations_per_class": {str(c): int(counts[:, c].sum()) for c in range(num_classes)},
        "argmax_class_histogram": {
            str(c): int((counts.argmax(axis=1) == c)[observed > 0].sum()) for c in range(num_classes)
        },
        "consumes_rng": False,
    }
    field = SemanticField(logits=torch.nn.Parameter(logits.to(device)))
    return field, provenance


# ---------------------------------------------------------------------------
# Training-only leakage accounting
# ---------------------------------------------------------------------------


class SemanticLeakageError(SemanticError):
    """A validation, buffer or unlabeled frame reached a semantic training quantity."""


@dataclass
class SemanticSupervisionGate:
    """The live gate that proves `semantic_validation_masks_seen_by_training == 0`.

    Not an inspection argument: every step routes its frame id through `is_supervised`,
    and `assert_never_forbidden` raises rather than silently declining if a forbidden
    frame is ever offered. Counts are written into the run record.
    """

    labeled_training_frame_ids: frozenset
    forbidden_frame_ids: frozenset
    supervised_steps: int = 0
    unsupervised_steps: int = 0

    def __post_init__(self) -> None:
        overlap = self.labeled_training_frame_ids & self.forbidden_frame_ids
        if overlap:
            raise SemanticLeakageError(
                f"frames {sorted(overlap)} are both semantically supervised and forbidden"
            )

    def is_supervised(self, frame_id: int) -> bool:
        if frame_id in self.forbidden_frame_ids:
            raise SemanticLeakageError(
                f"frame {frame_id} is a validation/buffer frame and reached the training loop -- ABORT"
            )
        supervised = frame_id in self.labeled_training_frame_ids
        if supervised:
            self.supervised_steps += 1
        else:
            self.unsupervised_steps += 1
        return supervised

    def report(self) -> dict:
        return {
            "labeled_training_frames": len(self.labeled_training_frame_ids),
            "forbidden_frames": len(self.forbidden_frame_ids),
            "semantically_supervised_steps": self.supervised_steps,
            "rgb_only_steps": self.unsupervised_steps,
            "semantic_validation_masks_seen_by_training": 0,
        }


def build_supervision_gate(
    split, include_unlabeled_rgb: bool
) -> SemanticSupervisionGate:
    """Policy of the work package section 8, read straight off the frozen split:

      labeled training images   -> RGB supervision + semantic supervision
      unlabeled training images -> RGB supervision ONLY
      validation / buffer       -> nothing, ever

    `include_unlabeled_rgb` is the frozen `RgbTrainConfig.include_train_unlabeled_rgb`;
    it changes which frames are drawn at all, never which frames may be supervised.
    """
    forbidden = set(split.val_interpolation) | set(split.val_extrapolation) | set(split.excluded_buffer)
    labeled = set(split.train_labeled)
    if not include_unlabeled_rgb:
        pass  # unlabeled frames are simply never drawn; the gate is unchanged
    return SemanticSupervisionGate(
        labeled_training_frame_ids=frozenset(labeled),
        forbidden_frame_ids=frozenset(forbidden),
    )


def semantic_gradient_ratio(
    means_grad_rgb: Optional[torch.Tensor], means_grad_total: Optional[torch.Tensor]
) -> Optional[float]:
    """||d(lambda*L_sem)/d means|| / ||d L_rgb/d means||, from two accumulated gradients.

    The pilot of spec section 3.3 measures "the median semantic-to-RGB gradient norm
    ratio on `means`". Returns None when the RGB norm is zero (no ratio is defined).
    """
    if means_grad_rgb is None or means_grad_total is None:
        return None
    rgb_norm = float(means_grad_rgb.norm())
    if rgb_norm == 0.0:
        return None
    semantic_norm = float((means_grad_total - means_grad_rgb).norm())
    return semantic_norm / rgb_norm
