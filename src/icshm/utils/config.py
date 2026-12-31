"""Typed config loading, resolution, and hashing.

Implements docs/STAGE1_IMPLEMENTATION_SPEC.md section 6.18: load YAML into typed
dataclasses, reject unknown keys, and emit a canonical YAML/SHA-256 hash. No
schema-version framework, registry, or plugin system is used — every config
type is an explicit, hand-written dataclass matching section 10 of the spec.
"""

import copy
import hashlib
from dataclasses import MISSING, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional, TypeVar, get_args, get_origin

import yaml

T = TypeVar("T")


class ConfigError(ValueError):
    """Invalid YAML, unknown/missing key, disallowed override, or non-canonical value."""


# ---------------------------------------------------------------------------
# configs/dataset/icshm2026.yaml (spec section 10.1)
# ---------------------------------------------------------------------------


@dataclass
class ExpectedCounts:
    labeled_images: int
    annotations: int
    unlabeled_images: int
    cameras: int
    width: int
    height: int


@dataclass
class UndistortConfig:
    enabled: bool
    output_width: int
    output_height: int
    keep_original_K: bool
    rgb_interpolation: str
    mask_interpolation: str
    invalid_pixel_policy: str


@dataclass
class NormalizationConfig:
    center: str
    radius: str
    target_radius: float


@dataclass
class CameraConfig:
    expected_model: str
    pose_convention: str
    quaternion_order: str
    output_projection: str
    undistort: UndistortConfig
    normalization: NormalizationConfig


@dataclass
class ReprojectionThreshold:
    floor_px: float
    median_multiplier: float


@dataclass
class InitializationConfig:
    points3d_path: Optional[str]
    fallback: str
    min_track_views: int
    min_ray_angle_deg: float
    min_positive_depth_fraction: float
    reprojection_threshold: ReprojectionThreshold
    robust_loss: str
    min_usable_points: int
    color_source: str
    semantic_smoothing_count: float


@dataclass
class ManifestConfig:
    algorithm: str
    include_raw_bytes: bool


@dataclass
class DatasetConfig:
    name: str
    root: str
    images_dir: str
    annotations_dir: str
    unlabeled_images_dir: str
    colmap_dir: str
    cache_root: str
    expected: ExpectedCounts
    classes: dict
    annotation_aliases: dict
    overlap_priority_low_to_high: list
    unknown_label_policy: str
    out_of_bounds_policy: str
    camera: CameraConfig
    initialization: InitializationConfig
    manifest: ManifestConfig


# ---------------------------------------------------------------------------
# configs/eval/stage1.yaml (spec section 10.5)
# ---------------------------------------------------------------------------


@dataclass
class PsnrMetricConfig:
    data_range: float
    aggregation: list


@dataclass
class SsimMetricConfig:
    data_range: float
    window: int
    sigma: float
    aggregation: str


@dataclass
class LpipsMetricConfig:
    network: str
    version: str
    input_range: list
    aggregation: str
    also_report_networks: list


@dataclass
class SemanticMetricConfig:
    headline_class_ids: list
    also_report_class_ids: list
    aggregation: str
    absent_per_view_class: Any


@dataclass
class OfficialLocalMetricsConfig:
    psnr: PsnrMetricConfig
    ssim: SsimMetricConfig
    lpips: LpipsMetricConfig
    semantic: SemanticMetricConfig


@dataclass
class BoundaryF1Config:
    enabled: bool
    tolerance_native_px: int


@dataclass
class RegionalRgbConfig:
    enabled: bool
    regions: dict
    metrics: list
    min_pixels: int


@dataclass
class PoseDiagnosticConfig:
    variables: list
    correlation: str


@dataclass
class GaussianHealthConfig:
    opacity_quantiles: list
    scale_quantiles: list
    scene_bounds_margin: float


@dataclass
class RenderingProbeConfig:
    enabled: bool
    modes: list
    views: str


@dataclass
class DiagnosticsConfig:
    boundary_f1: BoundaryF1Config
    regional_rgb: RegionalRgbConfig
    pose: PoseDiagnosticConfig
    gaussian_health: GaussianHealthConfig
    rendering_probe: RenderingProbeConfig


@dataclass
class UncertaintyConfig:
    bootstrap_samples: int
    confidence: float
    resample_unit: str
    seed_summary: list


@dataclass
class ArtifactsConfig:
    save_rgb_png: bool
    save_semantic_id_png: bool
    save_semantic_probability_npy: bool
    save_alpha_npy: bool
    save_depth_npy: bool
    save_raw_metrics_csv: bool
    figure_format: str
    deterministic_palette: dict


@dataclass
class EvalConfig:
    name: str
    dataset_config: str
    split_path: str
    subsets: list
    evaluation_resolution_scale: float
    valid_pixels_only: bool
    official_local_metrics: OfficialLocalMetricsConfig
    diagnostics: DiagnosticsConfig
    uncertainty: UncertaintyConfig
    artifacts: ArtifactsConfig


# ---------------------------------------------------------------------------
# configs/train/rgb.yaml, m0.yaml, imbalance_ablation.yaml (spec 10.2-10.4)
# Schema-only in PR1: no trainer consumes these yet (deferred to a GPU
# machine per docs/PROJECT_READINESS_1_REPORT.md), but the config system
# must load, resolve, and hash them like any other frozen config.
# ---------------------------------------------------------------------------


@dataclass
class BackendConfig:
    name: str
    version: str
    packed: bool
    rasterize_mode: str
    sh_degree_max: int
    sh_degree_interval: int
    near_plane: float
    far_plane: float
    radius_clip_px: float
    eps2d: float
    mixed_precision: bool


@dataclass
class RgbLossConfig:
    l1_weight: float
    dssim_weight: float
    ssim_window: int
    ssim_sigma: float


@dataclass
class OptimizerConfig:
    means_lr_initial: float
    means_lr_final: float
    means_lr_max_steps: int
    sh_dc_lr: float
    sh_rest_lr: float
    opacity_lr: float
    scale_lr: float
    quaternion_lr: float
    adam_eps: float


@dataclass
class DensificationConfig:
    strategy: str
    refine_start: int
    refine_stop: int
    refine_every: int
    reset_every: int
    prune_opacity: float
    grow_grad2d: float
    grow_scale3d: float
    grow_scale2d: float
    prune_scale3d: float
    prune_scale2d: float
    absgrad: bool
    revised_opacity: bool
    gradient_source: str


@dataclass
class CheckpointConfig:
    steps: list
    save_on_interrupt: bool
    include_optimizer: bool
    include_rng_state: bool


@dataclass
class MonitoringConfig:
    scalar_every: int
    small_eval_every: int
    early_stopping: bool


@dataclass
class TrainReproducibilityConfig:
    deterministic_algorithms: bool
    cudnn_benchmark: bool
    record_pip_freeze: bool
    record_hardware: bool


@dataclass
class RgbTrainConfig:
    run_prefix: str
    model: str
    dataset_config: str
    split_path: str
    output_root: str
    seed: int
    iterations: int
    image_resolution_scale: float
    crop: Any
    sample_images_uniformly: bool
    include_train_unlabeled_rgb: bool
    backend: BackendConfig
    loss: RgbLossConfig
    optimizer: OptimizerConfig
    densification: DensificationConfig
    checkpoint: CheckpointConfig
    monitoring: MonitoringConfig
    reproducibility: TrainReproducibilityConfig


@dataclass
class SamplingBoundConfig:
    """Project RGB PR4-F Candidate B settings (docs/PROJECT_RGB_PR4E_INTERVENTION_DESIGN.md s7).

    Kept OUT of `RgbTrainConfig` on purpose. `canonical_config_hash` walks every
    dataclass field, so adding even a defaulted field to `RgbTrainConfig` would
    change `train_config_sha256` for the frozen reference config and break the
    identity recorded in every sealed evaluation. Holding the intervention in its
    own config means M1 and M2 can be run against the byte-identical frozen
    training config, which is itself evidence that nothing else moved.

    `camera_chunk` is absent by design: it is a memory knob, has no effect on any
    reduction, and belongs with `tile_size` on the performance side of the
    frozen-vs-tunable boundary.
    """

    mode: str                    # baseline | B_global | B_conditioned
    activation_step: int         # step at which m0 and lambda_B are resolved and frozen
    recompute_every: int         # observable refresh cadence
    activation_ratio: float      # fraction of the population active at the activation step
    strength_ratio: float        # penalty / RGB objective at the activation step
    distance_floor: float        # lower clamp on r_cam, in scene units
    visibility_source: str       # gsplat_projection

    def __post_init__(self) -> None:
        if self.mode not in ("baseline", "B_global", "B_conditioned"):
            raise ConfigError(f"unknown sampling-bound mode {self.mode!r}")
        if self.visibility_source != "gsplat_projection":
            raise ConfigError(f"unknown visibility_source {self.visibility_source!r}")
        if self.activation_step < 1:
            raise ConfigError("activation_step must be >= 1")
        if self.recompute_every < 1:
            raise ConfigError("recompute_every must be >= 1")
        if not 0.0 < self.activation_ratio < 1.0:
            raise ConfigError("activation_ratio must lie strictly inside (0, 1)")
        if not self.strength_ratio > 0.0:
            raise ConfigError("strength_ratio must be > 0")
        if not self.distance_floor > 0.0:
            raise ConfigError("distance_floor must be > 0")


@dataclass
class Pr4fArmConfig:
    """One PR4-F experimental arm: the frozen training config plus one mechanism."""

    arm: str
    run_prefix: str
    base_train_config: str
    expected_base_train_config_sha256: str
    preregistration: str
    expected_preregistration_sha256: str
    sampling_bound: SamplingBoundConfig


@dataclass
class SemanticConfig:
    """M0 semantic block (spec section 3.3 / 10.3).

    The last three fields were IMPLICIT in spec section 10.3 and explicit only in
    prose (section 3.4 for the initialization rule, section 3.5 for the topology
    rule). PR5-A makes them executable configuration rather than an assumption
    living in a paragraph; the values below are the ones those paragraphs state,
    not new choices. See docs/PROJECT_SEMANTIC_PR5A_DESIGN_AUDIT.md section 4.
    """

    num_classes: int
    background_id: int
    parameterization: str
    render: str
    temperature: float
    probability_epsilon: float
    optimizer_lr: float
    supervision: str
    loss: str
    lambda_final: float
    warmup_end_step: int
    ramp_end_step: int
    class_weights: Any
    focal_gamma: Optional[float]
    initialization: str            # labeled_track_frequency_log (spec section 3.4)
    smoothing_count: float         # `count + 1` (spec section 3.4; dataset semantic_smoothing_count)
    new_gaussian_logits: str       # inherit_from_parent (spec section 3.5)

    def __post_init__(self) -> None:
        if self.parameterization != "per_gaussian_logits":
            raise ConfigError(
                f"PR5-A implements only per_gaussian_logits, got {self.parameterization!r}"
            )
        if self.render != "softmax_probabilities":
            raise ConfigError(f"unknown semantic render {self.render!r}")
        if self.supervision != "labeled_train_only":
            raise ConfigError(
                f"semantic supervision must be labeled_train_only, got {self.supervision!r}; "
                "pseudo-labelling unlabeled views is forbidden in Stage 1"
            )
        if self.initialization != "labeled_track_frequency_log":
            raise ConfigError(f"unknown semantic initialization {self.initialization!r}")
        if self.new_gaussian_logits != "inherit_from_parent":
            raise ConfigError(
                f"unknown new-Gaussian logit policy {self.new_gaussian_logits!r}; the frozen "
                "densification strategy inherits a child's logits from its parent"
            )
        if self.temperature <= 0.0:
            raise ConfigError("semantic temperature must be > 0")
        if not 0.0 < self.probability_epsilon < 1.0:
            raise ConfigError("probability_epsilon must lie strictly inside (0, 1)")
        if self.warmup_end_step < 0 or self.ramp_end_step < self.warmup_end_step:
            raise ConfigError("require 0 <= warmup_end_step <= ramp_end_step")
        if self.num_classes < 2:
            raise ConfigError("num_classes must be >= 2")
        if not 0 <= self.background_id < self.num_classes:
            raise ConfigError("background_id must be a valid class id")


@dataclass
class CalibrationConfig:
    enabled_for_formal_run: bool
    lambda_candidates: list
    semantic_lr_candidates: list
    pilot_steps: int
    acceptable_means_gradient_ratio: list


@dataclass
class FixedStage1Constraints:
    shared_rgb_semantic_geometry: bool
    shared_rgb_semantic_opacity: bool
    semantic_only_gaussians: bool
    view_conditioning: bool
    semantic_densification: bool
    decoder_mlp: bool
    pseudo_labels: bool


@dataclass
class M0TrainConfig:
    run_prefix: str
    base_config: str
    model: str
    seed: int
    initialization_path: Optional[str]
    warmup_checkpoint_path: Optional[str]
    semantic: SemanticConfig
    calibration: CalibrationConfig
    fixed_stage1_constraints: FixedStage1Constraints


@dataclass
class Pr5aArmConfig:
    """One PR5-A arm: the FROZEN B_global RGB method plus the M0 semantic head.

    Deliberately shaped like `Pr4fArmConfig`. The frozen training contract is not
    restated: `base_train_config` points at the byte-identical frozen config whose
    digest is pinned, and the `sampling_bound` block is a byte-copy of the sealed
    PR4-F B_global block. The ONLY thing PR5-A adds anywhere is the `semantic`
    block, which is hashed with this file.
    """

    arm: str
    run_prefix: str
    base_train_config: str
    expected_base_train_config_sha256: str
    preregistration: str
    expected_preregistration_sha256: str
    sampling_bound: SamplingBoundConfig
    semantic: SemanticConfig

    def __post_init__(self) -> None:
        if self.sampling_bound.mode != "B_global":
            raise ConfigError(
                f"PR5-A inherits the FROZEN RGB method B_global; got sampling_bound mode "
                f"{self.sampling_bound.mode!r}. Changing it produces a different method."
            )
        if self.semantic.loss != "ce":
            raise ConfigError(
                f"PR5-A is the ordinary-CE baseline; got semantic loss {self.semantic.loss!r}. "
                "Weighted CE and focal are PR5-B and require PR5-A evidence first."
            )
        if self.semantic.class_weights is not None or self.semantic.focal_gamma is not None:
            raise ConfigError("PR5-A forbids class weights and focal gamma (ordinary CE only)")


@dataclass
class Pr5a2ArmConfig:
    """One PR5-A2 arm: the frozen B_global RGB method plus the M0 semantic head, with
    the semantic->physical gradient edge optionally cut after a declared step.

    Deliberately shaped like `Pr5aArmConfig`, and its `sampling_bound`/`semantic` blocks
    are byte-copies of PR5-A's. The ONLY scientific field PR5-A2 adds anywhere is
    `decouple_after_step`; `max_steps` is a run boundary (10,000 for the shared prefix,
    30,000 for both continuations), not a scientific parameter.

    `decouple_after_step: None` is PR5-A's behaviour exactly -- the semantic loss reaches
    the physical parameters for the whole run.
    """

    arm: str
    run_prefix: str
    base_train_config: str
    expected_base_train_config_sha256: str
    preregistration: str
    expected_preregistration_sha256: str
    decouple_after_step: Optional[int]
    max_steps: int
    sampling_bound: SamplingBoundConfig
    semantic: SemanticConfig

    def __post_init__(self) -> None:
        if self.sampling_bound.mode != "B_global":
            raise ConfigError(
                f"PR5-A2 inherits the FROZEN RGB method B_global; got sampling_bound mode "
                f"{self.sampling_bound.mode!r}. Changing it produces a different method."
            )
        if self.semantic.loss != "ce":
            raise ConfigError(
                f"PR5-A2 holds PR5-A's ordinary CE; got semantic loss {self.semantic.loss!r}. "
                "Weighted CE and focal remain unauthorized -- PR5-A's imbalance evidence is "
                "negative on T1, T2 and T3, and T3's rho is negative in sign."
            )
        if self.semantic.class_weights is not None or self.semantic.focal_gamma is not None:
            raise ConfigError("PR5-A2 forbids class weights and focal gamma (ordinary CE only)")
        if self.semantic.lambda_final != 0.1:
            raise ConfigError(
                f"PR5-A2 tests gradient ROUTING, not lambda magnitude; lambda_final must stay "
                f"0.1 on both sides of the switch, got {self.semantic.lambda_final!r}. Setting it "
                "to zero would remove the semantic gradient from geometry AND stop training the "
                "logits, confounding the causal question."
            )
        if self.decouple_after_step is not None and self.decouple_after_step != 10000:
            raise ConfigError(
                f"PR5-A2 seals switch_step=10000 prospectively; got {self.decouple_after_step!r}. "
                "The switch step is NOT swept in this work package. Testing schedule timing is a "
                "separate preregistration."
            )
        if self.max_steps not in (10000, 30000):
            raise ConfigError(
                f"PR5-A2 arms end at 10,000 (shared prefix) or 30,000 (continuations); got "
                f"{self.max_steps!r}"
            )
        if self.decouple_after_step is not None and self.max_steps == 10000:
            raise ConfigError(
                "the shared prefix must be COUPLED: it is the single common trajectory both "
                "continuations fork from, and PR5-A2 preserves PR5-A exactly up to step 10,000"
            )


@dataclass
class VariantConfig:
    name: str
    semantic_loss: str
    weighting: str
    focal_gamma: Optional[float]


@dataclass
class ClassWeightingConfig:
    frequency_source: str
    epsilon: float
    normalize_mean_to: float
    clip_min: float
    clip_max: float
    renormalize_after_clip: bool
    include_background: bool


@dataclass
class PairedComparisonConfig:
    primary_statistic: str
    required_class_statistics: list
    bootstrap_units: str
    bootstrap_samples: int
    report_all_seed_values: bool


@dataclass
class ImbalanceAblationConfig:
    name: str
    base_config: str
    split_path: str
    seeds: list
    require_shared_initialization_per_seed: bool
    require_shared_warmup_per_seed: bool
    require_identical_frame_order_per_seed: bool
    require_full_budget: bool
    variants: list
    class_weighting: ClassWeightingConfig
    paired_comparison: PairedComparisonConfig


# ---------------------------------------------------------------------------
# configs/hardware/a6000_48gb_128gb.yaml (PR3)
#
# Implementation/performance parameters only -- never scientific ones. This is
# a separate config type from RgbTrainConfig precisely so the frozen-vs-tunable
# boundary (Protocol Lock section 9) stays simple: everything in here may
# legitimately vary per machine; nothing in RgbTrainConfig may.
# ---------------------------------------------------------------------------


@dataclass
class AutotuneConfig:
    # `packed` is NOT autotuned here: spec section 8's OOM policy fixes
    # `packed=true` as a "required default", so only tile_size/channel_chunk
    # (pure CUDA-rasterizer memory-layout knobs, not mentioned as frozen
    # anywhere) are legitimate autotuning candidates.
    tile_sizes: list  # candidate gsplat `tile_size` values to probe, ascending
    channel_chunks: list  # candidate `channel_chunk` values to probe, ascending
    probe_steps: int  # training steps run at each candidate level
    max_vram_fraction: float  # stop increasing candidates once peak VRAM exceeds this fraction of device total
    safety_margin_gb: float  # headroom deliberately left below max_vram_fraction for transient allocations


@dataclass
class HostCacheConfig:
    enabled: bool
    max_cache_gb: float
    pin_memory: bool
    prefetch_workers: int


@dataclass
class HardwareMonitoringConfig:
    nvidia_smi_poll_seconds: float
    log_gpu_utilization: bool
    log_host_ram: bool
    log_dataloader_wait_time: bool


@dataclass
class HardwareConfig:
    name: str
    device: str
    expected_gpu_model: str
    expected_vram_gb: float
    expected_host_ram_gb: float
    autotune: AutotuneConfig
    host_cache: HostCacheConfig
    monitoring: HardwareMonitoringConfig


# ---------------------------------------------------------------------------
# Loader / resolver / hasher
# ---------------------------------------------------------------------------


def _coerce_value(field_type: Any, value: Any, path: str) -> Any:
    if is_dataclass(field_type):
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: expected a mapping for {field_type.__name__}")
        return _build_dataclass(field_type, value, path)
    origin = get_origin(field_type)
    if origin in (list, tuple) and isinstance(value, list):
        args = get_args(field_type)
        item_type = args[0] if args else None
        if item_type is not None and is_dataclass(item_type):
            return [_coerce_value(item_type, item, f"{path}[{i}]") for i, item in enumerate(value)]
        return value
    return value


def _build_dataclass(cls: type, data: Any, path: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping, got {type(data).__name__}")
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ConfigError(f"{path}: unknown key(s) {unknown} not defined in {cls.__name__}")
    missing = sorted(
        name
        for name, f in known.items()
        if name not in data and f.default is MISSING and f.default_factory is MISSING  # type: ignore[misc]
    )
    if missing:
        raise ConfigError(f"{path}: missing required key(s) {missing} in {cls.__name__}")
    kwargs = {}
    for name, f in known.items():
        if name not in data:
            continue
        kwargs[name] = _coerce_value(f.type, data[name], f"{path}.{name}")
    return cls(**kwargs)


def load_config(path: Path, config_type: type) -> Any:
    """Load YAML at `path` into `config_type`, rejecting unknown/missing keys."""
    path = Path(path)
    try:
        raw_text = path.read_text()
    except OSError as exc:
        raise ConfigError(f"cannot read config file {path}: {exc}") from exc
    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    return _build_dataclass(config_type, data, str(path))


def _assert_canonical(value: Any, path: str) -> None:
    if is_dataclass(value):
        for f in fields(value):
            _assert_canonical(getattr(value, f.name), f"{path}.{f.name}")
    elif isinstance(value, float) and value != value:  # NaN check without math import
        raise ConfigError(f"{path}: NaN is not a canonical config value")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _assert_canonical(item, f"{path}[{i}]")
    elif isinstance(value, dict):
        for key, val in value.items():
            _assert_canonical(val, f"{path}.{key}")


def resolve_config(config: T) -> T:
    """Deep-copy a config and assert every value is canonical (no NaN)."""
    resolved = copy.deepcopy(config)
    _assert_canonical(resolved, "root")
    return resolved


def _to_canonical(value: Any) -> Any:
    if is_dataclass(value):
        return {f.name: _to_canonical(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, (list, tuple)):
        return [_to_canonical(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_canonical(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, Path):
        return str(value)
    return value


def canonical_yaml(config: Any) -> str:
    """Deterministic YAML text: sorted keys, stable float/str representation."""
    return yaml.safe_dump(_to_canonical(config), sort_keys=True, default_flow_style=False)


def canonical_config_hash(config: Any) -> str:
    return hashlib.sha256(canonical_yaml(config).encode("utf-8")).hexdigest()


# The checkpoint `hashes` key under which each semantic arm schema's trainer records the
# canonical arm-config hash. PR5-A2's trainer writes `pr5a2_arm_config_sha256`, so a
# consumer that hardcodes PR5-A's key refuses every PR5-A2 checkpoint.
SEMANTIC_ARM_SCHEMAS = {
    "pr5a": ("Pr5aArmConfig", "pr5a_arm_config_sha256"),
    "pr5a2": ("Pr5a2ArmConfig", "pr5a2_arm_config_sha256"),
}


def load_semantic_arm_config(path: Path) -> tuple:
    """Load a PR5-A or PR5-A2 semantic arm config; return (config, checkpoint hash key).

    The schema is selected by the one field that distinguishes them: only PR5-A2 declares
    `decouple_after_step`. Both schemas reject unknown and missing keys, so a file cannot be
    read under the wrong one, and the returned key makes a PR5-A2 config checked against a
    PR5-A checkpoint (or the reverse) find no recorded hash and fail closed.
    """
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read semantic arm config {path}: {exc}") from exc
    schema = "pr5a2" if isinstance(data, dict) and "decouple_after_step" in data else "pr5a"
    class_name, hash_key = SEMANTIC_ARM_SCHEMAS[schema]
    return resolve_config(load_config(path, globals()[class_name])), hash_key


# Any field NOT listed here must come from the YAML file. Protocol Lock
# section 9: command-line overrides "cannot silently alter frozen parameters".
CLI_OVERRIDE_ALLOWLIST = frozenset({"output_root"})


def apply_cli_overrides(config: T, overrides: dict) -> T:
    unknown = sorted(set(overrides) - CLI_OVERRIDE_ALLOWLIST)
    if unknown:
        raise ConfigError(
            f"CLI override(s) {unknown} are not on the allowlist "
            f"{sorted(CLI_OVERRIDE_ALLOWLIST)}; edit the resolved YAML instead"
        )
    updated = copy.deepcopy(config)
    for key, value in overrides.items():
        setattr(updated, key, value)
    return updated
