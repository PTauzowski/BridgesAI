"""Deterministic frame sampling, forward/backward, optimizer/strategy call
order, checkpoint/restart -- RGB-only training loop.

Implements docs/STAGE1_IMPLEMENTATION_SPEC.md section 6.13 / section 8
PROCEDURE TRAIN for the Reference Baseline / Project RGB Baseline (M0's
semantic pass is out of scope for PR3 and added in a later PR). Every
`gsplat`-touching call goes through icshm.model.backend/render, which import
`gsplat` lazily -- this module is importable on a CPU-only machine, but
`train`/`resume` require a real CUDA `gsplat` install to actually run.
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from icshm.model.gaussian_model import GaussianModel
from icshm.model.render import active_sh_degree, render
from icshm.training.losses import rgb_loss


class TrainerError(RuntimeError):
    pass


class StrategyContractError(TrainerError):
    """The rendered Gaussian indexing layout disagrees with strategy state."""


def _shape(value):
    return list(value.shape) if isinstance(value, torch.Tensor) else None


def _strategy_contract_snapshot(
    *, completed_step: int, model: GaussianModel, params: dict, state: dict,
    info: dict, step_packed: bool, last_topology_change: Optional[dict],
) -> dict:
    """Collect facts needed to diagnose the rasterizer/strategy boundary.

    Called after backward, immediately before ``step_post_backward``. CUDA
    scalar transfers here are intentional: this is a fail-fast correctness
    boundary, not a scientific or optimization setting.
    """
    info_tensor_shapes = {
        key: list(value.shape)
        for key, value in sorted(info.items())
        if isinstance(value, torch.Tensor)
    }
    raster_packed = info.get("_icshm_rasterization_packed")
    gradient = info.get("means2d")
    gradient_shape = (
        list(gradient.grad.shape)
        if isinstance(gradient, torch.Tensor) and gradient.grad is not None else None
    )
    if step_packed:
        gs_ids = info.get("gaussian_ids")
    else:
        radii = info.get("radii")
        if isinstance(radii, torch.Tensor):
            selected = (radii > 0.0).all(dim=-1)
            gs_ids = torch.where(selected)[1]
        else:
            gs_ids = None

    if isinstance(gs_ids, torch.Tensor):
        gs_id_count = int(gs_ids.numel())
        gs_id_min = int(gs_ids.min().item()) if gs_id_count else None
        gs_id_max = int(gs_ids.max().item()) if gs_id_count else None
    else:
        gs_id_count = gs_id_min = gs_id_max = None

    grad2d = state.get("grad2d")
    grad2d_length = int(grad2d.shape[0]) if isinstance(grad2d, torch.Tensor) else None
    params_count = int(params["means"].shape[0])
    model_count = int(model.num_gaussians)
    packed_matches = raster_packed is not None and bool(raster_packed) == bool(step_packed)
    state_matches_params = (
        grad2d_length is None or grad2d_length == params_count
    )
    ids_in_bounds = (
        grad2d_length is None
        or gs_id_max is None
        or (gs_id_min >= 0 and gs_id_max < grad2d_length)
    )
    return {
        "event": "strategy_contract",
        "training_step": completed_step,
        "strategy_step_index": completed_step - 1,
        "model_gaussian_count": model_count,
        "strategy_params_gaussian_count": params_count,
        "state_grad2d_shape": _shape(grad2d),
        "info_tensor_shapes": info_tensor_shapes,
        "gs_ids": {"min": gs_id_min, "max": gs_id_max, "count": gs_id_count},
        "rasterization_packed": raster_packed,
        "step_post_backward_packed": bool(step_packed),
        "packed_matches": packed_matches,
        "ids_in_grad2d_bounds": ids_in_bounds,
        "state_matches_strategy_params": state_matches_params,
        "strategy_gradient_shape": gradient_shape,
        "last_topology_change": last_topology_change,
    }


def _write_strategy_contract_event(path: Path, event: dict) -> None:
    with open(path, "a") as file:
        file.write(json.dumps(event, sort_keys=True) + "\n")
        file.flush()


def _validate_strategy_contract(snapshot: dict) -> None:
    if not snapshot["packed_matches"]:
        raise StrategyContractError(
            "rasterization packed mode does not match step_post_backward packed mode; "
            f"see strategy_contract.jsonl at training step {snapshot['training_step']}"
        )
    if snapshot["strategy_params_gaussian_count"] != snapshot["model_gaussian_count"]:
        raise StrategyContractError(
            "strategy parameter count does not match GaussianModel count; "
            f"see strategy_contract.jsonl at training step {snapshot['training_step']}"
        )
    if not snapshot["state_matches_strategy_params"]:
        raise StrategyContractError(
            "strategy state grad2d count does not match strategy parameter count; "
            f"see strategy_contract.jsonl at training step {snapshot['training_step']}"
        )
    if not snapshot["ids_in_grad2d_bounds"]:
        raise StrategyContractError(
            "rasterizer gaussian_ids exceed strategy state grad2d; "
            f"see strategy_contract.jsonl at training step {snapshot['training_step']}"
        )


class FrameSampler:
    """Seeded uniform sampler over a frame-id pool (spec section 8: `frame_sampler
    <- seeded uniform sampler over train_labeled + train_unlabeled`). Its full
    state (RNG + shuffled order + position) is checkpointed for exact resume.
    """

    def __init__(self, frame_ids: list, seed: int):
        if not frame_ids:
            raise TrainerError("FrameSampler needs at least one frame id")
        self._frame_ids = list(frame_ids)
        self._rng = random.Random(seed)
        self._order = self._rng.sample(self._frame_ids, len(self._frame_ids))
        self._position = 0

    def next(self) -> int:
        if self._position >= len(self._order):
            self._order = self._rng.sample(self._frame_ids, len(self._frame_ids))
            self._position = 0
        frame_id = self._order[self._position]
        self._position += 1
        return frame_id

    def state_dict(self) -> dict:
        return {"rng_state": self._rng.getstate(), "order": list(self._order), "position": self._position}

    def load_state_dict(self, state: dict) -> None:
        self._rng.setstate(state["rng_state"])
        self._order = list(state["order"])
        self._position = state["position"]


def build_optimizers(model: GaussianModel, optimizer_cfg, scene_scale: float,
                     strategy_params: Optional[dict] = None) -> dict:
    """One Adam optimizer per Gaussian parameter key (spec section 8), matching
    the official example's key convention (`means, scales, quats, opacities, sh0, shN`)."""
    lr_by_key = {
        "means": optimizer_cfg.means_lr_initial * scene_scale,
        "scales": optimizer_cfg.scale_lr,
        "quats": optimizer_cfg.quaternion_lr,
        "opacities": optimizer_cfg.opacity_lr,
        "sh0": optimizer_cfg.sh_dc_lr,
        "shN": optimizer_cfg.sh_rest_lr,
    }
    optimizers = {}
    params = strategy_params if strategy_params is not None else model.parameters_for_strategy()
    for key, param in params.items():
        optimizers[key] = torch.optim.Adam([{"params": [param], "lr": lr_by_key[key], "name": key}], eps=optimizer_cfg.adam_eps)
    return optimizers


def build_means_scheduler(means_optimizer: torch.optim.Optimizer, optimizer_cfg):
    """Exponential decay of the `means` LR only, from `means_lr_initial` to
    `means_lr_final` over `means_lr_max_steps` (Protocol Lock section 9 table)."""
    gamma = (optimizer_cfg.means_lr_final / optimizer_cfg.means_lr_initial) ** (1.0 / optimizer_cfg.means_lr_max_steps)
    return torch.optim.lr_scheduler.ExponentialLR(means_optimizer, gamma=gamma)


def build_strategy(densification_cfg):
    """Lazy `gsplat` import -- see icshm.model.backend for why."""
    try:
        from gsplat.strategy import DefaultStrategy
    except ImportError as exc:
        raise TrainerError(
            "gsplat is not installed/importable (no CUDA on this machine); "
            "see docs/PR3_REFERENCE_BASELINE_REPORT.md."
        ) from exc
    return DefaultStrategy(
        prune_opa=densification_cfg.prune_opacity,
        grow_grad2d=densification_cfg.grow_grad2d,
        grow_scale3d=densification_cfg.grow_scale3d,
        grow_scale2d=densification_cfg.grow_scale2d,
        prune_scale3d=densification_cfg.prune_scale3d,
        prune_scale2d=densification_cfg.prune_scale2d,
        refine_start_iter=densification_cfg.refine_start,
        refine_stop_iter=densification_cfg.refine_stop,
        reset_every=densification_cfg.reset_every,
        refine_every=densification_cfg.refine_every,
        absgrad=densification_cfg.absgrad,
        revised_opacity=densification_cfg.revised_opacity,
    )


@dataclass
class RunStatus:
    run_dir: Path
    status: str  # "running" | "complete" | "failed" | "interrupted"
    completed_steps: int
    last_loss: Optional[float] = None
    stop_reason: Optional[str] = None


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_checkpoint(path: Path, model: GaussianModel, optimizers: dict, means_scheduler, strategy_state: dict, sampler: FrameSampler, completed_step: int, hashes: dict, sampling_bound=None) -> None:
    """Atomic (tempfile + rename) checkpoint, per every other PR1 write pattern.

    `sampling_bound` is the optional Project RGB PR4-F component. Its key is
    written ONLY when one is in use, so a baseline checkpoint's payload keys are
    exactly what they were before PR4-F existed.
    """
    payload = {
        "completed_step": completed_step,
        "model_state": model.state_dict(),
        "optimizer_states": {key: opt.state_dict() for key, opt in optimizers.items()},
        "means_scheduler_state": means_scheduler.state_dict(),
        "strategy_state": strategy_state,
        "sampler_state": sampler.state_dict(),
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        },
        "hashes": hashes,
    }
    if sampling_bound is not None:
        payload["sampling_bound_state"] = sampling_bound.state_dict()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path) -> dict:
    return torch.load(Path(path), weights_only=False)


def restore_rng_state(checkpoint: dict) -> None:
    rng = checkpoint["rng_state"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])


def train(
    cfg,  # icshm.utils.config.RgbTrainConfig (resolved)
    model: GaussianModel,
    cameras,  # dict[frame_id -> Camera], scene-normalized (world_to_camera set)
    frame_ids: list,  # train_labeled + train_unlabeled, per spec section 8
    get_frame_sample,  # callable(frame_id) -> object with .rgb [3,H,W], .valid [H,W]
    run_dir: Path,
    seed: int,
    scene_scale: float,
    max_steps: Optional[int] = None,  # override cfg.iterations for smoke tests; None = use cfg.iterations
    hashes: Optional[dict] = None,
    resume_from: Optional[Path] = None,
    on_step: Optional[callable] = None,  # optional callback(step, loss_components, model) for logging/monitoring
    tile_size: int = 16,  # PERFORMANCE-only (icshm.training.autotune); never a scientific parameter
    channel_chunk: int = 32,
    sampling_bound=None,  # optional icshm.training.sampling_bound.SamplingBound (Project RGB PR4-F)
) -> RunStatus:
    """Spec section 8 PROCEDURE TRAIN, RGB-only. Every failure mode (OOM, NaN)
    saves an emergency checkpoint before raising/returning, per spec's own
    failure-mode contract for training/trainer.py.

    `sampling_bound` is None for every run before Project RGB PR4-F and for its
    `baseline` arm, and when it is None not one statement below executes: the
    frozen reference path is untouched, not merely equivalent.
    """
    run_dir = Path(run_dir)
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.jsonl"
    strategy_contract_path = run_dir / "strategy_contract.jsonl"
    sampling_bound_path = run_dir / "sampling_bound.jsonl"

    total_steps = max_steps if max_steps is not None else cfg.iterations
    _seed_all(seed)

    checkpoint = load_checkpoint(resume_from) if resume_from is not None else None
    if checkpoint is not None:
        # A topology-changing checkpoint can have a different N than the fresh
        # initialization. Rebuild model Parameters before optimizers bind them.
        model.load_state_dict(checkpoint["model_state"])

    strategy_params = model.parameters_for_strategy()
    optimizers = build_optimizers(
        model, cfg.optimizer, scene_scale, strategy_params=strategy_params,
    )
    means_scheduler = build_means_scheduler(optimizers["means"], cfg.optimizer)
    strategy = build_strategy(cfg.densification)
    strategy.check_sanity(strategy_params, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=scene_scale)
    sampler = FrameSampler(frame_ids, seed=seed)
    start_step = 0
    last_topology_change = None
    topology_audit_pending = False

    if checkpoint is not None:
        for key, state in checkpoint["optimizer_states"].items():
            optimizers[key].load_state_dict(state)
        means_scheduler.load_state_dict(checkpoint["means_scheduler_state"])
        strategy_state = checkpoint["strategy_state"]
        sampler.load_state_dict(checkpoint["sampler_state"])
        restore_rng_state(checkpoint)
        start_step = checkpoint["completed_step"]
        if sampling_bound is not None:
            state = checkpoint.get("sampling_bound_state")
            if state is None:
                raise TrainerError(
                    "resuming a sampling-bound run from a checkpoint that carries no "
                    "sampling_bound_state; the frozen m0/lambda_B would be silently re-fitted"
                )
            sampling_bound.load_state_dict(state, device=model.means.device)

    last_loss = None
    with open(log_path, "a") as log_file:
        for completed_step in range(start_step + 1, total_steps + 1):
            step_index = completed_step - 1
            frame_id = sampler.next()
            sample = get_frame_sample(frame_id)
            camera = cameras[frame_id]

            sh_degree_active = active_sh_degree(step_index, cfg.backend.sh_degree_max, cfg.backend.sh_degree_interval)
            try:
                output = render(model, camera, cfg.backend, sh_degree_active=sh_degree_active, tile_size=tile_size, channel_chunk=channel_chunk)
                loss_result = rgb_loss(
                    output.rgb, sample.rgb, sample.valid,
                    l1_weight=cfg.loss.l1_weight, dssim_weight=cfg.loss.dssim_weight,
                    ssim_window=cfg.loss.ssim_window, ssim_sigma=cfg.loss.ssim_sigma,
                )
                loss = loss_result.value
                if sampling_bound is not None:
                    # The RGB objective the activation-ratio rule references is the
                    # RGB loss ALONE, read only up to the activation step, so the
                    # coefficient can never be scaled against a loss the bound itself
                    # already inflated.
                    if completed_step <= sampling_bound.config.activation_step:
                        sampling_bound.observe_rgb_loss(float(loss_result.value.detach()))
                    if completed_step >= sampling_bound.config.activation_step:
                        sampling_bound.maybe_refresh(model, completed_step)
                        if sampling_bound.lambda_b is None:
                            frozen = sampling_bound.freeze_scientific_parameters(model, completed_step)
                            log_file.write(json.dumps(
                                {"step": completed_step, "event": "sampling_bound_frozen", **frozen},
                                sort_keys=True) + "\n")
                            log_file.flush()
                        penalty = sampling_bound.penalty(model, completed_step)
                        if penalty is not None:
                            loss = loss + penalty
            except RuntimeError as exc:
                # Covers CUDA OOM (torch.cuda.OutOfMemoryError subclasses RuntimeError)
                # and BackendError (also a RuntimeError) -- spec section 6.13 failure
                # mode: "OOM (save emergency checkpoint and report)".
                save_checkpoint(
                    checkpoints_dir / "emergency_oom.pt", model, optimizers, means_scheduler,
                    strategy_state, sampler, completed_step - 1, hashes or {},
                    sampling_bound=sampling_bound,
                )
                return RunStatus(run_dir=run_dir, status="failed", completed_steps=completed_step - 1,
                                  last_loss=last_loss, stop_reason=f"runtime error (possible OOM) at step {completed_step}: {exc}")

            if not torch.isfinite(loss):
                save_checkpoint(
                    checkpoints_dir / "emergency_nan.pt", model, optimizers, means_scheduler,
                    strategy_state, sampler, completed_step - 1, hashes or {},
                    sampling_bound=sampling_bound,
                )
                return RunStatus(run_dir=run_dir, status="failed", completed_steps=completed_step - 1,
                                  last_loss=last_loss, stop_reason=f"non-finite loss at step {completed_step}")

            strategy.step_pre_backward(strategy_params, optimizers, strategy_state, step_index, output.backend_info)
            for opt in optimizers.values():
                opt.zero_grad(set_to_none=True)
            loss.backward()
            for opt in optimizers.values():
                opt.step()
            means_scheduler.step()
            post_params = strategy_params
            snapshot = _strategy_contract_snapshot(
                completed_step=completed_step, model=model, params=post_params,
                state=strategy_state, info=output.backend_info,
                step_packed=cfg.backend.packed,
                last_topology_change=last_topology_change,
            )
            contract_failed = (
                not snapshot["packed_matches"] or not snapshot["ids_in_grad2d_bounds"]
                or not snapshot["state_matches_strategy_params"]
            )
            if topology_audit_pending or contract_failed:
                _write_strategy_contract_event(strategy_contract_path, snapshot)
            topology_audit_pending = False
            _validate_strategy_contract(snapshot)

            means_before = post_params["means"]
            count_before = int(means_before.shape[0])
            strategy.step_post_backward(
                post_params, optimizers, strategy_state, step_index,
                output.backend_info, packed=cfg.backend.packed,
            )
            means_after = post_params["means"]
            if means_after is not means_before:
                last_topology_change = {
                    "training_step": completed_step,
                    "strategy_step_index": step_index,
                    "gaussian_count_before": count_before,
                    "gaussian_count_after": int(means_after.shape[0]),
                }
                topology_audit_pending = True
                _write_strategy_contract_event(
                    strategy_contract_path,
                    {"event": "topology_change", **last_topology_change},
                )

            model.adopt_strategy_parameters(strategy_params)

            last_loss = loss.item()
            if on_step is not None:
                on_step(completed_step, loss_result.components, model)
            if completed_step % cfg.monitoring.scalar_every == 0:
                log_file.write(json.dumps({
                    "step": completed_step, "loss": last_loss, "num_gaussians": model.num_gaussians,
                    "means_lr": means_scheduler.get_last_lr()[0],
                }) + "\n")
                log_file.flush()
                if sampling_bound is not None:
                    with open(sampling_bound_path, "a") as bound_file:
                        bound_file.write(json.dumps(
                            sampling_bound.statistics(model, completed_step), sort_keys=True) + "\n")

            if completed_step in cfg.checkpoint.steps or completed_step == total_steps:
                save_checkpoint(
                    checkpoints_dir / f"step_{completed_step}.pt", model, optimizers, means_scheduler,
                    strategy_state, sampler, completed_step, hashes or {},
                    sampling_bound=sampling_bound,
                )

    return RunStatus(run_dir=run_dir, status="complete", completed_steps=total_steps, last_loss=last_loss)


def resume(
    checkpoint_path: Path, cfg, model: GaussianModel, cameras, frame_ids: list, get_frame_sample,
    run_dir: Path, seed: int, scene_scale: float, max_steps: Optional[int] = None,
    hashes: Optional[dict] = None, on_step: Optional[callable] = None,
    tile_size: int = 16, channel_chunk: int = 32, sampling_bound=None,
) -> RunStatus:
    return train(
        cfg, model, cameras, frame_ids, get_frame_sample, run_dir, seed, scene_scale,
        max_steps=max_steps, hashes=hashes, resume_from=checkpoint_path, on_step=on_step,
        tile_size=tile_size, channel_chunk=channel_chunk, sampling_bound=sampling_bound,
    )
