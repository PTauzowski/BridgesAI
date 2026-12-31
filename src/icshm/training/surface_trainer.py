"""2DGS-surfel variant of the RGB training loop (geometry track for the journal paper).

See icshm.training.surface for the rendering and the losses, and `train_surface` for why
this is a copy of the frozen loop rather than an option on it.
"""

import json
from pathlib import Path
from typing import Optional

import torch

from icshm.model.gaussian_model import GaussianModel
from icshm.model.render import active_sh_degree
from icshm.training import trainer as _frozen
from icshm.training.losses import rgb_loss
from icshm.training.surface import SurfaceRegularizer
from icshm.training.trainer import (
    FrameSampler, RunStatus, TrainerError, _seed_all, _strategy_contract_snapshot, _validate_strategy_contract,
    _write_strategy_contract_event, build_means_scheduler, build_optimizers, load_checkpoint, restore_rng_state,
)


SURFACE_SIDECAR = "surface_config.json"


def build_strategy_2dgs(densification_cfg, key_for_gradient: str):
    """The frozen DefaultStrategy settings, densifying on `key_for_gradient` (gsplat's gradient_2dgs)."""
    strategy = _frozen.build_strategy(densification_cfg)
    strategy.key_for_gradient = key_for_gradient
    return strategy


def save_checkpoint(path, model, optimizers, means_scheduler, strategy_state, sampler, completed_step, hashes,
                    sampling_bound=None, surface=None):
    """The frozen checkpoint, plus `surface_config.json` next to it so renderers know the
    model is made of surfels (rasterization_2dgs). See `checkpoint_surface_config`."""
    _frozen.save_checkpoint(path, model, optimizers, means_scheduler, strategy_state, sampler, completed_step,
                            hashes, sampling_bound=sampling_bound)
    if surface is not None:
        (Path(path).parent / SURFACE_SIDECAR).write_text(json.dumps(surface.config.as_record(), indent=2) + "\n")


def checkpoint_surface_config(checkpoint_path) -> Optional[dict]:
    """The surface record of a checkpoint, or None for an ordinary 3DGS checkpoint."""
    sidecar = Path(checkpoint_path).parent / SURFACE_SIDECAR
    return json.loads(sidecar.read_text()) if sidecar.exists() else None


def train_surface(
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
    surface: SurfaceRegularizer = None,  # required: 2DGS surfels + geometry losses
) -> RunStatus:
    """`icshm.training.trainer.train` with the model rendered as 2DGS surfels and the
    surface losses added. The loop is a copy of the frozen trainer's (whose source is pinned
    by the PR4-G/PR5 contracts and so cannot take a new option); the only differences are
    marked `# surface:`. Optimizers, scheduler, densification settings, sampler, checkpoints
    and the optional sampling bound are the frozen ones.
    """
    if surface is None:
        raise TrainerError("train_surface needs a SurfaceRegularizer; use trainer.train for the 3DGS path")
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
    if cfg.densification.absgrad:  # surface: gradient_2dgs carries no absgrad
        raise TrainerError("surface mode densifies on gradient_2dgs, which has no absgrad; set absgrad: false")
    strategy = build_strategy_2dgs(cfg.densification, surface.key_for_gradient)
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
                output = surface.render(model, camera, cfg.backend, sh_degree_active, completed_step,  # surface:
                                        tile_size=tile_size)
                loss_result = rgb_loss(
                    output.rgb, sample.rgb, sample.valid,
                    l1_weight=cfg.loss.l1_weight, dssim_weight=cfg.loss.dssim_weight,
                    ssim_window=cfg.loss.ssim_window, ssim_sigma=cfg.loss.ssim_sigma,
                )
                loss = loss_result.value
                surface_term, surface_components = surface.loss(output, completed_step, valid=sample.valid)  # surface:
                if surface_term is not None:
                    loss = loss + surface_term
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
                    sampling_bound=sampling_bound, surface=surface,
                )
                return RunStatus(run_dir=run_dir, status="failed", completed_steps=completed_step - 1,
                                  last_loss=last_loss,
                                 stop_reason=f"runtime error (possible OOM) at step {completed_step}: {exc}")

            if not torch.isfinite(loss):
                save_checkpoint(
                    checkpoints_dir / "emergency_nan.pt", model, optimizers, means_scheduler,
                    strategy_state, sampler, completed_step - 1, hashes or {},
                    sampling_bound=sampling_bound, surface=surface,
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
                step_packed=surface.packed,  # surface: always unpacked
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
                output.backend_info, packed=surface.packed,  # surface:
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
                if surface_components:  # surface:
                    with open(run_dir / "surface.jsonl", "a") as surface_file:
                        surface_file.write(json.dumps(
                            {"step": completed_step, **{k: float(v) for k, v in surface_components.items()}},
                            sort_keys=True) + "\n")
                if sampling_bound is not None:
                    with open(sampling_bound_path, "a") as bound_file:
                        bound_file.write(json.dumps(
                            sampling_bound.statistics(model, completed_step), sort_keys=True) + "\n")

            if completed_step in cfg.checkpoint.steps or completed_step == total_steps:
                save_checkpoint(
                    checkpoints_dir / f"step_{completed_step}.pt", model, optimizers, means_scheduler,
                    strategy_state, sampler, completed_step, hashes or {},
                    sampling_bound=sampling_bound, surface=surface,
                )

    return RunStatus(run_dir=run_dir, status="complete", completed_steps=total_steps, last_loss=last_loss)
