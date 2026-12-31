"""M0 training loop: the frozen B_global RGB step plus one semantic term.

Implements docs/STAGE1_IMPLEMENTATION_SPEC.md section 8 PROCEDURE TRAIN for the
M0 branch, on top of the FROZEN RGB method (docs/PROJECT_RGB_FROZEN_METHOD.md).

WHY THIS IS A SEPARATE MODULE AND NOT AN ARGUMENT TO `trainer.train`
`src/icshm/training/trainer.py` carries digest
`6e41db89987f2ebe904f7fa20f6ca9de28246df23234aa31e2b86a1d2df67657`, pinned by
BOTH production runners and recorded inside every sealed PR4-F/PR4-G run as the
evidence of which code trained the frozen method. Editing it -- even inertly --
would invalidate that digest and stop the frozen runners. So the frozen loop is
imported, not modified: `FrameSampler`, `build_optimizers`, `build_means_scheduler`,
`build_strategy`, the strategy-contract snapshot/validator and `load_checkpoint`
below are THE SAME OBJECTS the frozen trainer uses, not copies.
`tests/test_project_semantic_pr5a_contract.py` asserts that identity.

What is genuinely new here is only the loop body, and within it only three
things: the semantic forward pass, the `lambda_sem(step) * L_sem` term, and the
seventh entry in the parameter dict handed to gsplat's strategy.

THREE PROPERTIES THAT MAKE THE PAIRING WITH THE SEALED B_global RUN VALID

1. Densification never sees a semantic gradient. The two rasterizations produce
   two distinct `means2d` tensors; the strategy is handed the RGB pass's `info`
   only, so `grad2d` accumulates the RGB gradient alone. That is the frozen
   `gradient_source: rgb_pass`, preserved structurally rather than by promise --
   semantics CANNOT trigger a topology change in PR5-A.
2. No extra randomness is consumed. gsplat's `split()` draws its perturbation
   once, outside the per-parameter closure; `duplicate`/`remove` draw none;
   `reset_opa` addresses `names=["opacities"]`. The semantic initialization is
   deterministic. So the frame order, the split perturbations and the frozen
   initialization are the ones the paired control saw.
3. Before `warmup_end_step`, `lambda_sem` is 0 and the semantic pass is SKIPPED
   ENTIRELY -- not multiplied by zero. Over steps 1..1000 the executed
   arithmetic is exactly the frozen B_global step.

Not bit-reproducible: gsplat's backward accumulates with atomics. The claim is
paired execution semantics, never byte-identical replay.

PR5-A2 ADDITION -- `decouple_after_step` and `routing_probe_steps`, both inert by
default. With `decouple_after_step=None` this loop executes PR5-A exactly. With an
integer S, the semantic loss stops reaching the physical parameters for every optimizer
update after S, while `lambda_sem` stays 0.1 and the semantic logits keep training --
the causal test of PR5-A's RGB_SEMANTIC_CONFLICT. Property 1 above is UNAFFECTED and
becomes doubly true after the switch: the strategy still sees only the RGB pass's info.
Property 2 is unaffected: detaching consumes no randomness. Property 3 is unaffected.
The switch predicate lives in `icshm.training.semantic_routing.should_decouple` and the
detach itself in `icshm.model.semantic_render.physical_inputs`, so neither is buried in
this loop body.
"""

import json
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from icshm.model.gaussian_model import GaussianModel
from icshm.model.render import active_sh_degree, render
from icshm.model.semantic_render import SEMANTIC_PARAM_KEY, rasterize_semantic
from icshm.training.losses import rgb_loss, semantic_loss
from icshm.training.semantic_routing import probe_gradient_routing, should_decouple
from icshm.training.semantic import (
    SemanticField,
    SemanticSupervisionGate,
    assert_population_aligned,
    build_semantic_optimizer,
    lambda_sem,
    semantic_gradient_ratio,
)

# Imported, never re-implemented: these are the frozen trainer's own objects.
from icshm.training.trainer import (  # noqa: F401
    FrameSampler,
    RunStatus,
    StrategyContractError,
    TrainerError,
    _strategy_contract_snapshot,
    _validate_strategy_contract,
    _write_strategy_contract_event,
    build_means_scheduler,
    build_optimizers,
    build_strategy,
    load_checkpoint,
    restore_rng_state,
    _seed_all,
)


def save_semantic_checkpoint(
    path: Path,
    model: GaussianModel,
    field: SemanticField,
    optimizers: dict,
    semantic_optimizer: torch.optim.Optimizer,
    means_scheduler,
    strategy_state: dict,
    sampler: FrameSampler,
    completed_step: int,
    hashes: dict,
    sampling_bound=None,
) -> None:
    """Atomic checkpoint whose `model_state` is EXACTLY the frozen six RGB keys.

    The semantic parameter is a sibling key, not a seventh entry of `model_state`.
    That is what lets the FROZEN evaluator (`scripts/evaluate_reference_baseline.py`,
    digest `30ca17a5...`) read an M0 checkpoint UNCHANGED and produce RGB numbers
    directly comparable with the sealed B_global arm -- the RGB comparison is made
    by the same bytes that made the control's, not by a re-implementation.
    """
    payload = {
        "completed_step": completed_step,
        "model_state": model.state_dict(),
        "semantic_state": field.state_dict(),
        "optimizer_states": {key: opt.state_dict() for key, opt in optimizers.items()},
        "semantic_optimizer_state": semantic_optimizer.state_dict(),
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


def train_m0(
    cfg,  # icshm.utils.config.RgbTrainConfig -- the FROZEN config, unmodified
    semantic_cfg,  # icshm.utils.config.SemanticConfig
    model: GaussianModel,
    field: SemanticField,
    cameras,
    frame_ids: list,
    get_frame_sample,  # callable(frame_id) -> sample with .rgb [3,H,W], .semantic [H,W]|None, .valid [H,W]
    supervision_gate: SemanticSupervisionGate,
    run_dir: Path,
    seed: int,
    scene_scale: float,
    max_steps: Optional[int] = None,
    hashes: Optional[dict] = None,
    resume_from: Optional[Path] = None,
    on_step: Optional[callable] = None,
    tile_size: int = 16,
    channel_chunk: int = 32,
    sampling_bound=None,
    measure_gradient_ratio: bool = False,  # CALIBRATION PILOT ONLY; costs one extra semantic backward
    # --- PR5-A2 -----------------------------------------------------------------
    # `None` is PR5-A: the semantic loss reaches the physical parameters for all 30,000
    # steps. An integer S cuts that edge for every optimizer update AFTER S, leaving
    # lambda_sem at 0.1 and the semantic logits trainable throughout. See
    # icshm.training.semantic_routing and docs/PROJECT_SEMANTIC_PR5A2_PREREGISTRATION.md.
    decouple_after_step: Optional[int] = None,
    routing_probe_steps=(),  # sparse steps at which to PROVE the routing; costs extra backwards
) -> RunStatus:
    """Spec section 8 PROCEDURE TRAIN, M0 branch, over the frozen B_global RGB method."""
    run_dir = Path(run_dir)
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.jsonl"
    strategy_contract_path = run_dir / "strategy_contract.jsonl"
    sampling_bound_path = run_dir / "sampling_bound.jsonl"
    semantic_path = run_dir / "semantic.jsonl"
    routing_path = run_dir / "routing.jsonl"  # PR5-A2 gradient-routing evidence
    routing_probe_steps = frozenset(int(step) for step in routing_probe_steps)

    total_steps = max_steps if max_steps is not None else cfg.iterations
    _seed_all(seed)

    checkpoint = load_checkpoint(resume_from) if resume_from is not None else None
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state"])
        if "semantic_state" not in checkpoint:
            raise TrainerError(
                "resuming an M0 run from a checkpoint that carries no semantic_state; "
                "the semantic logits would be silently re-initialized"
            )
        field.load_state_dict(checkpoint["semantic_state"])
    assert_population_aligned(model, field, "after checkpoint restore" if checkpoint else "at initialization")

    physical_params = model.parameters_for_strategy()
    optimizers = build_optimizers(model, cfg.optimizer, scene_scale, strategy_params=physical_params)
    semantic_optimizer = build_semantic_optimizer(
        field, lr=semantic_cfg.optimizer_lr, adam_eps=cfg.optimizer.adam_eps
    )
    # ONE dict for gsplat: it applies duplicate/split/prune to every key it holds.
    strategy_params = dict(physical_params)
    strategy_params[SEMANTIC_PARAM_KEY] = field.logits
    all_optimizers = dict(optimizers)
    all_optimizers[SEMANTIC_PARAM_KEY] = semantic_optimizer

    means_scheduler = build_means_scheduler(optimizers["means"], cfg.optimizer)
    strategy = build_strategy(cfg.densification)
    strategy.check_sanity(strategy_params, all_optimizers)
    strategy_state = strategy.initialize_state(scene_scale=scene_scale)
    sampler = FrameSampler(frame_ids, seed=seed)
    start_step = 0
    last_topology_change = None
    topology_audit_pending = False

    if checkpoint is not None:
        for key, state in checkpoint["optimizer_states"].items():
            optimizers[key].load_state_dict(state)
        semantic_optimizer.load_state_dict(checkpoint["semantic_optimizer_state"])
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
    with open(log_path, "a") as log_file, open(semantic_path, "a") as semantic_file:
        for completed_step in range(start_step + 1, total_steps + 1):
            step_index = completed_step - 1
            frame_id = sampler.next()
            sample = get_frame_sample(frame_id)
            camera = cameras[frame_id]

            weight = lambda_sem(
                completed_step, semantic_cfg.warmup_end_step,
                semantic_cfg.ramp_end_step, semantic_cfg.lambda_final,
            )
            supervised = supervision_gate.is_supervised(frame_id)
            # PR5-A2's single declared factor. False for every step when
            # `decouple_after_step is None`, which is PR5-A unchanged.
            decoupled = should_decouple(completed_step, decouple_after_step)
            # Spec section 8: `IF model is M0 AND sample is labeled AND completed_step > 1000`.
            # `weight > 0` IS that step condition; when it does not hold the semantic
            # pass is skipped entirely, so the executed arithmetic is the frozen one.
            use_semantic = supervised and weight > 0.0
            if use_semantic and sample.semantic is None:
                raise TrainerError(
                    f"frame {frame_id} is a labeled training frame but carries no semantic target"
                )

            sh_degree_active = active_sh_degree(step_index, cfg.backend.sh_degree_max, cfg.backend.sh_degree_interval)
            semantic_value = None
            gradient_ratio = None
            try:
                output = render(model, camera, cfg.backend, sh_degree_active=sh_degree_active,
                                tile_size=tile_size, channel_chunk=channel_chunk)
                loss_result = rgb_loss(
                    output.rgb, sample.rgb, sample.valid,
                    l1_weight=cfg.loss.l1_weight, dssim_weight=cfg.loss.dssim_weight,
                    ssim_window=cfg.loss.ssim_window, ssim_sigma=cfg.loss.ssim_sigma,
                )
                loss = loss_result.value
                if sampling_bound is not None:
                    # Byte-for-byte the frozen B_global block: the RGB objective the
                    # activation-ratio rule references is the RGB loss ALONE, read only
                    # up to the activation step. The semantic term is NOT observed here,
                    # so lambda_B is derived from exactly the quantity the sealed run used.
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

                # PR5-A2: everything above this line is the physical objective, and it
                # is what updates means/quats/scales/opacities in BOTH arms. Captured
                # before the semantic term is added so the routing probe can attribute
                # gradients to the two objectives separately.
                physical_objective = loss

                semantic_term = None
                if use_semantic:
                    semantic_pass = rasterize_semantic(
                        model, field.logits, camera, cfg.backend,
                        temperature=semantic_cfg.temperature,
                        probability_epsilon=semantic_cfg.probability_epsilon,
                        background_id=semantic_cfg.background_id,
                        tile_size=tile_size, channel_chunk=channel_chunk,
                        detach_physical=decoupled,
                    )
                    log_probabilities = torch.log(semantic_pass.probabilities)
                    semantic_result = semantic_loss(
                        log_probabilities, sample.semantic, sample.valid, mode=semantic_cfg.loss,
                    )
                    semantic_term = semantic_result.value
                    semantic_value = float(semantic_term.detach())
                    loss = loss + weight * semantic_term
            except RuntimeError as exc:
                save_semantic_checkpoint(
                    checkpoints_dir / "emergency_oom.pt", model, field, optimizers, semantic_optimizer,
                    means_scheduler, strategy_state, sampler, completed_step - 1, hashes or {},
                    sampling_bound=sampling_bound,
                )
                return RunStatus(run_dir=run_dir, status="failed", completed_steps=completed_step - 1,
                                 last_loss=last_loss,
                                 stop_reason=f"runtime error (possible OOM) at step {completed_step}: {exc}")

            if not torch.isfinite(loss) or (semantic_value is not None and semantic_value != semantic_value):
                save_semantic_checkpoint(
                    checkpoints_dir / "emergency_nan.pt", model, field, optimizers, semantic_optimizer,
                    means_scheduler, strategy_state, sampler, completed_step - 1, hashes or {},
                    sampling_bound=sampling_bound,
                )
                return RunStatus(run_dir=run_dir, status="failed", completed_steps=completed_step - 1,
                                 last_loss=last_loss,
                                 stop_reason=f"non-finite loss at step {completed_step}")

            # ONLY the RGB pass's info reaches the strategy: `grad2d` therefore
            # accumulates the RGB gradient alone, exactly as the frozen contract
            # requires, and the semantic pass cannot trigger a topology change.
            strategy.step_pre_backward(strategy_params, all_optimizers, strategy_state, step_index, output.backend_info)

            # PR5-A2 ROUTING PROOF. Before the main backward, so `.grad` stays clean;
            # `torch.autograd.grad` does not populate it. Raises RoutingError -- aborting
            # the run -- if the measured routing contradicts the arm's declaration, so a
            # mis-wired arm can never reach evaluation.
            if completed_step in routing_probe_steps:
                routing_report = probe_gradient_routing(
                    physical_term=physical_objective,
                    semantic_term=semantic_term,
                    weight=weight,
                    model=model,
                    semantic_logits=field.logits,
                    expect_decoupled=decoupled,
                )
                with open(routing_path, "a") as routing_file:
                    routing_file.write(json.dumps({
                        "step": completed_step,
                        "decouple_after_step": decouple_after_step,
                        "decoupled": decoupled,
                        "supervised": supervised,
                        "frame_id": frame_id,
                        "num_gaussians": model.num_gaussians,
                        "rgb_loss": float(loss_result.value.detach()),
                        "semantic_loss": semantic_value,
                        "opacity_mean": float(model.activated_opacities().detach().mean()),
                        "scale_mean": float(model.activated_scales().detach().mean()),
                        **routing_report,
                    }, sort_keys=True) + "\n")

            semantic_means_grad = None
            if measure_gradient_ratio and semantic_term is not None:
                # PILOT ONLY. One extra backward through the SEMANTIC graph, taken
                # before the main one so `model.means.grad` is still clean.
                semantic_means_grad = torch.autograd.grad(
                    weight * semantic_term, model.means, retain_graph=True, allow_unused=True,
                )[0]

            for opt in all_optimizers.values():
                opt.zero_grad(set_to_none=True)
            loss.backward()
            if semantic_means_grad is not None and model.means.grad is not None:  # noqa: SIM102
                gradient_ratio = semantic_gradient_ratio(
                    model.means.grad - semantic_means_grad, model.means.grad,
                )
            for opt in all_optimizers.values():
                opt.step()
            means_scheduler.step()

            snapshot = _strategy_contract_snapshot(
                completed_step=completed_step, model=model, params=strategy_params,
                state=strategy_state, info=output.backend_info,
                step_packed=cfg.backend.packed, last_topology_change=last_topology_change,
            )
            contract_failed = (
                not snapshot["packed_matches"] or not snapshot["ids_in_grad2d_bounds"]
                or not snapshot["state_matches_strategy_params"]
            )
            if topology_audit_pending or contract_failed:
                _write_strategy_contract_event(strategy_contract_path, snapshot)
            topology_audit_pending = False
            _validate_strategy_contract(snapshot)

            means_before = strategy_params["means"]
            count_before = int(means_before.shape[0])
            semantic_before = int(strategy_params[SEMANTIC_PARAM_KEY].shape[0])
            strategy.step_post_backward(
                strategy_params, all_optimizers, strategy_state, step_index,
                output.backend_info, packed=cfg.backend.packed,
            )
            means_after = strategy_params["means"]
            if means_after is not means_before:
                last_topology_change = {
                    "training_step": completed_step,
                    "strategy_step_index": step_index,
                    "gaussian_count_before": count_before,
                    "gaussian_count_after": int(means_after.shape[0]),
                    "semantic_count_before": semantic_before,
                    "semantic_count_after": int(strategy_params[SEMANTIC_PARAM_KEY].shape[0]),
                }
                topology_audit_pending = True
                _write_strategy_contract_event(
                    strategy_contract_path, {"event": "topology_change", **last_topology_change},
                )

            model.adopt_strategy_parameters(
                {key: value for key, value in strategy_params.items() if key != SEMANTIC_PARAM_KEY}
            )
            field.adopt_strategy_parameter(strategy_params[SEMANTIC_PARAM_KEY])
            # THE INVARIANT, checked every step, not only on topology changes.
            assert_population_aligned(model, field, f"after step_post_backward at step {completed_step}")

            last_loss = loss.item()
            if on_step is not None:
                on_step(completed_step, loss_result.components, model)
            if completed_step % cfg.monitoring.scalar_every == 0:
                log_file.write(json.dumps({
                    "step": completed_step, "loss": last_loss, "num_gaussians": model.num_gaussians,
                    "means_lr": means_scheduler.get_last_lr()[0],
                }) + "\n")
                log_file.flush()
                semantic_file.write(json.dumps({
                    "step": completed_step, "lambda_sem": weight,
                    "semantic_loss": semantic_value, "supervised": supervised,
                    "semantic_to_physical_decoupled": decoupled,
                    "num_semantic_logits": field.num_gaussians,
                    "num_gaussians": model.num_gaussians,
                    "semantic_logits_finite": bool(torch.isfinite(field.logits).all()),
                    "means_gradient_ratio": gradient_ratio,
                }, sort_keys=True) + "\n")
                semantic_file.flush()
                if sampling_bound is not None:
                    with open(sampling_bound_path, "a") as bound_file:
                        bound_file.write(json.dumps(
                            sampling_bound.statistics(model, completed_step), sort_keys=True) + "\n")
            elif measure_gradient_ratio and gradient_ratio is not None:
                # The pilot needs EVERY supervised step's ratio, not a 100-step subsample.
                semantic_file.write(json.dumps({
                    "step": completed_step, "lambda_sem": weight, "semantic_loss": semantic_value,
                    "supervised": supervised, "means_gradient_ratio": gradient_ratio,
                }, sort_keys=True) + "\n")

            if completed_step in cfg.checkpoint.steps or completed_step == total_steps:
                save_semantic_checkpoint(
                    checkpoints_dir / f"step_{completed_step}.pt", model, field, optimizers,
                    semantic_optimizer, means_scheduler, strategy_state, sampler, completed_step,
                    hashes or {}, sampling_bound=sampling_bound,
                )

    return RunStatus(run_dir=run_dir, status="complete", completed_steps=total_steps, last_loss=last_loss)
