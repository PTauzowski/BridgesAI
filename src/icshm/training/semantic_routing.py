"""PR5-A2: late semantic-to-physical gradient decoupling, and the probe that proves it.

PR5-A measured that letting the semantic CE reach the shared physical Gaussian
parameters costs the frozen B_global RGB method 1.470 dB (extrapolation) and 1.724 dB
(interpolation) of pooled PSNR, and re-opens both frozen tail floors
(docs/PROJECT_SEMANTIC_PR5A_RESULTS.md section 5). It also measured that `L_sem` is
flat after roughly step 10,000 while that coupling runs for another 20,000 steps
(section 8). PR5-A2 tests exactly one hypothesis: that the late coupling is the cause.

WHAT THIS MODULE IS, AND IS NOT. It holds the switch predicate, the physical parameter
set, and the diagnostic that proves the routing actually changed. It holds no loss, no
schedule and no threshold: `lambda_sem` stays 0.1 throughout in both arms, and the
semantic objective stays alive on both sides of the switch. Setting `lambda_sem` to
zero would remove the semantic gradient from geometry AND stop training the logits,
confounding the causal question -- which is why PR5-A2 does not do it, and why lambda
scheduling remains a separate future hypothesis.

WHY DETACH RATHER THAN POST-HOC GRADIENT ZEROING. The intervention lives in
`icshm.model.semantic_render.physical_inputs`, which hands the rasterizer detached
tensors after the switch. The semantic backward graph then has no edge to a physical
parameter, so the invariant does not depend on a cleanup step running afterwards, and
`torch.autograd.grad(..., allow_unused=True)` reports `None` -- autograd itself
testifying that no path exists. That is what `probe_gradient_routing` records.
"""

from typing import Optional

import torch

# The physical Gaussian parameters, by their GaussianModel attribute names. This is the
# complete set the semantic rasterization can reach: `rasterize_semantic` passes
# `sh_degree=None` with `colors=probabilities`, so `sh_dc`/`sh_rest` are not inputs to
# the semantic pass at all. `activated_scales()`/`activated_opacities()` are exp/sigmoid
# of `log_scales`/`opacity_logits`, so these raw parameters are the reachable endpoints.
PHYSICAL_PARAM_NAMES = ("means", "quats", "log_scales", "opacity_logits")

# Present in the model but provably unreachable from the semantic loss in BOTH arms.
# Probed anyway, so the claim is measured rather than asserted.
SEMANTICALLY_UNREACHABLE_PARAM_NAMES = ("sh_dc", "sh_rest")


# How far a probe step may be advanced to find a step that actually carries a semantic
# term. The training pool is 228 labeled / 100 unlabeled frames, so a run of 8 with no
# labeled draw has probability (100/328)**8 < 1e-4 -- and for the sealed seed the outcome
# is not left to probability at all: it is computed and asserted (see
# tests/test_project_semantic_pr5a2_probe_placement.py).
DEFAULT_PROBE_MAX_ADVANCE = 8


class RoutingError(RuntimeError):
    """The declared gradient routing does not match what autograd actually reports."""


def should_decouple(completed_step: int, decouple_after_step: Optional[int]) -> bool:
    """Is the semantic->physical edge cut on the update numbered `completed_step`?

    `None` means never -- PR5-A's own behaviour, unchanged.

    THE BOUNDARY, stated once and tested directly: the loop body for `completed_step`
    performs optimizer update number `completed_step`. PR5-A2 declares that completed
    step 10,000 is still COUPLED and update 10,001 is the first DECOUPLED one, so the
    predicate is strictly greater-than. Off-by-one here would silently move the
    intervention by one step in a 30,000-step run, which no metric would reveal.
    """
    if decouple_after_step is None:
        return False
    if decouple_after_step < 0:
        raise ValueError(f"decouple_after_step must be >= 0, got {decouple_after_step}")
    return completed_step > decouple_after_step


def physical_parameters(model) -> dict:
    """The reachable physical parameters, by name, as the live `torch.nn.Parameter`s."""
    return {name: getattr(model, name) for name in PHYSICAL_PARAM_NAMES}


def _norm(tensor: Optional[torch.Tensor]) -> Optional[float]:
    if tensor is None:
        return None
    return float(tensor.detach().float().norm())


def probe_gradient_routing(
    physical_term: torch.Tensor,
    semantic_term: Optional[torch.Tensor],
    weight: float,
    model,
    semantic_logits: torch.Tensor,
    expect_decoupled: bool,
) -> dict:
    """Measure, without disturbing the main backward, where each loss's gradient goes.

    `physical_term` is the RGB objective plus the B_global penalty; `semantic_term` is
    the unweighted CE (this function applies `weight` itself).

    Uses `torch.autograd.grad(..., retain_graph=True)`, which does NOT populate `.grad`,
    so this is safe to call before `loss.backward()` -- the same discipline PR5-A's
    calibration pilot used. Costs extra backward passes, so it runs only at the sparse
    probe steps the preregistration names, never every step.

    Returns per-parameter gradient norms for the RGB term and the weighted semantic
    term, plus the semantic-logit norm. Raises `RoutingError` if the measurement
    contradicts `expect_decoupled`, so a routing regression aborts the run rather than
    producing a plausible-looking arm that silently trained the wrong objective.
    """
    physical = physical_parameters(model)
    names = list(physical)
    tensors = [physical[name] for name in names]

    # `physical_term` is L_rgb + L_B_global -- the objective that legitimately updates
    # the physical parameters in BOTH arms, and must keep doing so after the switch.
    physical_grads = torch.autograd.grad(
        physical_term, tensors, retain_graph=True, allow_unused=True,
    )
    report = {
        "physical_objective_grad_norm": {
            name: _norm(grad) for name, grad in zip(names, physical_grads)
        },
        "semantic_grad_norm": {name: None for name in names},
        "semantic_grad_is_none": {name: True for name in names},
        "semantic_logit_grad_norm": None,
        "expect_decoupled": bool(expect_decoupled),
        "semantic_term_present": semantic_term is not None,
        "lambda_sem": weight,
    }

    if semantic_term is None:
        # Unsupervised frame or lambda_sem == 0: nothing to route. Not evidence either way.
        report["routing_verdict"] = "no_semantic_term_this_step"
        return report

    scaled = weight * semantic_term
    semantic_grads = torch.autograd.grad(
        scaled, tensors, retain_graph=True, allow_unused=True,
    )
    report["semantic_grad_norm"] = {name: _norm(g) for name, g in zip(names, semantic_grads)}
    report["semantic_grad_is_none"] = {name: g is None for name, g in zip(names, semantic_grads)}

    logit_grad = torch.autograd.grad(
        scaled, semantic_logits, retain_graph=True, allow_unused=True,
    )[0]
    report["semantic_logit_grad_norm"] = _norm(logit_grad)

    reached = [name for name, grad in zip(names, semantic_grads)
               if grad is not None and float(grad.detach().float().abs().max()) > 0.0]
    report["physical_params_reached_by_semantic_loss"] = reached

    if expect_decoupled and reached:
        raise RoutingError(
            f"LATE DECOUPLING VIOLATED: the semantic loss still reaches {reached} after the "
            "switch. The arm is scientifically void -- do not evaluate it. Check "
            "semantic_render.physical_inputs(detach=...) and the switch predicate."
        )
    if not expect_decoupled and not reached:
        raise RoutingError(
            "COUPLED ARM IS NOT COUPLED: the semantic loss reaches no physical parameter "
            "before the switch, so the arm does not reproduce PR5-A. Expected nonzero "
            f"gradient on some of {names}."
        )
    if logit_grad is None:
        raise RoutingError(
            "the semantic loss does not reach the semantic logits; decoupling must cut the "
            "semantic->PHYSICAL edge only, leaving semantic learning alive"
        )

    report["routing_verdict"] = "decoupled" if expect_decoupled else "coupled"
    return report


def resolve_probe_steps(requested, frame_at_step, is_supervised, first_step, last_step,
                        lambda_positive_after, max_advance=DEFAULT_PROBE_MAX_ADVANCE) -> dict:
    """Turn requested probe steps into steps that will ACTUALLY carry a semantic term.

    WHY THIS EXISTS, and it is not a nicety. PR5-A2 production run 20260910T085457Z
    aborted at the probe with "the probe recorded no supervised pre-switch step": the two
    requested steps were `{switch, switch+1}`, and the earlier one happened to draw an
    UNLABELED frame, so no semantic term existed at it and the routing evidence was empty.
    A diagnostic whose measurement can silently be undefined is not a diagnostic.

    The fix is deterministic rather than probabilistic. `FrameSampler` is seeded and its
    order is fully determined by the seed (or, for a continuation, by the restored sampler
    state), so the frame drawn at every future step is KNOWN before training starts. Each
    requested step is advanced to the first step at or after it that draws a labeled frame
    AND lies inside this run's executed range AND is past the lambda_sem warm-up. A step
    that cannot be satisfied within `max_advance` is dropped and reported, never silently
    kept.

    Selecting probe steps by whether the semantic term EXISTS is not selection on an
    outcome: an unlabeled step carries no semantic gradient and therefore no routing
    information at all. The quantity being measured -- where the gradient goes -- is not
    what the choice depends on.

    Returns the resolved steps plus a full record of what moved, for provenance.
    """
    resolved, record = [], []
    for step in sorted({int(value) for value in requested}):
        landed = None
        for candidate in range(step, step + max_advance + 1):
            if candidate < first_step or candidate > last_step:
                continue
            if candidate <= lambda_positive_after:
                continue
            if is_supervised(frame_at_step(candidate)):
                landed = candidate
                break
        entry = {"requested": step, "resolved": landed}
        if landed is None:
            entry["dropped_because"] = (
                "no step in [%d, %d] is inside this run's executed range (%d..%d), past the "
                "lambda_sem warm-up (%d) and labeled"
                % (step, step + max_advance, first_step, last_step, lambda_positive_after)
            )
        elif landed != step:
            entry["advanced_by"] = landed - step
        record.append(entry)
        if landed is not None:
            resolved.append(landed)
    return {"resolved_steps": sorted(set(resolved)), "resolution": record,
            "max_advance": max_advance}


def replay_frame_sequence(frame_ids, seed, steps, sampler_state=None) -> dict:
    """The frame id this run WILL draw at each completed step, computed before training.

    A fresh run replays a fresh `FrameSampler`; a continuation replays from the fork
    checkpoint's restored sampler state, which is what makes the prediction correct for
    C0 and C1 rather than merely plausible. Uses the FROZEN sampler, not a copy.
    """
    from icshm.training.trainer import FrameSampler

    sampler = FrameSampler(list(frame_ids), seed=seed)
    start = 0
    if sampler_state is not None:
        sampler.load_state_dict(sampler_state)
    return {start + index + 1: sampler.next() for index in range(steps)}
