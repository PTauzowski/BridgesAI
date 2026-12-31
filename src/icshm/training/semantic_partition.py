"""PR5-A4: WHICH physical parameter group must keep receiving the semantic gradient.

PR5-A2/PR5-A3 cut the semantic->physical edge for ALL four physical inputs of the semantic
pass and stay_cable collapsed within 5,000 updates at every tested cut. PR5-A4 forks the
verified coupled 25k state into two arms that keep exactly one complementary part of that
edge alive after step 25,000:

    A4-O   OPACITY_ONLY   semantic loss -> opacity_logits only
    A4-NO  NON_OPACITY    semantic loss -> means, quats, log_scales only

THE PARTITION, AUDITED FROM SOURCE (docs/PROJECT_SEMANTIC_PR5A4_PREREGISTRATION.md section 4).
`semantic_render.physical_inputs` returns exactly four tensors, keyed by gsplat's rasterizer
argument names; each is the live parameter or an elementwise function of exactly one
GaussianModel parameter:

    input key   GaussianModel attribute   optimizer/strategy key
    means       means                     means
    quats       quats                     quats
    scales      log_scales (exp)          scales
    opacities   opacity_logits (sigmoid)  opacities

`sh_dc`/`sh_rest` are NOT inputs to the semantic pass (`sh_degree=None`, `colors=probabilities`),
so no arm can route semantic gradient to SH; the probe below measures that anyway.

THE MECHANISM IS PR5-A2's DETACH, applied per tensor. `semantic_render.py` is digest-pinned
by the PR5-A2 and sprint sync checks, so it is not edited. Instead `partition_routing()`
rebinds, for the duration of one training call, the two module globals `train_m0` reaches:

  * `icshm.model.semantic_render.physical_inputs` -> the ORIGINAL function, whose live
    outputs are then detached for every route NOT allowed after the cut. Before the cut
    (`detach=False`) the original function's result is returned untouched, so steps up to
    and including 25,000 execute PR5-A2 coupled arithmetic;
  * `icshm.training.semantic_trainer.probe_gradient_routing` -> a partition-aware probe that
    asserts, with `torch.autograd.grad(..., allow_unused=True)`, that exactly the allowed
    routes EXIST (not None) and every other route is None, and ABORTS otherwise.

Both bindings are restored on exit. The RGB pass never calls `physical_inputs`, so RGB and
B_global are untouched by construction. No gradient is zeroed after backward.
"""

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import torch
import yaml

from icshm.training.semantic_routing import (
    PHYSICAL_PARAM_NAMES, SEMANTICALLY_UNREACHABLE_PARAM_NAMES, RoutingError, should_decouple,
)
from icshm.utils.config import ConfigError, SamplingBoundConfig, SemanticConfig, load_config, resolve_config

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_PATH = REPO_ROOT / "configs/experiments/project_semantic_pr5a4.yaml"
WORK_PACKAGE = "PROJECT_SEMANTIC_PR5A4"
PR5A4_ARM_KEY = "pr5a4_arm"
PR5A4_ARM_HASH_KEY = "pr5a4_arm_config_sha256"

# semantic_render.physical_inputs key -> GaussianModel attribute (the routing namespace)
INPUT_TO_ROUTE = {"means": "means", "quats": "quats", "scales": "log_scales", "opacities": "opacity_logits"}
ROUTE_TO_INPUT = {route: key for key, route in INPUT_TO_ROUTE.items()}


class PartitionError(RuntimeError):
    """A routing partition is malformed or the renderer's inputs are not the audited four."""


def validate_routes(routes: Iterable[str]) -> tuple:
    routes = tuple(routes)
    unknown = sorted(set(routes) - set(PHYSICAL_PARAM_NAMES))
    if unknown:
        raise PartitionError(f"unknown physical routes {unknown}; allowed names are {PHYSICAL_PARAM_NAMES}")
    if len(set(routes)) != len(routes):
        raise PartitionError(f"duplicate routes in {routes}")
    if not routes or set(routes) == set(PHYSICAL_PARAM_NAMES):
        raise PartitionError("a PR5-A4 partition keeps a PROPER, non-empty subset of routes; "
                             "all-or-none is PR5-A2/PR5-A3, not PR5-A4")
    return tuple(name for name in PHYSICAL_PARAM_NAMES if name in routes)


def partitioned_inputs(original_physical_inputs, model, detach: bool, allowed_routes) -> dict:
    """The ORIGINAL physical inputs; after the cut, every non-allowed tensor is detached."""
    live = original_physical_inputs(model, detach=False)
    if set(live) != set(INPUT_TO_ROUTE):
        raise PartitionError(f"semantic_render.physical_inputs returned {sorted(live)}, not the audited "
                             f"{sorted(INPUT_TO_ROUTE)}; the partition no longer describes the renderer")
    if not detach:
        return live
    return {key: tensor if INPUT_TO_ROUTE[key] in allowed_routes else tensor.detach()
            for key, tensor in live.items()}


def _norm(tensor: Optional[torch.Tensor]) -> Optional[float]:
    return None if tensor is None else float(tensor.detach().float().norm())


def probe_partitioned_routing(physical_term, semantic_term, weight, model, semantic_logits,
                              expect_decoupled: bool, allowed_routes) -> dict:
    """Structural routing proof for one step. Signature-compatible with
    `semantic_routing.probe_gradient_routing`; `expect_decoupled` means "partition active".

    EXISTS means autograd returns a tensor (not None); ABSENT means autograd returns None.
    Norms and nonzero flags are recorded but never decide anything.
    """
    names = list(PHYSICAL_PARAM_NAMES)
    tensors = [getattr(model, name) for name in names]
    sh_names = list(SEMANTICALLY_UNREACHABLE_PARAM_NAMES)
    sh_tensors = [getattr(model, name) for name in sh_names]
    expected = list(PHYSICAL_PARAM_NAMES) if not expect_decoupled else list(allowed_routes)

    physical_grads = torch.autograd.grad(physical_term, tensors, retain_graph=True, allow_unused=True)
    report = {
        "routing_partition": list(allowed_routes),
        "expected_semantic_routes": expected,
        "physical_objective_grad_norm": {n: _norm(g) for n, g in zip(names, physical_grads)},
        "physical_objective_grad_is_none": {n: g is None for n, g in zip(names, physical_grads)},
        "semantic_grad_norm": {n: None for n in names},
        "semantic_grad_is_none": {n: True for n in names},
        "semantic_sh_grad_is_none": {n: True for n in sh_names},
        "semantic_logit_grad_norm": None,
        "expect_decoupled": bool(expect_decoupled),
        "semantic_term_present": semantic_term is not None,
        "lambda_sem": weight,
    }
    missing_rgb = [n for n, g in zip(names, physical_grads) if g is None]
    if missing_rgb:
        raise RoutingError(f"L_rgb + L_B no longer reaches {missing_rgb}; RGB/B_global routing is broken")
    if semantic_term is None:
        report["routing_verdict"] = "no_semantic_term_this_step"
        return report

    scaled = weight * semantic_term
    semantic_grads = torch.autograd.grad(scaled, tensors + sh_tensors, retain_graph=True, allow_unused=True)
    physical_semantic, sh_semantic = semantic_grads[:len(names)], semantic_grads[len(names):]
    report["semantic_grad_norm"] = {n: _norm(g) for n, g in zip(names, physical_semantic)}
    report["semantic_grad_is_none"] = {n: g is None for n, g in zip(names, physical_semantic)}
    report["semantic_sh_grad_is_none"] = {n: g is None for n, g in zip(sh_names, sh_semantic)}
    reached = [n for n, g in zip(names, physical_semantic) if g is not None]
    report["physical_params_reached_by_semantic_loss"] = reached
    report["physical_params_nonzero_semantic_grad"] = [
        n for n, g in zip(names, physical_semantic) if g is not None and float(g.detach().abs().max()) > 0]
    (logit_grad,) = torch.autograd.grad(scaled, semantic_logits, retain_graph=True, allow_unused=True)
    report["semantic_logit_grad_norm"] = _norm(logit_grad)

    if sorted(reached) != sorted(expected):
        raise RoutingError(
            f"PARTITION VIOLATED: the semantic loss reaches {reached} but "
            f"{'the partition ' + str(list(allowed_routes)) if expect_decoupled else 'the coupled state'} "
            f"requires exactly {expected}. The arm is void."
        )
    if any(g is not None for g in sh_semantic):
        raise RoutingError("the semantic loss reaches an SH parameter; the audited partition is wrong")
    if logit_grad is None:
        raise RoutingError("the semantic loss no longer reaches the semantic logits")
    report["routing_verdict"] = "partitioned" if expect_decoupled else "coupled"
    return report


@contextmanager
def partition_routing(allowed_routes):
    """Rebind the renderer input function and the routing probe for one training call."""
    import icshm.model.semantic_render as semantic_render
    import icshm.training.semantic_trainer as semantic_trainer

    allowed = validate_routes(allowed_routes)
    original_inputs = semantic_render.physical_inputs
    original_probe = semantic_trainer.probe_gradient_routing

    def inputs(model, detach):
        return partitioned_inputs(original_inputs, model, detach, allowed)

    def probe(physical_term, semantic_term, weight, model, semantic_logits, expect_decoupled):
        return probe_partitioned_routing(physical_term, semantic_term, weight, model, semantic_logits,
                                         expect_decoupled, allowed)

    semantic_render.physical_inputs = inputs
    semantic_trainer.probe_gradient_routing = probe
    try:
        yield allowed
    finally:
        semantic_render.physical_inputs = original_inputs
        semantic_trainer.probe_gradient_routing = original_probe


# ---------------------------------------------------------------------------
# Arm schema and contract
# ---------------------------------------------------------------------------


def load_contract(path=CONTRACT_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


@dataclass
class Pr5a4ArmConfig:
    """One PR5-A4 arm. The ONLY scientific field that differs between arms is
    `semantic_routes_after_cut`; `sampling_bound`/`semantic` are byte-copies of PR5-A3's."""

    work_package: str
    arm: str
    run_prefix: str
    base_train_config: str
    expected_base_train_config_sha256: str
    preregistration: str
    expected_preregistration_sha256: str
    decouple_after_step: int
    semantic_routes_after_cut: list
    start_step: int
    max_steps: int
    sampling_bound: SamplingBoundConfig
    semantic: SemanticConfig

    def __post_init__(self) -> None:
        if self.work_package != WORK_PACKAGE:
            raise ConfigError(f"not a PR5-A4 arm config: work_package {self.work_package!r}")
        if self.sampling_bound.mode != "B_global":
            raise ConfigError(f"PR5-A4 inherits B_global; got {self.sampling_bound.mode!r}")
        if self.semantic.loss != "ce" or self.semantic.class_weights is not None \
                or self.semantic.focal_gamma is not None:
            raise ConfigError("PR5-A4 holds ordinary CE without class weights or focal gamma")
        if self.semantic.lambda_final != 0.1:
            raise ConfigError(f"PR5-A4 routes gradients, not lambda; lambda_final must stay 0.1, "
                              f"got {self.semantic.lambda_final!r}")
        try:
            validate_routes(self.semantic_routes_after_cut)
        except PartitionError as exc:
            raise ConfigError(str(exc)) from exc
        if not 0 <= self.start_step < self.max_steps:
            raise ConfigError(f"start_step {self.start_step} must lie before max_steps {self.max_steps}")


def validate_arm_against_contract(arm_cfg: Pr5a4ArmConfig, contract: dict) -> dict:
    arms = contract["arms"]
    if arm_cfg.arm not in arms:
        raise PartitionError(f"arm {arm_cfg.arm!r} is not declared in the PR5-A4 contract ({sorted(arms)})")
    declared = arms[arm_cfg.arm]
    for field_name in ("decouple_after_step", "start_step", "max_steps"):
        if getattr(arm_cfg, field_name) != declared[field_name]:
            raise PartitionError(f"{arm_cfg.arm}.{field_name} = {getattr(arm_cfg, field_name)!r}, "
                                 f"contract declares {declared[field_name]!r}")
    if list(arm_cfg.semantic_routes_after_cut) != list(declared["semantic_routes_after_cut"]):
        raise PartitionError(f"{arm_cfg.arm}: routes {arm_cfg.semantic_routes_after_cut} differ from the "
                             f"sealed {declared['semantic_routes_after_cut']}")
    if sorted(declared["semantic_routes_after_cut"] + declared["detached_routes_after_cut"]) != \
            sorted(contract["partition"]["physical_routes"]):
        raise PartitionError(f"{arm_cfg.arm}: allowed + detached routes do not partition the physical routes")
    if sorted(contract["partition"]["physical_routes"]) != sorted(PHYSICAL_PARAM_NAMES) or \
            sorted(contract["partition"]["input_key_to_parameter"].items()) != sorted(INPUT_TO_ROUTE.items()):
        raise PartitionError("the sealed partition no longer matches the audited renderer inputs")
    if arm_cfg.decouple_after_step != contract["fork_step"] or arm_cfg.max_steps != contract["endpoint_step"]:
        raise PartitionError("fork/endpoint differ from the sealed contract")
    if arm_cfg.base_train_config != contract["seed"]["base_train_config"] or \
            arm_cfg.expected_base_train_config_sha256 != contract["seed"]["base_train_config_sha256"]:
        raise PartitionError("the arm does not train under the sealed seed-29 base config")
    if should_decouple(arm_cfg.decouple_after_step, arm_cfg.decouple_after_step) or \
            not should_decouple(arm_cfg.decouple_after_step + 1, arm_cfg.decouple_after_step):
        raise PartitionError("should_decouple no longer means 'completed S coupled, S+1 partitioned'")
    return declared


def load_pr5a4_arm_config(path, contract: Optional[dict] = None) -> Pr5a4ArmConfig:
    arm_cfg = resolve_config(load_config(Path(path), Pr5a4ArmConfig))
    validate_arm_against_contract(arm_cfg, contract if contract is not None else load_contract())
    return arm_cfg


def is_pr5a4_arm_config(path) -> bool:
    try:
        data = yaml.safe_load(Path(path).read_text())
    except (OSError, yaml.YAMLError):
        return False
    return isinstance(data, dict) and data.get("work_package") == WORK_PACKAGE


def scientific_config_difference(a: dict, b: dict) -> list:
    ignored = {"arm", "run_prefix", "start_step", "max_steps"}
    return sorted(key for key in set(a) | set(b) if key not in ignored and a.get(key) != b.get(key))


def engineering_probe_positions(contract: dict) -> dict:
    probe = contract["engineering_probe"]
    endpoint, compression = int(probe["probe_endpoint"]), int(probe["compression"])
    span = int(contract["endpoint_step"]) - int(contract["fork_step"])
    if span % compression:
        raise PartitionError(f"post-fork span {span} is not divisible by {compression}")
    cut = endpoint - span // compression
    crossing_start = cut - int(probe["crossing_start_offset"])
    if not (int(probe["minimum_crossing_start"]) <= crossing_start < cut < endpoint):
        raise PartitionError(f"probe positions out of order: {crossing_start}, {cut}, {endpoint}")
    return {"crossing_start": crossing_start, "cut": cut, "endpoint": endpoint}


# ---------------------------------------------------------------------------
# Routing report, recomputed from each arm's own routing log
# ---------------------------------------------------------------------------


def partition_routing_report(arm_dirs: dict, contract: dict, expected_frames: Optional[dict] = None,
                             required_evidence: Optional[dict] = None) -> dict:
    """Every supervised probe: coupled (all four routes EXIST) at or before the arm's cut,
    exactly the arm's routes EXIST after it (the rest None), no SH route, logits and the
    RGB+B_global route alive. Plus the contract's boundary evidence and frame order."""
    required = contract["routing_diagnostic"]["required_evidence"] if required_evidence is None else required_evidence
    physical = sorted(PHYSICAL_PARAM_NAMES)
    report = {"arms": {}, "consistent": True, "frame_order_matched": True}
    frames_by_arm = {}
    for arm, directory in arm_dirs.items():
        directory = Path(directory)
        provenance = json.loads((directory / "arm_provenance.json").read_text())
        cut = provenance.get("decouple_after_step")
        routes = sorted(provenance.get("semantic_routes_after_cut") or [])
        path = directory / "routing.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
        problems = []
        for row in [r for r in rows if r.get("semantic_term_present")]:
            step = int(row["step"])
            active = should_decouple(step, cut)
            expected = routes if active else physical
            existing = sorted(name for name, none in (row.get("semantic_grad_is_none") or {}).items() if not none)
            if bool(row.get("decoupled")) != active:
                problems.append(f"step {step}: logged partition-active={row.get('decoupled')} but should be {active}")
            if existing != expected:
                problems.append(f"step {step}: semantic routes {existing}, expected {expected}")
            if sorted(row.get("expected_semantic_routes") or []) != expected:
                problems.append(f"step {step}: probe expected {row.get('expected_semantic_routes')}")
            if not all((row.get("semantic_sh_grad_is_none") or {}).values()) or not row.get("semantic_sh_grad_is_none"):
                problems.append(f"step {step}: SH route not proven absent")
            if any((row.get("physical_objective_grad_is_none") or {"x": True}).values()):
                problems.append(f"step {step}: RGB+B_global route to a physical parameter missing")
            if not (row.get("semantic_logit_grad_norm") or 0) > 0:
                problems.append(f"step {step}: semantic logits received no gradient")
        evidence = required.get(arm)
        evidence_steps = []
        if evidence is not None:
            evidence_steps = [int(r["step"]) for r in rows if r.get("semantic_term_present")
                              and evidence["first"] <= int(r["step"]) <= evidence["last"]
                              and sorted(n for n, none in r["semantic_grad_is_none"].items() if not none)
                              == sorted(evidence["routes"])]
            if not evidence_steps:
                problems.append(f"no supervised probe with routes {evidence['routes']} in "
                                f"[{evidence['first']}, {evidence['last']}]")
        frames = {int(r["step"]): r.get("frame_id") for r in rows}
        frames_by_arm[arm] = frames
        if expected_frames is not None:
            wrong = sorted(s for s, f in frames.items() if s in expected_frames and expected_frames[s] != f)
            if wrong:
                problems.append(f"realized frames differ from the sealed sampler replay at {wrong}")
                report["frame_order_matched"] = False
        report["arms"][arm] = {"decouple_after_step": cut, "semantic_routes_after_cut": routes,
                               "probed_steps": sorted(frames),
                               "supervised_probed_steps": [int(r["step"]) for r in rows if r.get("semantic_term_present")],
                               "required_boundary_evidence_steps": evidence_steps,
                               "problems": problems, "consistent": not problems}
        report["consistent"] = report["consistent"] and not problems
    names = sorted(frames_by_arm)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = set(frames_by_arm[a]) & set(frames_by_arm[b])
            bad = sorted(s for s in shared if frames_by_arm[a][s] != frames_by_arm[b][s])
            if bad:
                report["frame_order_matched"] = False
                report["consistent"] = False
                report.setdefault("pairwise_frame_mismatch", {})[f"{a}|{b}"] = bad
    return report
