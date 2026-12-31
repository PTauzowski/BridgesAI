"""PR5-A3: WHEN the semantic->physical gradient edge is removed, and nothing else.

PR5-A2 cut the edge after completed step 10,000 and found RGB recovery with a severe
stay_cable cost. PR5-A3 holds that method fixed and moves only the cut: 20,000 and 25,000,
both ending at 30,000. The contract is configs/experiments/project_semantic_pr5a3.yaml.

WHAT THIS MODULE ADDS, and why it is a new module. `icshm.utils.config`, the semantic
evaluator and the PR5-A2 trainer script are digest-pinned by the PR5-A2 and step-20k sync
checks, so PR5-A3 cannot extend them in place without silently breaking those pins.
Everything PR5-A3 needs that did not exist is therefore here:

  * `Pr5a3ArmConfig` -- the arm schema, and its validation against the sealed contract;
  * the cut boundary (it REUSES `semantic_routing.should_decouple`, never re-states it);
  * upstream-checkpoint sealing and verification -- reuse is authorized only with exact
    provenance, never because a file exists;
  * the per-arm routing-probe request, the synthetic engineering-probe mapping, and the
    hardware gate that keeps RTX 4090 output out of the formal evidence.

WHAT IT DOES NOT ADD: no loss, no schedule, no threshold, no second decoupling mechanism.
The intervention is `train_m0(decouple_after_step=S)`, the PR5-A2 detach, unchanged.
"""

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import yaml

from icshm.training.semantic_fork import FORK_COMPONENTS, fork_state_digests
from icshm.training.semantic_routing import should_decouple
from icshm.utils.config import (
    ConfigError, SamplingBoundConfig, SemanticConfig, canonical_config_hash, load_config,
    resolve_config,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_PATH = REPO_ROOT / "configs/experiments/project_semantic_pr5a3.yaml"
WORK_PACKAGE = "PROJECT_SEMANTIC_PR5A3"
# The checkpoint `hashes` key under which the PR5-A3 trainer records the arm-config hash --
# the same convention as `icshm.utils.config.SEMANTIC_ARM_SCHEMAS`, under a new name.
PR5A3_ARM_HASH_KEY = "pr5a3_arm_config_sha256"
PR5A3_ARM_KEY = "pr5a3_arm"
UPSTREAM_SEAL_KIND = "PR5A3_UPSTREAM_CHECKPOINT_SEAL"
# Provenance keys a checkpoint must carry identically to its seal. The seed is carried by
# `train_config_sha256`: the canonical hash of the seed-29 config differs from every
# other seed's.
IDENTITY_HASH_KEYS = ("protocol_id", "dataset_config_sha256", "train_config_sha256",
                      "dataset_manifest_sha256", "split_sha256")


class TimingContractError(RuntimeError):
    """A PR5-A3 artifact disagrees with the sealed contract."""


class UpstreamCheckpointError(RuntimeError):
    """A continuation's upstream checkpoint is not the sealed, authorized one."""


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_contract(path=CONTRACT_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


# ---------------------------------------------------------------------------
# 1. Arm schema
# ---------------------------------------------------------------------------


@dataclass
class Pr5a3ArmConfig:
    """One PR5-A3 segment. `sampling_bound` and `semantic` are byte-copies of PR5-A2's.

    `start_step`/`max_steps` are run boundaries: every PR5-A3 segment RESUMES from a sealed
    upstream checkpoint, so its first update is `start_step + 1`. The only scientific field
    that differs between segments is `decouple_after_step`.
    """

    work_package: str
    arm: str
    run_prefix: str
    base_train_config: str
    expected_base_train_config_sha256: str
    preregistration: str
    expected_preregistration_sha256: str
    decouple_after_step: Optional[int]
    start_step: int
    max_steps: int
    sampling_bound: SamplingBoundConfig
    semantic: SemanticConfig

    def __post_init__(self) -> None:
        if self.work_package != WORK_PACKAGE:
            raise ConfigError(f"not a PR5-A3 arm config: work_package {self.work_package!r}")
        if self.sampling_bound.mode != "B_global":
            raise ConfigError("PR5-A3 inherits the frozen RGB method B_global; got "
                              f"{self.sampling_bound.mode!r}")
        if self.semantic.loss != "ce":
            raise ConfigError(f"PR5-A3 holds ordinary CE; got {self.semantic.loss!r}. Weighted "
                              "CE and focal remain unauthorized.")
        if self.semantic.class_weights is not None or self.semantic.focal_gamma is not None:
            raise ConfigError("PR5-A3 forbids class weights and focal gamma (ordinary CE only)")
        if self.semantic.lambda_final != 0.1:
            raise ConfigError("PR5-A3 moves the cut, not lambda; lambda_final must stay 0.1, "
                              f"got {self.semantic.lambda_final!r}")
        if self.decouple_after_step is not None and self.decouple_after_step < 0:
            raise ConfigError(f"decouple_after_step must be >= 0, got {self.decouple_after_step}")
        if not 0 <= self.start_step < self.max_steps:
            raise ConfigError(f"start_step {self.start_step} must lie before max_steps {self.max_steps}")


def validate_arm_against_contract(arm_cfg: Pr5a3ArmConfig, contract: dict) -> dict:
    """The arm config must say exactly what the sealed contract says about that arm."""
    arms = contract["arms"]
    if arm_cfg.arm not in arms:
        raise TimingContractError(f"arm {arm_cfg.arm!r} is not declared in the PR5-A3 contract "
                                  f"(declared: {sorted(arms)})")
    declared = arms[arm_cfg.arm]
    for field_name in ("decouple_after_step", "start_step", "max_steps"):
        if getattr(arm_cfg, field_name) != declared[field_name]:
            raise TimingContractError(
                f"{arm_cfg.arm}.{field_name} = {getattr(arm_cfg, field_name)!r} but the sealed "
                f"contract declares {declared[field_name]!r}. The cut is NOT swept."
            )
    seed = contract["seed"]
    if arm_cfg.base_train_config != seed["base_train_config"] or \
            arm_cfg.expected_base_train_config_sha256 != seed["base_train_config_sha256"]:
        raise TimingContractError("the arm does not train under the sealed seed-29 base config")
    boundary = cut_boundary(arm_cfg.decouple_after_step)
    # A coupled segment's last coupled update is simply its last update.
    last_coupled = (arm_cfg.max_steps if boundary["last_coupled_update"] is None
                    else boundary["last_coupled_update"])
    if declared["last_coupled_update"] != last_coupled:
        raise TimingContractError(
            f"{arm_cfg.arm}: contract says last coupled update {declared['last_coupled_update']!r}, "
            f"should_decouple says {last_coupled!r}"
        )
    if declared["first_decoupled_update"] != boundary["first_decoupled_update"]:
        raise TimingContractError(
            f"{arm_cfg.arm}: contract says first decoupled update "
            f"{declared['first_decoupled_update']!r}, should_decouple says "
            f"{boundary['first_decoupled_update']!r}"
        )
    return declared


def load_pr5a3_arm_config(path, contract: Optional[dict] = None) -> Pr5a3ArmConfig:
    arm_cfg = resolve_config(load_config(Path(path), Pr5a3ArmConfig))
    validate_arm_against_contract(arm_cfg, contract if contract is not None else load_contract())
    return arm_cfg


def is_pr5a3_arm_config(path) -> bool:
    try:
        data = yaml.safe_load(Path(path).read_text())
    except (OSError, yaml.YAMLError):
        return False
    return isinstance(data, dict) and data.get("work_package") == WORK_PACKAGE


def scientific_config_difference(a: dict, b: dict) -> list:
    """Keys in which two arm-config mappings differ, excluding identity and run boundaries."""
    ignored = {"arm", "run_prefix", "start_step", "max_steps"}
    return sorted(key for key in set(a) | set(b) if key not in ignored and a.get(key) != b.get(key))


# ---------------------------------------------------------------------------
# 2. The cut
# ---------------------------------------------------------------------------


def cut_boundary(decouple_after_step: Optional[int]) -> dict:
    """The boundary, derived FROM `should_decouple` rather than re-stated beside it."""
    if decouple_after_step is None:
        return {"last_coupled_update": None, "first_decoupled_update": None}
    last_coupled = decouple_after_step
    first_decoupled = decouple_after_step + 1
    if should_decouple(last_coupled, decouple_after_step) or \
            not should_decouple(first_decoupled, decouple_after_step):
        raise TimingContractError(f"should_decouple no longer implements 'completed step "
                                  f"{last_coupled} coupled, update {first_decoupled} decoupled'")
    return {"last_coupled_update": last_coupled, "first_decoupled_update": first_decoupled}


def segment_probe_request(declared_arm: dict, decouple_after_step: Optional[int],
                          first_step: int, last_step: int, window: int) -> list:
    """The steps this segment asks to probe, clipped to the steps it actually executes.

    Explicit contract steps, plus a `window` either side of each declared boundary and of
    the (possibly probe-overridden) cut. Clipping BEFORE resolution is the lesson of PR5-A2
    run 20260910T085457Z, whose continuations were asked to probe steps they never ran.
    """
    steps = {int(step) for step in declared_arm.get("routing_probe_steps", [])}
    boundaries = {int(step) for step in declared_arm.get("routing_boundary_steps", [])}
    if decouple_after_step is not None:
        boundaries.add(int(decouple_after_step))
    for boundary in boundaries:
        steps |= {boundary - offset for offset in range(window)}
        steps |= {boundary + 1 + offset for offset in range(window)}
    return sorted(step for step in steps if first_step <= step <= last_step)


def diagnostic_train_config(train_cfg, extra_steps):
    """A COPY of the frozen train config whose checkpoint list also holds `extra_steps`.

    I/O only: `save_semantic_checkpoint` reads state and changes none. The caller records
    `canonical_config_hash` of the UNMODIFIED config, which is what the frozen evaluators
    cross-check, so the frozen identity is not disturbed.
    """
    if not extra_steps:
        return train_cfg
    modified = copy.deepcopy(train_cfg)
    modified.checkpoint.steps = sorted(set(modified.checkpoint.steps) | {int(s) for s in extra_steps})
    return modified


# ---------------------------------------------------------------------------
# 3. Upstream checkpoints: seal once, verify before every continuation
# ---------------------------------------------------------------------------


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def sampler_state_from_seal(seal: dict) -> dict:
    """Rebuild a `FrameSampler` state from its JSON form (python's RNG wants tuples)."""
    state = seal["sampler_state"]
    version, internal, gauss_next = state["rng_state"]
    return {"rng_state": (version, tuple(internal), gauss_next),
            "order": list(state["order"]), "position": int(state["position"])}


def seal_upstream_checkpoint(checkpoint_path, *, evidence_class: str, expected_completed_step: int,
                             producing: dict, identity: dict) -> dict:
    """Digest a checkpoint that a PR5-A3 continuation will start from.

    `identity` names the provenance keys that make it THIS checkpoint (e.g.
    {"pr5a2_arm": "C0_COUPLED_CONTINUE"}); they are copied out of the checkpoint itself and
    must be present there.
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    completed = checkpoint.get("completed_step")
    if completed != expected_completed_step:
        raise UpstreamCheckpointError(
            f"{checkpoint_path} is at completed step {completed}, expected {expected_completed_step}"
        )
    missing = [name for name in FORK_COMPONENTS if name not in checkpoint]
    if missing:
        raise UpstreamCheckpointError(f"{checkpoint_path} lacks resume components {missing}")
    _assert_state_usable(checkpoint, checkpoint_path)
    hashes = checkpoint.get("hashes") or {}
    for key, value in identity.items():
        if hashes.get(key) != value:
            raise UpstreamCheckpointError(
                f"{checkpoint_path} records {key}={hashes.get(key)!r}, expected {value!r}"
            )
    absent = [key for key in IDENTITY_HASH_KEYS if key not in hashes]
    if absent:
        raise UpstreamCheckpointError(f"{checkpoint_path} records no {absent}")
    return {
        "seal_kind": UPSTREAM_SEAL_KIND,
        "work_package": WORK_PACKAGE,
        "evidence_class": evidence_class,
        "producing": producing,
        "fork_checkpoint": str(checkpoint_path),
        "fork_checkpoint_sha256": sha256_file(checkpoint_path),
        "digests": fork_state_digests(checkpoint),
        "identity": dict(identity),
        "checkpoint_hashes": {key: hashes[key] for key in sorted(hashes)},
        "sampler_state": _jsonable(checkpoint["sampler_state"]),
    }


def _assert_state_usable(checkpoint: dict, path) -> None:
    model_state = checkpoint["model_state"]
    logits = checkpoint["semantic_state"]["logits"]
    if int(model_state["means"].shape[0]) != int(logits.shape[0]):
        raise UpstreamCheckpointError(
            f"{path}: {int(model_state['means'].shape[0])} Gaussians vs {int(logits.shape[0])} logits"
        )
    for key, tensor in list(model_state.items()) + [("semantic_logits", logits)]:
        if not bool(torch.isfinite(tensor).all()):
            raise UpstreamCheckpointError(f"{path}: non-finite values in {key}")
    if checkpoint.get("sampling_bound_state") is None:
        raise UpstreamCheckpointError(f"{path}: no B_global state; lambda_B would be re-fitted")


def verify_upstream_checkpoint(checkpoint_path, seal: dict, *, expected_evidence_class: str,
                               expected_completed_step: int, allowed_evidence_classes,
                               expected_identity: dict, expected_hashes: dict) -> dict:
    """Refuse to continue from anything but the exact sealed, authorized upstream state.

    Checks, in order: seal kind; evidence class (declared AND allowed); completed step
    (seal and file); file digest; every per-component state digest; identity keys; the
    frozen provenance hashes against LIVE values (this is where a wrong seed fails, via
    the seed-29 `train_config_sha256`); population alignment and finiteness. The checkpoint
    is loaded once.
    """
    if seal.get("seal_kind") != UPSTREAM_SEAL_KIND:
        raise UpstreamCheckpointError(f"not a PR5-A3 upstream seal: {seal.get('seal_kind')!r}")
    evidence_class = seal.get("evidence_class")
    if evidence_class != expected_evidence_class:
        raise UpstreamCheckpointError(
            f"upstream evidence class {evidence_class!r}, this segment requires "
            f"{expected_evidence_class!r}"
        )
    if evidence_class not in set(allowed_evidence_classes):
        raise UpstreamCheckpointError(
            f"upstream evidence class {evidence_class!r} is not allowed here "
            f"(allowed: {sorted(allowed_evidence_classes)})"
        )
    sealed_step = seal["digests"].get("completed_step")
    if sealed_step != expected_completed_step:
        raise UpstreamCheckpointError(
            f"the sealed upstream is at completed step {sealed_step}; this segment starts at "
            f"{expected_completed_step}. A {sealed_step} checkpoint cannot stand in for "
            f"{expected_completed_step}."
        )
    for key, value in expected_identity.items():
        if seal.get("identity", {}).get(key) != value:
            raise UpstreamCheckpointError(
                f"sealed upstream identity {key}={seal.get('identity', {}).get(key)!r}, "
                f"expected {value!r}"
            )
    actual_file = sha256_file(checkpoint_path)
    if actual_file != seal["fork_checkpoint_sha256"]:
        raise UpstreamCheckpointError(
            f"upstream checkpoint bytes differ from the seal: {actual_file} != "
            f"{seal['fork_checkpoint_sha256']}"
        )
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    if checkpoint.get("completed_step") != expected_completed_step:
        raise UpstreamCheckpointError(
            f"upstream checkpoint is at completed step {checkpoint.get('completed_step')}, "
            f"expected {expected_completed_step}"
        )
    actual = fork_state_digests(checkpoint)
    differing = [f"{group}.{key}" for group in ("component", "physical", "semantic")
                 for key, value in seal["digests"][group].items()
                 if actual[group].get(key) != value]
    if differing:
        raise UpstreamCheckpointError("upstream state differs from the seal in: "
                                      + ", ".join(sorted(differing)))
    hashes = checkpoint.get("hashes") or {}
    for key, value in expected_identity.items():
        if hashes.get(key) != value:
            raise UpstreamCheckpointError(f"upstream checkpoint records {key}={hashes.get(key)!r}, "
                                          f"expected {value!r}")
    for key, value in expected_hashes.items():
        if hashes.get(key) != value:
            hint = " (a different seed or training config)" if key == "train_config_sha256" else ""
            raise UpstreamCheckpointError(
                f"upstream checkpoint provenance {key}={hashes.get(key)!r} != live {value!r}{hint}"
            )
    _assert_state_usable(checkpoint, checkpoint_path)
    return {"verified": True, "evidence_class": evidence_class,
            "fork_checkpoint_sha256": actual_file,
            "completed_step": actual["completed_step"],
            "num_gaussians": actual["num_gaussians"]}


def live_identity_hashes(dataset_config_hash: str, train_config_hash: str,
                         dataset_manifest_sha256: str, split_sha256: str, protocol_id: str) -> dict:
    return {"protocol_id": protocol_id, "dataset_config_sha256": dataset_config_hash,
            "train_config_sha256": train_config_hash,
            "dataset_manifest_sha256": dataset_manifest_sha256, "split_sha256": split_sha256}


# ---------------------------------------------------------------------------
# 4. Hardware, and the engineering-probe mapping
# ---------------------------------------------------------------------------


def hardware_gate(device_name: Optional[str], mode: str, contract: dict) -> dict:
    """Formal PR5-A3 evidence comes from the A6000 only; engineering runs may use the 4090."""
    hardware = contract["hardware"]
    name = device_name or ""
    if mode == "formal":
        required = hardware["formal"]["gpu_name_must_contain"]
        if required not in name:
            raise TimingContractError(
                f"formal PR5-A3 arms must run on the {required}; this device is {name!r}. "
                "Use --max-steps (engineering mode) on any other GPU."
            )
        return {"mode": mode, "device_name": name, "formal_hardware": True}
    if mode in ("probe", "engineering"):
        accepted = hardware["engineering"]["accepted_gpu_name_contains"]
        return {"mode": mode, "device_name": name, "formal_hardware": False,
                "engineering_hardware_recognised": any(token in name for token in accepted),
                "evidence_class": contract["engineering_probe"]["evidence_class"]}
    raise TimingContractError(f"unknown run mode {mode!r}")


def engineering_probe_positions(contract: dict) -> dict:
    """Map (20000, 25000, 30000) into a short run, preserving order and the 10k:5k ratio."""
    probe = contract["engineering_probe"]
    endpoint, compression = int(probe["probe_endpoint"]), int(probe["compression"])
    formal_end = int(contract["endpoint_step"])
    cuts = {}
    for arm, declared in contract["arms"].items():
        if declared["role"] != "FORMAL_ARM":
            continue
        span = formal_end - int(declared["decouple_after_step"])
        if span % compression:
            raise TimingContractError(f"{arm}: post-cut span {span} is not divisible by {compression}")
        cuts[arm] = endpoint - span // compression
    ordered = sorted(cuts.values())
    first, second = ordered[0], ordered[-1]
    if not (int(probe["minimum_first_cut"]) <= first < second < endpoint):
        raise TimingContractError(f"probe positions out of order: {cuts}, endpoint {endpoint}")
    return {"prefix_end": first, "cuts": cuts, "first_cut": first, "second_cut": second,
            "endpoint": endpoint}


def arm_hash_record(arm_cfg: Pr5a3ArmConfig, arm_config_path, contract_sha256: str) -> dict:
    return {PR5A3_ARM_KEY: arm_cfg.arm, PR5A3_ARM_HASH_KEY: canonical_config_hash(arm_cfg),
            "pr5a3_arm_config_file_sha256": sha256_file(arm_config_path),
            "pr5a3_preregistration_sha256": contract_sha256}


def write_json(path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


# ---------------------------------------------------------------------------
# 5. Routing and frame-order report, recomputed from the segments' own logs
# ---------------------------------------------------------------------------


def _read_jsonl(path) -> list:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def routing_report(segment_dirs: dict, contract: dict, expected_frames: Optional[dict] = None,
                   required_evidence: Optional[dict] = None) -> dict:
    """Is every segment's measured routing what it declared, around the right boundary?

    `segment_dirs` maps arm name -> directory holding `arm_provenance.json` and
    `routing.jsonl`. For every supervised probed row: the row's `decoupled` flag must equal
    `should_decouple(step, declared cut)`, a decoupled row must reach no physical parameter
    (autograd `None` for all four), a coupled row must reach all four, and the semantic
    logits must receive gradient. Each segment must also carry the contract's required
    boundary evidence. `expected_frames` (step -> frame id, replayed from the sealed sampler)
    checks the realized frame order; pairwise agreement on shared steps is checked as well.
    `required_evidence` replaces the contract's windows for the ENGINEERING probe only, whose
    positions are the compressed mapping of the formal ones.
    """
    required = (contract["routing_diagnostic"]["required_evidence"] if required_evidence is None
                else required_evidence)
    physical = sorted(contract["intervention"]["physical_parameters_detached"])
    report = {"segments": {}, "consistent": True, "frame_order_matched": True}
    frames_by_segment = {}
    for arm, directory in segment_dirs.items():
        provenance = json.loads((Path(directory) / "arm_provenance.json").read_text())
        cut = provenance.get("decouple_after_step")
        rows = _read_jsonl(Path(directory) / "routing.jsonl")
        supervised = [row for row in rows if row.get("semantic_term_present")]
        problems = []
        for row in supervised:
            step = int(row["step"])
            should = should_decouple(step, cut)
            reached = sorted(row.get("physical_params_reached_by_semantic_loss") or [])
            if bool(row.get("decoupled")) != should:
                problems.append(f"step {step}: logged decoupled={row.get('decoupled')} but "
                                f"should_decouple={should}")
            if should and (reached or not all((row.get("semantic_grad_is_none") or {}).values())):
                problems.append(f"step {step}: decoupled but semantic loss reaches {reached}")
            if not should and reached != physical:
                problems.append(f"step {step}: coupled but semantic loss reaches only {reached}")
            if not (row.get("semantic_logit_grad_norm") or 0) > 0:
                problems.append(f"step {step}: semantic logits received no gradient")
        evidence = required.get(arm)
        evidence_rows = []
        if evidence is not None:
            evidence_rows = [int(row["step"]) for row in supervised
                             if evidence["first"] <= int(row["step"]) <= evidence["last"]
                             and bool(row.get("decoupled")) == bool(evidence["decoupled"])]
            if not evidence_rows:
                problems.append(f"no supervised {'decoupled' if evidence['decoupled'] else 'coupled'} "
                                f"probe in [{evidence['first']}, {evidence['last']}]")
        frames = {int(row["step"]): row.get("frame_id") for row in rows}
        frames_by_segment[arm] = frames
        if expected_frames is not None:
            wrong = sorted(step for step, frame in frames.items()
                           if step in expected_frames and expected_frames[step] != frame)
            if wrong:
                problems.append(f"realized frame differs from the sealed sampler replay at {wrong}")
                report["frame_order_matched"] = False
        report["segments"][arm] = {
            "decouple_after_step": cut,
            "probed_steps": sorted(frames),
            "supervised_probed_steps": [int(row["step"]) for row in supervised],
            "required_boundary_evidence_steps": evidence_rows,
            "problems": problems,
            "consistent": not problems,
        }
        report["consistent"] = report["consistent"] and not problems
    names = sorted(frames_by_segment)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = set(frames_by_segment[a]) & set(frames_by_segment[b])
            mismatched = sorted(s for s in shared if frames_by_segment[a][s] != frames_by_segment[b][s])
            if mismatched:
                report["frame_order_matched"] = False
                report["consistent"] = False
                report.setdefault("pairwise_frame_mismatch", {})[f"{a}|{b}"] = mismatched
    return report
