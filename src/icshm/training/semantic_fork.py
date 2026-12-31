"""PR5-A2 shared-prefix fork: proving two continuations start from one identical state.

PR5-A2 trains ONE M0 trajectory on seed 29 to completed step 10,000, then forks two
continuations from that single checkpoint:

    C0_COUPLED_CONTINUE   steps 10,001..30,000, semantic gradient reaches geometry
    C1_LATE_DECOUPLED     steps 10,001..30,000, semantic gradient reaches logits only

The scientific value of the design is that before the fork the two arms DO NOT EXIST
separately -- there is one trajectory -- so the only thing that can explain a difference
at step 30,000 is the one declared factor. That argument is only as good as the proof
that both continuations really did start from the same bytes, which is what this module
computes: a recursive, dtype- and shape-sensitive digest of every component of the fork
checkpoint, recorded in provenance and re-verified by each continuation on load.

WHAT THIS MODULE DOES NOT CLAIM. Parameter trajectories are NOT bit-identical after the
fork, and PR5-A2 never says they are: gsplat's backward accumulates with CUDA atomics.
The claim is identical starting state plus identical intended frame order.

A KNOWN AND DELIBERATE DISCONTINUITY, recorded rather than hidden. The frozen
`trainer.save_checkpoint`/`restore_rng_state` pair carries the python, numpy and
torch-CPU generators, but NOT the CUDA generator -- and gsplat's `split()` draws its
perturbation with `torch.randn(..., device=cuda)`. Both continuations call
`_seed_all(seed)` before restoring, so both begin from the SAME CUDA generator state and
fork identity holds exactly. But that state is the seed's initial one, not the one the
prefix ended with, so neither continuation is a bit-continuation of the prefix's CUDA
stream. This affects C0 and C1 identically, which is what the causal contrast needs; it
is why C0's own agreement with PR5-A is reported as a replication rather than assumed.
Fixing it would require editing the frozen `restore_rng_state`, which PR5-A2 may not do.
"""

import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch

# Every component of the fork checkpoint that must match between C0 and C1.
# `hashes` is excluded: it records provenance strings, not trainable state.
FORK_COMPONENTS = (
    "completed_step",
    "model_state",
    "semantic_state",
    "optimizer_states",
    "semantic_optimizer_state",
    "means_scheduler_state",
    "strategy_state",
    "sampler_state",
    "rng_state",
    "sampling_bound_state",
)

# The six frozen physical keys, hashed individually so a report can say WHICH tensor
# differed, not merely that something did.
#
# TWO NAMESPACES, DELIBERATELY NOT UNIFIED. A checkpoint's `model_state` is keyed by the
# names gsplat's strategy uses (`GaussianModel.parameters_for_strategy`) -- "scales",
# "opacities", "sh0", "shN" -- while `semantic_routing.PHYSICAL_PARAM_NAMES` uses the
# GaussianModel ATTRIBUTE names -- "log_scales", "opacity_logits", "sh_dc", "sh_rest".
# The frozen `GaussianModel.load_state_dict` owns that mapping, so neither name set may
# be "tidied" into the other here.
PHYSICAL_STATE_KEYS = ("means", "scales", "quats", "opacities", "sh0", "shN")


class ForkIdentityError(RuntimeError):
    """A continuation did not start from the sealed fork state."""


def _digest_obj(obj) -> str:
    """Canonical sha256 of arbitrary checkpoint state, sensitive to dtype and shape.

    Tensors hash their exact bytes together with dtype and shape, so a reshaped or
    recast tensor cannot collide with the original. Containers hash structurally with
    sorted keys. Anything else falls back to a stable repr -- adequate for the small
    scalars and python RNG tuples that appear in these payloads.
    """
    hasher = hashlib.sha256()

    def feed(value) -> None:
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            hasher.update(b"T|")
            hasher.update(str(tensor.dtype).encode())
            hasher.update(b"|")
            hasher.update(json.dumps(list(tensor.shape)).encode())
            hasher.update(b"|")
            hasher.update(tensor.numpy().tobytes())
        elif isinstance(value, np.ndarray):
            hasher.update(b"A|")
            hasher.update(str(value.dtype).encode())
            hasher.update(b"|")
            hasher.update(json.dumps(list(value.shape)).encode())
            hasher.update(b"|")
            hasher.update(np.ascontiguousarray(value).tobytes())
        elif isinstance(value, dict):
            hasher.update(b"D|")
            for key in sorted(value, key=repr):
                hasher.update(repr(key).encode())
                hasher.update(b"=")
                feed(value[key])
                hasher.update(b";")
        elif isinstance(value, (list, tuple)):
            hasher.update(b"L|")
            for item in value:
                feed(item)
                hasher.update(b";")
        elif isinstance(value, (int, float, bool, str, bytes)) or value is None:
            hasher.update(b"S|")
            hasher.update(repr(value).encode())
        else:
            hasher.update(b"R|")
            hasher.update(repr(value).encode())

    feed(obj)
    return hasher.hexdigest()


def file_digest(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fork_state_digests(checkpoint: dict) -> dict:
    """Per-component digests of a loaded fork checkpoint -- section 7's required hashes.

    Physical and semantic parameters are additionally broken out tensor by tensor, so a
    mismatch report names the offending tensor.
    """
    digests = {"component": {}, "physical": {}, "semantic": {}}
    for name in FORK_COMPONENTS:
        if name in checkpoint:
            digests["component"][name] = _digest_obj(checkpoint[name])
    model_state = checkpoint.get("model_state", {})
    for key in PHYSICAL_STATE_KEYS:
        if key in model_state:
            digests["physical"][key] = _digest_obj(model_state[key])
    for key, value in checkpoint.get("semantic_state", {}).items():
        digests["semantic"][key] = _digest_obj(value)
    digests["completed_step"] = checkpoint.get("completed_step")
    digests["num_gaussians"] = (
        int(model_state["means"].shape[0]) if "means" in model_state else None
    )
    digests["num_semantic_logits"] = (
        int(checkpoint["semantic_state"]["logits"].shape[0])
        if checkpoint.get("semantic_state", {}).get("logits") is not None else None
    )
    return digests


def seal_fork(checkpoint_path, expected_completed_step: Optional[int] = None) -> dict:
    """Load, validate and digest the fork checkpoint. Run ONCE, before either
    continuation, and record the result; both continuations then verify against it."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if expected_completed_step is not None and checkpoint["completed_step"] != expected_completed_step:
        raise ForkIdentityError(
            f"fork checkpoint {checkpoint_path} is at completed step "
            f"{checkpoint['completed_step']}, expected {expected_completed_step}. The fork "
            "must be taken at exactly the declared switch step."
        )
    if "semantic_state" not in checkpoint:
        raise ForkIdentityError(
            f"fork checkpoint {checkpoint_path} carries no semantic_state; the semantic "
            "logits would be silently re-initialized by a continuation"
        )
    digests = fork_state_digests(checkpoint)
    if digests["num_gaussians"] != digests["num_semantic_logits"]:
        raise ForkIdentityError(
            f"fork checkpoint population mismatch: {digests['num_gaussians']} Gaussians vs "
            f"{digests['num_semantic_logits']} semantic logits"
        )
    return {
        "fork_checkpoint": str(checkpoint_path),
        "fork_checkpoint_sha256": file_digest(checkpoint_path),
        "digests": digests,
    }


def verify_fork(checkpoint_path, sealed: dict) -> dict:
    """Re-verify a continuation's starting state against the sealed fork.

    Both continuations load the same path, so the file digest alone would suffice; the
    per-component comparison is kept because it makes a failure diagnosable and because
    it is the evidence section 7 asks to be recorded.
    """
    actual_file = file_digest(checkpoint_path)
    if actual_file != sealed["fork_checkpoint_sha256"]:
        raise ForkIdentityError(
            f"fork checkpoint bytes changed: {actual_file} != {sealed['fork_checkpoint_sha256']}"
        )
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    actual = fork_state_digests(checkpoint)
    differing = []
    for group in ("component", "physical", "semantic"):
        for key, expected in sealed["digests"][group].items():
            if actual[group].get(key) != expected:
                differing.append(f"{group}.{key}")
    if differing:
        raise ForkIdentityError(
            "the continuation's starting state differs from the sealed fork in: "
            + ", ".join(sorted(differing))
        )
    return {"fork_checkpoint_sha256": actual_file, "verified": True,
            "completed_step": actual["completed_step"],
            "num_gaussians": actual["num_gaussians"]}


def intended_frame_sequence(sampler_state: dict, frame_ids, seed: int, steps: int) -> list:
    """The frame ids a continuation WILL draw, replayed from the frozen FrameSampler.

    Both continuations restore the same sampler state and consume the same number of
    steps, so their intended sequences must be equal. Computed rather than asserted, so
    the runner can compare the two arms' realized sequences against it -- section 7's
    "verify equality of the intended sequence".
    """
    from icshm.training.trainer import FrameSampler

    sampler = FrameSampler(list(frame_ids), seed=seed)
    sampler.load_state_dict(sampler_state)
    return [sampler.next() for _ in range(steps)]
