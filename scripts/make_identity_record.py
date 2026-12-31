#!/usr/bin/env python
r"""Record that the two checkpoints of the two-model system share one scene frame (Section 3.9). CPU only.

    python scripts/make_identity_record.py --rgb-checkpoint <step_30000.pt> --semantic-checkpoint <step_30000.pt> \
        --normalization-sidecar scene_normalization.json --output <identity.json>

The RGB model and the joint model can be rendered with one camera only if both were trained in the same normalised
scene. Every checkpoint stores the digests of the data set, the split and the training config; the scene normalisation
follows from the released cameras, which are part of the data set digest. This script checks that the digests of the two
checkpoints agree, that both are complete (step 30,000), and that only the joint model holds class scores. It then
writes the file that scripts/export_two_model_system.py requires. Without agreement nothing is written.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

SHARED = ("dataset_manifest_sha256", "split_sha256", "train_config_sha256")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def summary(path):
    import torch
    c = torch.load(path, map_location="cpu", weights_only=False)
    return {"path": str(path), "sha256": sha256_file(path), "completed_step": c.get("completed_step"),
            "num_gaussians": int(c["model_state"]["means"].shape[0]), "has_class_scores": "semantic_state" in c,
            "hashes": {k: (c.get("hashes") or {}).get(k) for k in SHARED}}


def compare(rgb, semantic):
    """List of reasons why the two checkpoints may not be rendered with one camera; empty when they may."""
    bad = [f"{k} differs: {rgb['hashes'][k]} / {semantic['hashes'][k]}" for k in SHARED
           if not rgb["hashes"][k] or rgb["hashes"][k] != semantic["hashes"][k]]
    bad += [f"{n}: step {m['completed_step']}, expected 30000" for n, m in (("rgb", rgb), ("semantic", semantic))
            if m["completed_step"] != 30000]
    if rgb["has_class_scores"]:
        bad.append("the RGB checkpoint holds class scores")
    if not semantic["has_class_scores"]:
        bad.append("the joint checkpoint holds no class scores")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rgb-checkpoint", type=Path, required=True)
    ap.add_argument("--semantic-checkpoint", type=Path, required=True)
    ap.add_argument("--normalization-sidecar", type=Path, required=True, help="written by runners/00_prepare_bridge_data.sh")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    rgb, semantic = summary(a.rgb_checkpoint), summary(a.semantic_checkpoint)
    bad = compare(rgb, semantic)
    if bad:
        print("NOT COMPATIBLE:\n  " + "\n  ".join(bad), file=sys.stderr)
        return 1
    norm = json.loads(a.normalization_sidecar.read_text())
    record = {"verdict": "IDENTICAL_AND_COMPATIBLE", "supports": {"rgb": rgb, "semantic": semantic},
              "scene_normalization": {"center": norm["center"], "scale": norm["scale"]}}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(record, indent=1) + "\n")
    print(f"compatible -> {a.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
