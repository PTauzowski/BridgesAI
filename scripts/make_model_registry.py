#!/usr/bin/env python
r"""Write the model list that scripts/contribution_analysis.py reads (Section 4.6.3). CPU only.

    python scripts/make_model_registry.py --rgb-checkpoint <step_30000.pt> --semantic-checkpoint <step_30000.pt> \
        --seed 29 --coordinate-identity <file of make_identity_record.py> --output <model_registry.yaml>

The analysis code (icshm.gui.registry) takes the two checkpoints of the two-model system from a YAML file, with their
SHA-256 digests, configs and cameras. The keys are fixed in that code: B_global = RGB model, C0 = joint model.
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_identity_record import sha256_file  # noqa: E402
from paths import REPO, SPLIT, arm_config, train_config  # noqa: E402


def entry(name, checkpoint, seed, arm):
    checkpoint = checkpoint.resolve()
    return {"display_name": f"{name}, seed {seed}", "role": name, "kind": "semantic" if arm else "rgb_only",
            "source_work_package": "this repository", "seed": seed, "step": 30000, "checkpoint": str(checkpoint),
            "sha256": sha256_file(checkpoint), "sealed_record": {"manifest": str(checkpoint.parent / "SHA256SUMS"),
                                                                 "entry": checkpoint.name},
            "arm_config": str(arm) if arm else None, "has_rgb": True, "has_semantics": bool(arm)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rgb-checkpoint", type=Path, required=True)
    ap.add_argument("--semantic-checkpoint", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=29)
    ap.add_argument("--coordinate-identity", type=Path, required=True)
    ap.add_argument("--split-path", type=Path, default=REPO / SPLIT)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    registry = {
        "train_config": str(train_config(a.seed)),
        "active_submission": {"label": "two-model system", "rgb": "B_global", "semantic": "C0",
                              "coordinate_identity": str(a.coordinate_identity.resolve()),
                              "freeze_document": "none", "rollback": "none"},
        "models": {"B_global": entry("RGB model", a.rgb_checkpoint, a.seed, None),
                   "C0": entry("joint model", a.semantic_checkpoint, a.seed, arm_config(f"joint_s{a.seed}"))},
        "cameras": {"released_colmap_dir": str(REPO / "Dataset/camera_parameters"), "split": str(a.split_path.resolve()),
                    "split_manifest_sha256": json.loads(a.split_path.read_text())["dataset_manifest_sha256"]},
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(yaml.safe_dump(registry, sort_keys=False))
    print(f"written {a.output}")


if __name__ == "__main__":
    main()
