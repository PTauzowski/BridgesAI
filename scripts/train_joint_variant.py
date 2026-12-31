#!/usr/bin/env python
r"""Train (or evaluate) a variant of the joint model: another label weight, or another rule for the label gradient.

    python scripts/train_joint_variant.py [--lambda-final L] [--decouple-after-step S [--routes ...]] -- \
        train_joint_model.py --arm-config configs/train/<config>.yaml ...

The config of the joint model is loaded and checked as it is; afterwards the named fields are replaced in memory:
  --lambda-final L          label weight (0.1 in the paper's joint model; 0.03 and 0.3 in Table 7)
  --decouple-after-step S   after step S the label loss trains only the class scores (S = 10,000, 20,000, 25,000 in
                            Tables 5 and 6)
  --routes P [P ...]        after step S the label gradient still reaches these parameters and no others:
                            "opacity_logits" (opacity only) or "means quats log_scales" (everything but the opacity)
The trainer measures the gradient routes at fixed steps and stops if the label loss reaches a parameter it should not.
The label evaluator needs the same --lambda-final / --decouple-after-step, because it compares the hash of the config
with the one stored in the checkpoint. The replaced values are written to <output-dir>.arm_override.json.
"""
import argparse
import copy
import json
import runpy
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import icshm.utils.config as C  # noqa: E402


def main():
    argv = sys.argv[1:]
    i = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambda-final", type=float, default=None)
    ap.add_argument("--decouple-after-step", type=int, default=None)
    ap.add_argument("--routes", nargs="+", default=None, choices=("means", "quats", "log_scales", "opacity_logits"),
                    help="parameters that still receive the label gradient after --decouple-after-step")
    a = ap.parse_args(argv[:i])
    if a.routes and a.decouple_after_step is None:
        ap.error("--routes needs --decouple-after-step")
    inner = argv[i + 1:]
    frozen_resolve = C.resolve_config

    def resolve_config(cfg, *args, **kwargs):
        out = frozen_resolve(cfg, *args, **kwargs)
        if type(out).__name__ == "Pr5a2ArmConfig":
            out = copy.copy(out)
            sem = copy.copy(out.semantic)
            if a.lambda_final is not None:
                object.__setattr__(sem, "lambda_final", float(a.lambda_final))
            object.__setattr__(out, "semantic", sem)
            if a.decouple_after_step is not None:
                object.__setattr__(out, "decouple_after_step", int(a.decouple_after_step))
        return out

    C.resolve_config = resolve_config
    if "--output-dir" in inner:
        od = Path(inner[inner.index("--output-dir") + 1]); od.parent.mkdir(parents=True, exist_ok=True)
        (od.parent / f"{od.name}.arm_override.json").write_text(json.dumps(
            {"lambda_final": a.lambda_final, "decouple_after_step": a.decouple_after_step,
             "routes_after_the_step": a.routes,
             "frozen": {"lambda_final": 0.1, "decouple_after_step": "None or 10000"}, "entry_point": inner}, indent=1) + "\n")
    sys.argv = [str(REPO / "scripts" / inner[0]), *inner[1:]]
    if a.routes and "train" in inner[0]:
        from icshm.training.semantic_partition import partition_routing
        with partition_routing(a.routes):
            runpy.run_path(sys.argv[0], run_name="__main__")
    else:
        runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
