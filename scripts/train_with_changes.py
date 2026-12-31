#!/usr/bin/env python
"""Training with one change of the densification settings (Sections 3.4, 4.1 and 4.6).

    # every argument after `--` goes to scripts/train_rgb_model.py (or --script train_joint_model.py) unchanged
    python scripts/train_with_changes.py train --restore-opacity-reset -- --arm-config ... --output-dir ...
    python scripts/train_with_changes.py train --refine-stop 10000 -- --arm-config ... --output-dir ...
    python scripts/train_with_changes.py train --render-near-plane 0.2 -- --arm-config ... --output-dir ...
    # print the settings of the changed strategy without training (CPU)
    python scripts/train_with_changes.py print-strategy --restore-opacity-reset --arm-config ...

--restore-opacity-reset. gsplat 1.5.3 never resets the opacities: DefaultStrategy.step_post_backward tests
`step % self.reset_every == 0 & step > 0`, which Python reads as `step % reset_every == (0 & step) > 0` and which is
always false. The option calls gsplat's own reset_opa(value=prune_opa * 2) after step_post_backward when step > 0,
step % reset_every == 0 and step < refine_stop_iter, as the condition intends (steps 3000, 6000, 9000 and 12000).
--refine-stop N ends the densification at step N (default 15000).
--render-near-plane N also trains with this near plane.
--scale2d-stop-iter, --prune-scale2d switch on gsplat's screen-space pruning and splitting (off in the paper).

The training script is loaded as a module and runs unchanged; only `icshm.training.trainer.build_strategy` (or the near
plane of the render call) is replaced. The change is recorded in the hashes of the run and in diag_provenance.json. The
checkpoints are ordinary ones and are scored by scripts/evaluate_images.py.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from icshm.training import trainer as _trainer  # noqa: E402

DIAG_MODULES = ("scripts/train_with_changes.py", "src/icshm/training/trainer.py",
                "scripts/train_rgb_model.py", "scripts/train_joint_model.py")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_script(name: str):
    path = REPO / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def override_record(scale2d_stop_iter: int | None, prune_scale2d: float | None,
                    refine_stop: int | None = None, restore_opacity_reset: bool = False) -> dict:
    return {"restore_opacity_reset": bool(restore_opacity_reset),
            "refine_scale2d_stop_iter": None if scale2d_stop_iter is None else int(scale2d_stop_iter),
            "prune_scale2d": None if prune_scale2d is None else float(prune_scale2d),
            "refine_stop_iter": None if refine_stop is None else int(refine_stop),
            "note": "None = the frozen value (refine_scale2d_stop_iter 0, the config's prune_scale2d / refine_stop)"}


def restore_opacity_reset(strategy):
    """Wrap step_post_backward on this instance with the opacity reset gsplat 1.5.3 intends."""
    from gsplat.strategy.ops import reset_opa
    frozen_post = strategy.step_post_backward
    strategy._diag_resets = []

    def step_post_backward(params, optimizers, state, step, info, *args, **kwargs):
        out = frozen_post(params, optimizers, state, step, info, *args, **kwargs)
        if step > 0 and step % strategy.reset_every == 0 and step < strategy.refine_stop_iter:
            reset_opa(params=params, optimizers=optimizers, state=state, value=strategy.prune_opa * 2.0)
            strategy._diag_resets.append(int(step))
            print(f"[diag] opacity reset at strategy step {step} (value {strategy.prune_opa * 2.0})", flush=True)
        return out

    strategy.step_post_backward = step_post_backward
    return strategy


def patch_build_strategy(scale2d_stop_iter: int | None, prune_scale2d: float | None, refine_stop: int | None = None,
                         opacity_reset: bool = False):
    """Replace icshm.training.trainer.build_strategy (looked up at call time by `train`)."""
    frozen = getattr(_trainer.build_strategy, "_diag_frozen", _trainer.build_strategy)

    def build_strategy(densification_cfg):
        strategy = frozen(densification_cfg)
        if scale2d_stop_iter is not None:
            strategy.refine_scale2d_stop_iter = int(scale2d_stop_iter)
        if refine_stop is not None:
            strategy.refine_stop_iter = int(refine_stop)
        if prune_scale2d is not None:
            strategy.prune_scale2d = float(prune_scale2d)
        if opacity_reset:
            restore_opacity_reset(strategy)
        return strategy

    build_strategy._diag_frozen = frozen
    _trainer.build_strategy = build_strategy
    # icshm.training.semantic_trainer imports build_strategy by name (train_m0 calls it), so patch that
    # binding too; the semantic trainer then gets exactly the same strategy override.
    from icshm.training import semantic_trainer as _semantic_trainer
    if getattr(_semantic_trainer, "build_strategy", None) is not None:
        _semantic_trainer.build_strategy = build_strategy
    return build_strategy


def patch_semantic_training(module, record: dict):
    """train_joint_model.py: add the override to the run's hashes (via train_m0's `hashes`)
    and write diag_provenance.json into the run directory."""
    extra = diag_hashes(record)
    extra["diag_semantic_trainer_module_sha256"] = _sha256(REPO / "src/icshm/training/semantic_trainer.py")
    frozen_train_m0 = module.train_m0

    def train_m0(*args, run_dir=None, hashes=None, **kwargs):
        if hashes is not None:
            hashes.update(extra)
        if run_dir is not None:
            Path(run_dir, "diag_provenance.json").write_text(json.dumps(extra, indent=2, sort_keys=True) + "\n")
        return frozen_train_m0(*args, run_dir=run_dir, hashes=hashes, **kwargs)

    module.train_m0 = train_m0
    return module


def diag_hashes(record: dict) -> dict:
    return {"train_with_changes": record,
            **{f"diag_{Path(p).stem}_sha256": _sha256(REPO / p) for p in DIAG_MODULES}}


def patch_training(module, record: dict):
    """Add the override record to the run's hashes and write diag_provenance.json."""
    extra = diag_hashes(record)
    frozen_train = module.train

    def _train(cfg, model, cameras, frame_ids, get_frame_sample, run_dir, *, hashes=None, **kwargs):
        if hashes is not None:
            hashes.update(extra)  # the same dict the frozen script later writes into metadata.json
        Path(run_dir, "diag_provenance.json").write_text(json.dumps(extra, indent=2, sort_keys=True) + "\n")
        return frozen_train(cfg, model, cameras, frame_ids, get_frame_sample, run_dir=run_dir, hashes=hashes, **kwargs)

    def _resume(checkpoint_path, cfg, model, cameras, frame_ids, get_frame_sample, *, run_dir=None, hashes=None,
                **kwargs):
        if hashes is not None:
            hashes.update(extra)
        if run_dir is not None:
            Path(run_dir, "diag_provenance.json").write_text(json.dumps(extra, indent=2, sort_keys=True) + "\n")
        return module._diag_frozen_resume(checkpoint_path, cfg, model, cameras, frame_ids, get_frame_sample,
                                          run_dir=run_dir, hashes=hashes, **kwargs)

    module._diag_frozen_resume = module.resume
    module.train, module.resume = _train, _resume
    return module


def print_strategy(arm_config: Path) -> dict:
    from icshm.utils.config import Pr4fArmConfig, RgbTrainConfig, load_config, resolve_config
    arm_cfg = resolve_config(load_config(arm_config, Pr4fArmConfig))
    train_cfg = resolve_config(load_config(REPO / arm_cfg.base_train_config, RgbTrainConfig))
    strategy = _trainer.build_strategy(train_cfg.densification)
    fields = ("refine_scale2d_stop_iter", "prune_scale2d", "grow_scale2d", "prune_scale3d", "grow_scale3d",
              "grow_grad2d", "prune_opa", "refine_start_iter", "refine_stop_iter", "refine_every", "reset_every",
              "absgrad", "revised_opacity")
    out = {"arm_config": str(arm_config), "base_train_config": arm_cfg.base_train_config,
           **{f: getattr(strategy, f) for f in fields}}
    print(json.dumps(out, indent=2))
    return out


def _split(argv):
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1:]
    return argv, []


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("train", "print-strategy"):
        print(__doc__)
        return 2
    command, rest = argv[0], argv[1:]
    own, forwarded = _split(rest)
    parser = argparse.ArgumentParser(prog=f"train_with_changes.py {command}")
    parser.add_argument("--scale2d-stop-iter", type=int, default=None,
                        help="gsplat refine_scale2d_stop_iter (frozen value: 0 = off)")
    parser.add_argument("--refine-stop", type=int, default=None,
                        help="override refine_stop_iter (densification window end); default: the config's value")
    parser.add_argument("--script", default="train_rgb_model.py",
                        choices=("train_rgb_model.py", "train_joint_model.py"),
                        help="the frozen training entry point to run (train only)")
    parser.add_argument("--restore-opacity-reset", action="store_true",
                        help="apply gsplat's reset_opa at multiples of reset_every below refine_stop")
    parser.add_argument("--prune-scale2d", type=float, default=None,
                        help="override prune_scale2d (fraction of max(W, H)); default: the config's value")
    parser.add_argument("--render-near-plane", type=float, default=None,
                        help="train with this rasterization near_plane (gsplat.rasterization / rasterization_2dgs "
                             "wrapped as in evaluate_at_near_plane.py); default: the config's backend.near_plane")
    if command == "print-strategy":
        parser.add_argument("--arm-config", type=Path, required=True)
    args = parser.parse_args(own)
    if (args.scale2d_stop_iter is None and args.refine_stop is None and not args.restore_opacity_reset
            and args.render_near_plane is None):
        parser.error("pass --scale2d-stop-iter, --refine-stop, --restore-opacity-reset and/or --render-near-plane "
                     "(with none it is the frozen trainer)")
    if args.render_near_plane is not None and not 0.0 < args.render_near_plane < 10.0:
        parser.error("--render-near-plane must be in (0, 10) (normalised scene units)")
    if args.render_near_plane is not None and command == "print-strategy":
        parser.error("--render-near-plane is a training option")
    if args.scale2d_stop_iter is not None and args.scale2d_stop_iter <= 0:
        parser.error("--scale2d-stop-iter must be > 0 (0 is the frozen value: leave it out)")
    if args.refine_stop is not None and args.refine_stop <= 0:
        parser.error("--refine-stop must be > 0")
    if args.prune_scale2d is not None and args.scale2d_stop_iter is None:
        parser.error("--prune-scale2d has no effect without --scale2d-stop-iter")
    if args.prune_scale2d is not None and not 0.0 < args.prune_scale2d < 1.0:
        parser.error("--prune-scale2d is a fraction of max(W, H), in (0, 1)")

    record = override_record(args.scale2d_stop_iter, args.prune_scale2d, args.refine_stop, args.restore_opacity_reset)
    record["render_near_plane"] = args.render_near_plane
    if args.render_near_plane is not None:
        sys.path.insert(0, str(REPO / "scripts"))
        import evaluate_at_near_plane
        record["render_near_plane_wrap"] = "evaluate_at_near_plane.patch_gsplat (gsplat.rasterization / rasterization_2dgs)"
        record["diag_eval_near_sha256"] = _sha256(REPO / "scripts/evaluate_at_near_plane.py")
        evaluate_at_near_plane.patch_gsplat(args.render_near_plane)
    patch_build_strategy(args.scale2d_stop_iter, args.prune_scale2d, args.refine_stop, args.restore_opacity_reset)
    if command == "print-strategy":
        print_strategy(args.arm_config)
        return 0
    if args.script == "train_joint_model.py":
        module = patch_semantic_training(load_script(args.script), record)
    else:
        module = patch_training(load_script(args.script), record)
    sys.argv = [str(REPO / "scripts" / args.script), *forwarded]
    return int(module.main() or 0)


if __name__ == "__main__":
    sys.exit(main())
