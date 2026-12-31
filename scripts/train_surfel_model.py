#!/usr/bin/env python
"""The plain and the RGB model with flat Gaussians (surfels, as in 2D Gaussian Splatting) on the bridge (Section 4.1).

    # every argument after `--` goes to scripts/train_rgb_model.py unchanged
    python scripts/train_surfel_model.py train -- --arm-config configs/train/project_rgb_pr4g_b_global_seed29.yaml ...
    # every argument after `--` goes to scripts/evaluate_images.py unchanged
    python scripts/train_surfel_model.py evaluate -- --checkpoint <run>/checkpoints/step_30000.pt ...

Both scripts are loaded as modules and run unchanged; only the training loop and the renderer are replaced by the surfel
versions (icshm.training.surface_trainer, icshm.training.surface). The surface settings are recorded in the hashes of
the run and in surface_provenance.json. The evaluation refuses a checkpoint without surface_config.json next to it.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from icshm.training.surface import SurfaceConfig, SurfaceRegularizer, rasterize_surfels  # noqa: E402
from icshm.training.surface_trainer import checkpoint_surface_config, train_surface  # noqa: E402

SURFACE_MODULES = ("src/icshm/training/surface.py", "src/icshm/training/surface_trainer.py",
                   "scripts/train_surfel_model.py")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_script(name: str):
    path = REPO / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def surface_hashes(config: SurfaceConfig) -> dict:
    return {"surface_config": config.as_record(),
            **{f"surface_{Path(p).stem}_sha256": _sha256(REPO / p) for p in SURFACE_MODULES}}


def patch_training(module, config: SurfaceConfig):
    """Point the frozen trainer script's `train`/`resume` at `train_surface`."""
    surface = SurfaceRegularizer(config)
    extra = surface_hashes(config)

    def _train(cfg, model, cameras, frame_ids, get_frame_sample, run_dir, *, hashes=None, **kwargs):
        if hashes is not None:
            hashes.update(extra)  # the same dict the frozen script later writes into metadata.json
        Path(run_dir, "surface_provenance.json").write_text(json.dumps(extra, indent=2, sort_keys=True) + "\n")
        return train_surface(cfg, model, cameras, frame_ids, get_frame_sample, run_dir, hashes=hashes,
                             surface=surface, **kwargs)

    def _resume(checkpoint_path, cfg, model, cameras, frame_ids, get_frame_sample, **kwargs):
        return _train(cfg, model, cameras, frame_ids, get_frame_sample, resume_from=checkpoint_path, **kwargs)

    module.train, module.resume = _train, _resume
    return module


def surfel_render(model, camera, backend_cfg, sh_degree_active, depth_mode="median", **_):
    """Stand-in for icshm.model.render.render with the same `.rgb [3,H,W]` / `.alpha [H,W]` fields."""
    out = rasterize_surfels(model, camera, backend_cfg, sh_degree_active, distloss=False, depth_mode=depth_mode)
    return SimpleNamespace(rgb=out.rgb, alpha=out.alpha, backend_info=out.backend_info)


def patch_evaluation(module, checkpoint_path: Path):
    record = checkpoint_surface_config(checkpoint_path)
    if record is None:
        raise SystemExit(f"BLOCKER: {checkpoint_path} has no surface_config.json next to it; "
                         "use scripts/evaluate_images.py for 3DGS checkpoints")
    module.render_checkpoint = functools.partial(surfel_render, depth_mode=record["depth_mode"])
    return module


def _split(argv):
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1:]
    return argv, []


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("train", "evaluate"):
        print(__doc__)
        return 2
    command, rest = argv[0], argv[1:]
    own, forwarded = _split(rest)
    parser = argparse.ArgumentParser(prog=f"train_surfel_model.py {command}")
    if command == "train":
        parser.add_argument("--distortion-weight", type=float, default=SurfaceConfig.distortion_weight)
        parser.add_argument("--distortion-from-step", type=int, default=SurfaceConfig.distortion_from_step)
        parser.add_argument("--normal-weight", type=float, default=SurfaceConfig.normal_weight)
        parser.add_argument("--normal-from-step", type=int, default=SurfaceConfig.normal_from_step)
    args = parser.parse_args(own)

    if command == "train":
        config = SurfaceConfig(distortion_weight=args.distortion_weight, distortion_from_step=args.distortion_from_step,
                               normal_weight=args.normal_weight, normal_from_step=args.normal_from_step)
        module = patch_training(load_script("train_rgb_model.py"), config)
    else:
        if "--checkpoint" not in forwarded:
            parser.error("pass the evaluator's --checkpoint after --")
        checkpoint = Path(forwarded[forwarded.index("--checkpoint") + 1])
        module = patch_evaluation(load_script("evaluate_images.py"), checkpoint)
    sys.argv = [str(REPO / "scripts" / ("train_rgb_model.py" if command == "train"
                                        else "evaluate_images.py")), *forwarded]
    return int(module.main() or 0)


if __name__ == "__main__":
    sys.exit(main())
