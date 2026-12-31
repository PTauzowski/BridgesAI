#!/usr/bin/env python
r"""Run an evaluation or export script with only the near plane of the renderer changed (Sections 3.6 and 4.1).

    python scripts/evaluate_at_near_plane.py --near-plane 0.2 [--script evaluate_images.py] [--surface] \
        -- <the script's own arguments, unchanged>

Scripts: evaluate_images.py (default), evaluate_labels.py, export_joint_model.py, export_two_model_system.py.

Our training configs use gsplat's default near plane of 0.01; the original 3D Gaussian splatting code (and Gaussian
Grouping) skips Gaussians closer than 0.2 along the optical axis. The near plane is a rendering setting, so every
model is trained once and evaluated at several planes.

--mode gsplat (default): `gsplat.rasterization` and `gsplat.rasterization_2dgs` are wrapped so that every call gets
    `near_plane=<value>`. Images, labels and surfels all go through these two functions.
--mode render: only for evaluate_images.py; replaces the near plane in its render call instead (same result).
--surface: for checkpoints of scripts/train_surfel_model.py.

The script's own records still show the near plane of the config. The value actually used, the number of render calls
and the values that were replaced are written to `<output-dir>.diag_near.json`. The wrapper returns 3 if the script
succeeded but no render went through it.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

SCRIPTS = ("evaluate_images.py", "evaluate_labels.py", "export_joint_model.py", "export_two_model_system.py")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_script(name: str):
    path = REPO / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(path.stem, module)
    spec.loader.exec_module(module)
    return module


def patch_gsplat(near_plane: float) -> dict:
    """Wrap gsplat's rasterizers; returns a live record."""
    import gsplat
    seen = {"calls": 0, "replaced_near_planes": []}

    def wrap(real):
        def rasterize(*args, **kwargs):
            seen["calls"] += 1
            old = kwargs.get("near_plane", "default")
            if old not in seen["replaced_near_planes"]:
                seen["replaced_near_planes"].append(old)
            kwargs["near_plane"] = float(near_plane)
            return real(*args, **kwargs)
        rasterize._diag_real = real
        return rasterize

    for name in ("rasterization", "rasterization_2dgs"):
        real = getattr(gsplat, name, None)
        if real is None:
            continue
        real = getattr(real, "_diag_real", real)
        setattr(gsplat, name, wrap(real))
        try:
            import gsplat.rendering as rendering
            if getattr(rendering, name, None) is not None:
                setattr(rendering, name, getattr(gsplat, name))
        except ImportError:
            pass
    return seen


def patch_near_plane(module, near_plane: float) -> dict:
    """--mode render: wrap evaluate_images's render_checkpoint only."""
    frozen = module.render_checkpoint
    seen = {"calls": 0, "replaced_near_planes": []}

    def render_checkpoint(model, camera, backend_cfg, *args, **kwargs):
        seen["calls"] += 1
        if backend_cfg.near_plane not in seen["replaced_near_planes"]:
            seen["replaced_near_planes"].append(backend_cfg.near_plane)
        return frozen(model, camera, dataclasses.replace(backend_cfg, near_plane=float(near_plane)), *args, **kwargs)

    module.render_checkpoint = render_checkpoint
    return seen


def _split(argv):
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1:]
    return argv, []


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    own, forwarded = _split(argv)
    parser = argparse.ArgumentParser(prog="evaluate_at_near_plane.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--near-plane", type=float, required=True)
    parser.add_argument("--script", default="evaluate_images.py", choices=SCRIPTS)
    parser.add_argument("--mode", default="gsplat", choices=("gsplat", "render"))
    parser.add_argument("--surface", action="store_true", help="surfel checkpoint (scripts/train_surfel_model.py)")
    args = parser.parse_args(own)
    if not 0.0 < args.near_plane < 10.0:
        parser.error("--near-plane must be in (0, 10) (normalised scene units)")
    if "--output-dir" not in forwarded:
        parser.error("pass the entry point's --output-dir after --")
    if args.mode == "render" and (args.script != "evaluate_images.py" or args.surface):
        parser.error("--mode render only applies to evaluate_images.py with a 3DGS checkpoint")
    if args.surface and args.script != "evaluate_images.py":
        parser.error("--surface only applies to evaluate_images.py")
    out = Path(forwarded[forwarded.index("--output-dir") + 1])

    seen = patch_gsplat(args.near_plane) if args.mode == "gsplat" else None
    module = load_script(args.script)
    if args.surface:
        if "--checkpoint" not in forwarded:
            parser.error("--surface needs the evaluator's --checkpoint after --")
        train_surfel_model = load_script("train_surfel_model.py")
        train_surfel_model.patch_evaluation(module, Path(forwarded[forwarded.index("--checkpoint") + 1]))
    if args.mode == "render":
        seen = patch_near_plane(module, args.near_plane)
    sys.argv = [str(REPO / "scripts" / args.script), *forwarded]
    try:
        rc = module.main()
    except SystemExit as exc:  # some entry points exit instead of returning
        rc = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    rc = int(rc or 0)
    record = {"near_plane_used": args.near_plane, "mode": args.mode, "script": args.script, "surface": args.surface,
              "rasterization_calls_through_wrapper": seen["calls"],
              "near_plane_values_replaced": seen["replaced_near_planes"], "entry_point_rc": rc,
              "entry_point_args": forwarded,
              "note": "configs and the entry point's own records show the frozen near_plane; only the render "
                      "near_plane differed",
              "wrapper_sha256": _sha256(Path(__file__)),
              "entry_point_sha256": _sha256(REPO / "scripts" / args.script)}
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out) + ".diag_near.json").write_text(json.dumps(record, indent=2) + "\n")
    if rc == 0 and seen["calls"] == 0:
        print("BLOCKER: no render went through the near-plane wrapper", file=sys.stderr)
        return 3
    return rc


if __name__ == "__main__":
    sys.exit(main())
