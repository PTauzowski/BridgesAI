#!/usr/bin/env python
r"""Score a reconstruction on DTU: accuracy, completeness and their mean in mm (Table 14). CPU only.

    # a mesh in the normalised frame of the 2DGS data: cut it with the object masks of the scan first
    python scripts/dtu_evaluate.py --input fuse_post.ply --scan 24 --mode mesh --cull-with <2DGS DTU data>/scan24 \
        --output result.json
    # a point cloud or mesh that is already in DTU millimetres
    python scripts/dtu_evaluate.py --input recon.ply --scan 24 --mode mesh --output result.json

--obs-mask-dir and --stl-dir point to the official data (SampleSet/MVS Data/ObsMask and Points/stl).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from icshm.baselines import dtu_eval  # noqa: E402

DEFAULT_OBS = REPO / "data_external" / "DTU" / "SampleSet" / "MVS Data" / "ObsMask"
DEFAULT_STL = REPO / "data_external" / "DTU" / "Points" / "stl"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="PLY mesh or point cloud")
    parser.add_argument("--scan", required=True, type=int)
    parser.add_argument("--mode", choices=["mesh", "pcd"], default="mesh")
    parser.add_argument("--obs-mask-dir", type=Path, default=DEFAULT_OBS)
    parser.add_argument("--stl-dir", type=Path, default=DEFAULT_STL)
    parser.add_argument("--cull-with", type=Path, default=None,
                        help="2DGS scan folder with cameras.npz and mask/; the input is in its normalized frame")
    parser.add_argument("--culled-output", type=Path, default=None, help="where to save the culled mesh (mm)")
    parser.add_argument("--density", type=float, default=0.2)
    parser.add_argument("--patch", type=float, default=60.0)
    parser.add_argument("--max-dist", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--distances-output", type=Path, default=None,
                        help="also save per-point distances (.npz) for error-map figures")
    parser.add_argument("--output", type=Path, default=None, help="JSON result path")
    args = parser.parse_args(argv)

    started = time.time()
    reference = dtu_eval.DtuReference.locate(args.scan, args.obs_mask_dir, args.stl_dir)
    vertices, faces = dtu_eval.read_ply(args.input)
    culled = None
    if args.cull_with is not None:
        if faces is None:
            parser.error("--cull-with needs a mesh with faces")
        masks = dtu_eval.load_masks(args.cull_with / "mask")
        projections, scale_mat = dtu_eval.load_dtu_cameras(args.cull_with / "cameras.npz", len(masks))
        vertices, faces = dtu_eval.cull_mesh_with_masks(vertices, faces, projections, masks, scale_mat)
        culled = {"vertices": int(len(vertices)), "faces": int(len(faces)), "views": len(masks)}
        if args.culled_output is not None:
            dtu_eval.write_ply_mesh(args.culled_output, vertices, faces)

    kwargs = dict(density=args.density, patch=args.patch, max_dist=args.max_dist, seed=args.seed,
                  distances_out=args.distances_output)
    if args.mode == "mesh":
        if faces is None:
            parser.error("--mode mesh needs faces; use --mode pcd for point clouds")
        result = dtu_eval.evaluate_mesh(vertices, faces, reference, **kwargs)
    else:
        result = dtu_eval.evaluate_points(vertices, reference, **kwargs)
        result["mode"] = "pcd"
    result["input"] = str(args.input)
    result["culling"] = culled
    result["seconds"] = round(time.time() - started, 1)

    text = json.dumps(result, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
