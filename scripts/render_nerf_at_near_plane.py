#!/usr/bin/env python
r"""Render a trained nerfacto or Semantic-NeRF with a chosen lower bound of the ray (Section 3.10).

    <nerfstudio python> scripts/render_nerf_at_near_plane.py --render-eval baselines/nerfstudio/render_eval.py \
        --near-plane 0.2 --axial --load-config <run>/config.yml --eval-cameras $EXPORT/eval_cameras.json \
        --output-dir <out>/renders

baselines/nerfstudio/render_eval.py is loaded as a module and renders unchanged; only the collider of the model is
changed after loading. Nerfacto trains with a bound of 0.05, but its collider sets the bound to 0 at inference.
  --near-plane default   the collider as loaded (bound 0)
  --near-plane 0.2       constant distance along the ray
  --near-plane 0.2 --axial
                         bound 0.2 / d_z for every ray, where d_z is the component of its unit direction along the
                         viewing axis. This removes exactly the points with a view depth up to 0.2, the same plane as
                         the near plane of the Gaussian renderer.
The scene keeps the frame of the export (checked), so the values are in the same units as for our models.
render_record.json stores the collider before and after the change and the range of 1 / d_z.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("render_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--render-eval", type=Path, required=True)
    parser.add_argument("--near-plane", required=True, help="a float, or 'default'")
    parser.add_argument("--load-config", type=Path, required=True)
    parser.add_argument("--eval-cameras", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--axial", action="store_true", help="per-ray near = value / d_z (planar view-depth bound)")
    args = parser.parse_args()
    near = None if args.near_plane == "default" else float(args.near_plane)
    if near is not None and not 0.0 <= near < 10.0:
        parser.error("--near-plane must be in [0, 10) or 'default'")

    from nerfstudio.utils.eval_utils import eval_setup

    module = load_module(args.render_eval)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config, pipeline, checkpoint_path, step = eval_setup(args.load_config, test_mode="inference")
    pipeline.eval()
    dpo = pipeline.datamanager.train_dataparser_outputs
    transform = dpo.dataparser_transform.cpu().numpy()
    if np.abs(transform - np.eye(4)[:3]).max() > 1e-6 or float(dpo.dataparser_scale) != 1.0:
        raise SystemExit("BLOCKER: the dataparser changed the frame; the near plane would not be in export units")
    collider = pipeline.model.collider
    before = {"type": type(collider).__name__, "near_plane": float(collider.near_plane),
              "reset_near_plane": bool(getattr(collider, "reset_near_plane", False)),
              "config_near_plane": float(pipeline.model.config.near_plane)}
    if near is not None:
        collider.near_plane = near
        collider.reset_near_plane = False
    axial = {"calls": 0, "inv_dz_min": None, "inv_dz_max": None}
    if args.axial:
        import torch
        if near is None:
            parser.error("--axial needs a numeric --near-plane")
        current = {}
        real_get = pipeline.model.get_outputs_for_camera

        def get_outputs_for_camera(camera, *a, **k):
            current["forward"] = -camera.camera_to_worlds[0, :3, 2].to(torch.float32)
            return real_get(camera, *a, **k)
        pipeline.model.get_outputs_for_camera = get_outputs_for_camera
        real_set = collider.set_nears_and_fars

        def set_nears_and_fars(ray_bundle):
            ray_bundle = real_set(ray_bundle)
            dirs = ray_bundle.directions
            dz = (dirs / dirs.norm(dim=-1, keepdim=True)) @ current["forward"].to(dirs.device)
            inv = 1.0 / dz.clamp_min(1e-6)
            ray_bundle.nears = (near * inv)[..., None].to(ray_bundle.nears.dtype)
            axial["calls"] += 1
            lo, hi = float(inv.min()), float(inv.max())
            axial["inv_dz_min"] = lo if axial["inv_dz_min"] is None else min(axial["inv_dz_min"], lo)
            axial["inv_dz_max"] = hi if axial["inv_dz_max"] is None else max(axial["inv_dz_max"], hi)
            return ray_bundle
        collider.set_nears_and_fars = set_nears_and_fars
    after = {"near_plane": float(collider.near_plane), "reset_near_plane": bool(getattr(collider, "reset_near_plane", False)),
             "axial": bool(args.axial)}
    record = module.render_all(pipeline, module.eval_frames(args.eval_cameras), args.output_dir, pipeline.device)
    record.update({"load_config": str(args.load_config), "checkpoint": str(checkpoint_path), "step": int(step),
                   "method_name": config.method_name, "seed": int(config.machine.seed),
                   "diag_near": {"requested": args.near_plane, "collider_before": before, "collider_after": after,
                                 "effective_inference_near": after["near_plane"] if not after["reset_near_plane"] else 0.0,
                                 "axial_per_ray": axial,
                                 "render_eval": str(args.render_eval),
                                 "render_eval_sha256": hashlib.sha256(args.render_eval.read_bytes()).hexdigest(),
                                 "diag_ns_render_near_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}})
    (args.output_dir / "render_record.json").write_text(json.dumps(record, indent=2) + "\n")
    if args.axial and axial["calls"] == 0:
        raise SystemExit("BLOCKER: --axial set but the collider wrapper was never called")
    print(f"rendered {record['num_views']} views ({record['mean_view_time_s']:.3f} s/view), collider {before} -> {after}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
