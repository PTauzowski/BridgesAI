#!/usr/bin/env python
"""Render the held-out cameras of the baseline export with a trained Gaussian Grouping model.

    python baselines/gaussian_grouping/render_eval.py --gg-root $GG_ROOT \
        --model-dir <run>/model --eval-cameras <export>/eval_cameras.json --output-dir <renders>

Writes rgb/<frame_id>.png, semantic/<frame_id>.png (argmax of GG's 1x1-conv classifier over the
rendered 16-d identity map, raw class ids, single channel) and render_record.json with the per-view
render time and peak VRAM, as baselines/nerfstudio/render_eval.py does. Cameras come straight from
eval_cameras.json (OpenGL camera-to-world in the export frame, which is GG's training frame since the
scene's sparse/0 is the export's), at their exported K and size. The 3DGS rasteriser assumes the
principal point at the image centre; this is checked for every camera. Background black, as in GG
training (white_background False). Pack with scripts/make_package.py.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

FLIP_YZ = np.diag([1.0, -1.0, -1.0, 1.0])


def eval_frames(eval_cameras_path: Path) -> list:
    data = json.loads(Path(eval_cameras_path).read_text())
    frames = [dict(f, subset=s) for s, rows in data["subsets"].items() for f in rows]
    return sorted(frames, key=lambda f: int(f["frame_id"]))


def opengl_c2w_to_gg_rt(c2w_opengl) -> tuple:
    """OpenGL camera-to-world -> (R, T) in GG/3DGS convention: R = (w2c rotation)^T, T = w2c translation."""
    w2c = np.linalg.inv(np.asarray(c2w_opengl, dtype=np.float64) @ FLIP_YZ)
    return w2c[:3, :3].T, w2c[:3, 3]


def check_centred(frame: dict, tol: float = 1e-3) -> None:
    w, h = int(frame["w"]), int(frame["h"])
    if abs(float(frame["cx"]) - w / 2) > tol or abs(float(frame["cy"]) - h / 2) > tol:
        raise ValueError(f"frame {frame['frame_id']}: principal point ({frame['cx']}, {frame['cy']}) is not the "
                         f"image centre ({w / 2}, {h / 2}); the 3DGS rasteriser cannot render it")


def fov(focal: float, pixels: int) -> float:
    return 2 * math.atan(pixels / (2 * focal))  # = GG utils.graphics_utils.focal2fov


class EvalCamera:
    """The fields gaussian_renderer.render reads, built exactly as GG's scene.cameras.Camera builds them."""

    def __init__(self, frame: dict):
        import torch
        from utils.graphics_utils import getProjectionMatrix, getWorld2View2
        check_centred(frame)
        R, T = opengl_c2w_to_gg_rt(frame["transform_matrix"])
        self.image_width, self.image_height = int(frame["w"]), int(frame["h"])
        self.FoVx = fov(float(frame["fl_x"]), self.image_width)
        self.FoVy = fov(float(frame["fl_y"]), self.image_height)
        self.znear, self.zfar = 0.01, 100.0
        self.world_view_transform = torch.tensor(getWorld2View2(R, T)).transpose(0, 1).cuda()
        self.projection_matrix = getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx,
                                                     fovY=self.FoVy).transpose(0, 1).cuda()
        self.full_proj_transform = self.world_view_transform.unsqueeze(0).bmm(
            self.projection_matrix.unsqueeze(0)).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]


def latest_iteration(model_dir: Path) -> int:
    its = [int(p.name.split("_")[-1]) for p in (model_dir / "point_cloud").glob("iteration_*")]
    if not its:
        raise SystemExit(f"no point_cloud/iteration_* in {model_dir}")
    return max(its)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gg-root", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--eval-cameras", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--iteration", type=int, default=-1)
    p.add_argument("--num-classes", type=int, default=5)
    p.add_argument("--seed", type=int, default=None, help="recorded only")
    args = p.parse_args()

    sys.path.insert(0, str(args.gg_root.resolve()))
    import torch
    from PIL import Image
    from gaussian_renderer import render
    from scene.gaussian_model import GaussianModel

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"output directory is not empty: {args.output_dir}")
    (args.output_dir / "rgb").mkdir(parents=True, exist_ok=True)
    (args.output_dir / "semantic").mkdir(exist_ok=True)

    iteration = latest_iteration(args.model_dir) if args.iteration < 0 else args.iteration
    it_dir = args.model_dir / "point_cloud" / f"iteration_{iteration}"
    with torch.no_grad():
        gaussians = GaussianModel(3)
        gaussians.load_ply(str(it_dir / "point_cloud.ply"))
        classifier = torch.nn.Conv2d(gaussians.num_objects, args.num_classes, kernel_size=1).cuda()
        classifier.load_state_dict(torch.load(it_dir / "classifier.pth", map_location="cuda", weights_only=True))
        classifier.eval()
        pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
        background = torch.zeros(3, dtype=torch.float32, device="cuda")

        frames = eval_frames(args.eval_cameras)
        torch.cuda.reset_peak_memory_stats()
        times = {}
        for frame in frames:
            fid = int(frame["frame_id"])
            cam = EvalCamera(frame)
            torch.cuda.synchronize()
            t0 = time.time()
            out = render(cam, gaussians, pipe, background)
            labels = torch.argmax(classifier(out["render_object"]), dim=0)
            torch.cuda.synchronize()
            times[fid] = time.time() - t0
            rgb = (out["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            if rgb.shape != (int(frame["h"]), int(frame["w"]), 3):
                raise RuntimeError(f"frame {fid}: rendered {rgb.shape}, expected {(frame['h'], frame['w'], 3)}")
            Image.fromarray(rgb, mode="RGB").save(args.output_dir / "rgb" / f"{fid}.png")
            Image.fromarray(labels.to(torch.uint8).cpu().numpy(), mode="L").save(
                args.output_dir / "semantic" / f"{fid}.png")

    record = {
        "num_views": len(frames),
        "frame_ids": [int(f["frame_id"]) for f in frames],
        "subsets": {s: [int(f["frame_id"]) for f in frames if f["subset"] == s] for s in sorted({f["subset"] for f in frames})},
        "semantics_rendered": True,
        "per_view_time_s": times,
        "mean_view_time_s": float(np.mean(list(times.values()))),
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
        "model_dir": str(args.model_dir), "iteration": iteration, "num_gaussians": int(gaussians.get_xyz.shape[0]),
        "num_classes": args.num_classes, "background": "black", "seed": args.seed,
        "method_name": "gaussian-grouping",
    }
    (args.output_dir / "render_record.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"rendered {record['num_views']} views ({record['mean_view_time_s']:.3f} s/view) -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
