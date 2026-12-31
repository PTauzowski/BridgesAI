#!/usr/bin/env python
"""nerfacto on DTU with the same 2DGS mesh protocol as our own model (scripts/dtu_train.py).

Shows whether weak DTU geometry is specific to our splatting model or common to methods trained
through the rendering loss. Same input, same fusion, same evaluator as our DTU arm:

    prepare   2DGS DTU scan -> Nerfstudio dataset. Images go through icshm's DTU loader
              (``-r 2``, bicubic per channel, the RGB channels as our trainer sees them), and the
              cameras keep the 2DGS normalized frame (object in the unit sphere). Each view keeps
              its own K. Every view trains.
    (train)   ns-train icshm-nerfacto --data <prepared> ... (authors' nerfacto defaults; the
              ICSHM dataparser keeps the frame)
    fuse      Render expected depth for every training view and convert ray distance to z depth.
              Zero it where alpha < 0.5, run the same TSDF (voxel 0.004, sdf_trunc 0.016,
              depth_trunc 3.0, largest cluster) as our arm, and write fuse_post.ply in the 2DGS
              frame. Then score it with scripts/dtu_evaluate.py --cull-with <scan>.

Runs in the Nerfstudio venv (.venv_ns), which also sees .venv_prod's packages, so icshm's DTU
loader, TSDF and PLY writer are reused rather than re-implemented.

    python baselines/nerfstudio/dtu_nerfacto.py prepare --scan-dir ~/Data/DTU/DTU/scan24 --output-dir <d>
    ns-train icshm-nerfacto --data <d> --output-dir <runs> --experiment-name dtu --timestamp scan24_s29 --machine.seed 29
    python baselines/nerfstudio/dtu_nerfacto.py fuse --load-config <runs>/dtu/icshm-nerfacto/scan24_s29/config.yml \
        --scan-dir ~/Data/DTU/DTU/scan24 --output-dir <out>
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0])


def c2w_opengl(world_to_camera: np.ndarray) -> np.ndarray:
    return np.linalg.inv(np.asarray(world_to_camera, dtype=np.float64)) @ OPENCV_TO_OPENGL


def prepare(scan_dir: Path, output_dir: Path, resolution: int = 2) -> dict:
    from PIL import Image
    from icshm.baselines import dtu_adapter

    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"output directory is not empty: {output_dir}")
    (output_dir / "images").mkdir(parents=True)
    scan = dtu_adapter.load_dtu_scan(scan_dir, resolution=resolution)
    frames = []
    for fid, cam in scan.cameras.items():
        rgb = (scan.rgb[fid].clamp(0, 1).permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
        name = f"images/{fid:04d}.png"
        Image.fromarray(rgb, mode="RGB").save(output_dir / name)
        K = cam.K_raw.numpy()
        frames.append({"file_path": name, "frame_id": int(fid), "w": int(cam.width), "h": int(cam.height),
                       "fl_x": float(K[0, 0]), "fl_y": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2]),
                       "camera_model": "OPENCV", "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
                       "transform_matrix": c2w_opengl(cam.world_to_camera_raw.numpy()).tolist()})
    names = [f["file_path"] for f in frames]
    meta = {"frames": frames, "train_filenames": names, "val_filenames": names, "test_filenames": names}
    (output_dir / "transforms.json").write_text(json.dumps(meta, indent=2) + "\n")
    record = {"scan_dir": str(scan_dir), "resolution": resolution, "views": len(frames),
              "train_size": [frames[0]["w"], frames[0]["h"]], "source_size": list(scan.source_size),
              "frame": "2DGS normalized (object in the unit sphere), kept unchanged by the ICSHM dataparser",
              "images": "RGB channels as icshm.baselines.dtu_adapter loads them (same input as our DTU arm)"}
    (output_dir / "dtu_prepare_record.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def ray_to_z_factor(K: np.ndarray, width: int, height: int) -> np.ndarray:
    """[H, W] factor turning Nerfstudio's distance along a unit ray into camera z depth.

    Nerfstudio casts rays through pixel centres (u + 0.5, v + 0.5) with unit-norm directions."""
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    x, y = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
    return 1.0 / np.sqrt(x * x + y * y + 1.0)


def fuse(load_config: Path, scan_dir: Path, output_dir: Path, resolution: int = 2, voxel_size: float = 0.004,
         sdf_trunc: float = 0.016, depth_trunc: float = 3.0, num_cluster: int = 1, tsdf: str = "auto") -> dict:
    import torch
    from icshm.baselines import dtu_adapter, dtu_eval
    from nerfstudio.utils.eval_utils import eval_setup
    from render_eval import build_camera, to_nerfstudio_c2w

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    config, pipeline, checkpoint, step = eval_setup(Path(load_config), test_mode="inference")
    pipeline.eval()
    dpo = pipeline.datamanager.train_dataparser_outputs
    transform = dpo.dataparser_transform.cpu().numpy().astype(np.float64)
    scale = float(dpo.dataparser_scale)
    scan = dtu_adapter.load_dtu_scan(scan_dir, resolution=resolution)
    backend = dtu_adapter.tsdf_backend(tsdf)
    render_s = []

    def views():
        for fid, cam in scan.cameras.items():
            K = cam.K_raw.numpy().astype(np.float64)
            frame = {"fl_x": K[0, 0], "fl_y": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "w": cam.width, "h": cam.height}
            c2w = to_nerfstudio_c2w(c2w_opengl(cam.world_to_camera_raw.numpy()), transform, scale)
            t0 = time.time()
            with torch.no_grad():
                out = pipeline.model.get_outputs_for_camera(build_camera(frame, c2w).to(pipeline.device))
            render_s.append(time.time() - t0)
            dist = out["expected_depth"][..., 0].float().cpu().numpy() / scale  # back to the 2DGS frame
            depth = dist * ray_to_z_factor(K, cam.width, cam.height)
            depth[scan.alpha[fid].numpy() < 0.5] = 0.0
            rgb = out["rgb"].float().clamp(0, 1).cpu().numpy()
            yield rgb, depth.astype(np.float32), K, cam.world_to_camera_raw.numpy()

    run = dtu_adapter.fuse_open3d if backend == "open3d" else dtu_adapter.fuse_torch
    kwargs = {} if backend == "open3d" else {"device": str(pipeline.device)}
    vertices, faces = run(views(), voxel_size, sdf_trunc, depth_trunc, num_cluster, **kwargs)
    dtu_eval.write_ply_mesh(output_dir / "fuse_post.ply", vertices, faces)
    record = {"method": config.method_name, "seed": int(config.machine.seed), "load_config": str(load_config),
              "checkpoint": str(checkpoint), "step": int(step), "scan_dir": str(scan_dir),
              "scan": dtu_eval.scan_id_from_name(Path(scan_dir).name),
              "mesh": {"tsdf_backend": backend, "voxel_size": voxel_size, "sdf_trunc": sdf_trunc,
                       "depth_trunc": depth_trunc, "num_cluster": num_cluster,
                       "depth": "nerfacto expected depth, ray distance -> z", "mask_background": True,
                       "vertices": int(len(vertices)), "faces": int(len(faces))},
              "dataparser_transform": transform.tolist(), "dataparser_scale": scale,
              "mean_view_render_s": float(np.mean(render_s)) if render_s else None,
              "fuse_seconds": round(time.time() - started, 1)}
    (output_dir / "dtu_record.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--scan-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--resolution", type=int, default=2)
    f = sub.add_parser("fuse")
    f.add_argument("--load-config", type=Path, required=True)
    f.add_argument("--scan-dir", type=Path, required=True)
    f.add_argument("--output-dir", type=Path, required=True)
    f.add_argument("--resolution", type=int, default=2)
    f.add_argument("--tsdf-backend", choices=["auto", "open3d", "torch"], default="auto")
    a = parser.parse_args()
    if a.cmd == "prepare":
        print(json.dumps(prepare(a.scan_dir, a.output_dir, a.resolution), indent=2))
    else:
        rec = fuse(a.load_config, a.scan_dir, a.output_dir, a.resolution, tsdf=a.tsdf_backend)
        print(json.dumps(rec["mesh"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
