#!/usr/bin/env python
"""Render the held-out cameras of a baseline export with a trained Nerfstudio model.

    python baselines/nerfstudio/render_eval.py --load-config <run>/config.yml \
        --eval-cameras <export>/eval_cameras.json --output-dir <renders>

Writes rgb/<frame_id>.png, and semantic/<frame_id>.png (argmax class ids, single channel) when the
model renders `semantics`, plus render_record.json with the per-view render time and peak VRAM.
Cameras are read from eval_cameras.json (OpenGL camera-to-world in the export's normalized frame,
pinhole K, export size) and mapped through the dataparser's own stored transform and scale, which
the ICSHM dataparser keeps at identity / 1.0; the record states both. Runs in the Nerfstudio venv
only, with no dependency on the icshm package. Pack with scripts/make_package.py.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def eval_frames(eval_cameras_path: Path) -> list:
    data = json.loads(Path(eval_cameras_path).read_text())
    frames = [dict(f, subset=s) for s, rows in data["subsets"].items() for f in rows]
    return sorted(frames, key=lambda f: int(f["frame_id"]))


def to_nerfstudio_c2w(c2w_opengl: np.ndarray, dataparser_transform: np.ndarray, dataparser_scale: float) -> np.ndarray:
    """Export-frame 4x4 c2w -> the 3x4 c2w the trained model lives in (Nerfstudio's own mapping)."""
    T = np.eye(4)
    T[:3, :4] = dataparser_transform
    out = T @ np.asarray(c2w_opengl, dtype=np.float64)
    out[:3, 3] *= dataparser_scale
    return out[:3, :4]


def build_camera(frame: dict, c2w_3x4: np.ndarray):
    from nerfstudio.cameras.cameras import Cameras, CameraType
    return Cameras(camera_to_worlds=torch.tensor(c2w_3x4, dtype=torch.float32)[None],
                   fx=float(frame["fl_x"]), fy=float(frame["fl_y"]), cx=float(frame["cx"]), cy=float(frame["cy"]),
                   width=int(frame["w"]), height=int(frame["h"]), camera_type=CameraType.PERSPECTIVE)


def to_rgb_u8(rgb: torch.Tensor) -> np.ndarray:
    return (rgb.clamp(0, 1).float().cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


@torch.no_grad()
def render_all(pipeline, frames: list, output_dir: Path, device) -> dict:
    model = pipeline.model
    dpo = pipeline.datamanager.train_dataparser_outputs
    transform = dpo.dataparser_transform.cpu().numpy().astype(np.float64)
    scale = float(dpo.dataparser_scale)
    (output_dir / "rgb").mkdir(parents=True, exist_ok=True)
    semantic_dir = output_dir / "semantic"
    times, has_semantics = {}, None
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    for frame in frames:
        fid = int(frame["frame_id"])
        camera = build_camera(frame, to_nerfstudio_c2w(frame["transform_matrix"], transform, scale)).to(device)
        if cuda:
            torch.cuda.synchronize()
        t0 = time.time()
        outputs = model.get_outputs_for_camera(camera)
        if cuda:
            torch.cuda.synchronize()
        times[fid] = time.time() - t0
        rgb = to_rgb_u8(outputs["rgb"])
        if rgb.shape != (int(frame["h"]), int(frame["w"]), 3):
            raise RuntimeError(f"frame {fid}: rendered {rgb.shape}, expected {(frame['h'], frame['w'], 3)}")
        Image.fromarray(rgb, mode="RGB").save(output_dir / "rgb" / f"{fid}.png")
        has_semantics = "semantics" in outputs
        if has_semantics:
            semantic_dir.mkdir(exist_ok=True)
            labels = outputs["semantics"].argmax(dim=-1).to(torch.uint8).cpu().numpy()
            Image.fromarray(labels, mode="L").save(semantic_dir / f"{fid}.png")
    return {
        "num_views": len(frames),
        "frame_ids": [int(f["frame_id"]) for f in frames],
        "subsets": {s: [int(f["frame_id"]) for f in frames if f["subset"] == s] for s in {f["subset"] for f in frames}},
        "semantics_rendered": bool(has_semantics),
        "dataparser_transform": transform.tolist(),
        "dataparser_scale": scale,
        "per_view_time_s": times,
        "mean_view_time_s": float(np.mean(list(times.values()))),
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--load-config", type=Path, required=True)
    parser.add_argument("--eval-cameras", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    from nerfstudio.utils.eval_utils import eval_setup

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config, pipeline, checkpoint_path, step = eval_setup(args.load_config, test_mode="inference")
    pipeline.eval()
    record = render_all(pipeline, eval_frames(args.eval_cameras), args.output_dir, pipeline.device)
    record.update({"load_config": str(args.load_config), "checkpoint": str(checkpoint_path), "step": int(step),
                   "method_name": config.method_name, "seed": int(config.machine.seed)})
    if np.abs(np.asarray(record["dataparser_transform"]) - np.eye(4)[:3]).max() > 1e-6 or record["dataparser_scale"] != 1.0:
        print("WARNING: the dataparser changed the frame; renders still use its stored transform")
    (args.output_dir / "render_record.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"rendered {record['num_views']} views ({record['mean_view_time_s']:.3f} s/view) -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
