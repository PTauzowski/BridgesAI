#!/usr/bin/env python
"""Train the plain or the RGB model on one DTU scan and extract a mesh with the 2DGS protocol (Section 3.11). Needs CUDA.

    python scripts/dtu_train.py --scan-dir <2DGS DTU data>/scan24 --output-dir <run>

Writes checkpoints/step_30000.pt, the training logs, fuse_post.ply (the cleaned TSDF mesh in the normalised frame of the
2DGS data) and dtu_record.json (configs and digests, mesh settings, run time, peak GPU memory). Score the mesh with
scripts/dtu_evaluate.py --input <run>/fuse_post.ply --scan 24 --cull-with <scan-dir>.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from icshm.baselines import dtu_adapter, dtu_eval  # noqa: E402
from icshm.data.dataset import FrameSample  # noqa: E402
from icshm.geometry.cameras import apply_scene_transform, normalize_scene, transform_points  # noqa: E402
from icshm.model.gaussian_model import GaussianModel  # noqa: E402
from icshm.training.sampling_bound import (  # noqa: E402
    MODE_BASELINE, build_sampling_bound, build_training_cameras,
)
from icshm.training.surface import SurfaceConfig, SurfaceRegularizer, rasterize_surfels  # noqa: E402
from icshm.training.surface_trainer import checkpoint_surface_config, train_surface  # noqa: E402
from icshm.training.trainer import RunStatus, TrainerError, train  # noqa: E402
from icshm.utils.config import Pr4fArmConfig, RgbTrainConfig, canonical_config_hash, load_config, resolve_config  # noqa: E402



def prune_checkpoints(checkpoint_dir: Path) -> list[str]:
    """Delete every step_*.pt except the one with the highest step; return the deleted names."""
    files = sorted(Path(checkpoint_dir).glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    for path in files[:-1]:
        path.unlink()
    return [p.name for p in files[:-1]]


def sha256_file(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


DEFAULT_ARM = REPO / "configs/train/project_rgb_pr4g_b_global_seed29.yaml"


@torch.no_grad()
def render_rgb_depth(model, camera, backend_cfg):
    import gsplat

    device = model.means.device
    render, alpha, _ = gsplat.rasterization(
        means=model.means, quats=model.quats, scales=model.activated_scales(),
        opacities=model.activated_opacities(), colors=model.colors(),
        viewmats=camera.world_to_camera.to(device=device, dtype=torch.float32)[None],
        Ks=camera.K_raw.to(device=device, dtype=torch.float32)[None],
        width=camera.width, height=camera.height, near_plane=backend_cfg.near_plane,
        far_plane=backend_cfg.far_plane, radius_clip=backend_cfg.radius_clip_px, eps2d=backend_cfg.eps2d,
        sh_degree=backend_cfg.sh_degree_max, packed=backend_cfg.packed, render_mode="RGB+ED",
        rasterize_mode=backend_cfg.rasterize_mode,
    )
    return render[0, ..., :3].clamp(0, 1), render[0, ..., 3], alpha[0, ..., 0]


@torch.no_grad()
def render_surfel_rgb_depth(model, camera, backend_cfg, depth_mode):
    out = rasterize_surfels(model, camera, backend_cfg, backend_cfg.sh_degree_max, distloss=False,
                            depth_mode=depth_mode)
    depth = out.median_depth if depth_mode == "median" else out.depth
    return out.rgb.permute(1, 2, 0).clamp(0, 1), depth, out.alpha


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scan-dir", type=Path, required=True, help="2DGS DTU scan folder (scanXX)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arm-config", type=Path, default=DEFAULT_ARM,
                        help="B_global arm config; its base_train_config supplies every training setting")
    parser.add_argument("--resolution", type=int, default=2, help="2DGS -r (DTU protocol: 2)")
    parser.add_argument("--max-steps", type=int, default=None, help="smoke tests only")
    parser.add_argument("--fuse-from-checkpoint", type=Path, default=None,
                        help="skip training: load this checkpoint and only extract the mesh (e.g. to redo the "
                             "fusion with another TSDF backend); write into a new --output-dir")
    parser.add_argument("--voxel-size", type=float, default=0.004)
    parser.add_argument("--sdf-trunc", type=float, default=0.016)
    parser.add_argument("--depth-trunc", type=float, default=3.0)
    parser.add_argument("--num-cluster", type=int, default=1)
    parser.add_argument("--tsdf-backend", choices=["auto", "open3d", "torch"], default="auto")
    parser.add_argument("--keep-checkpoints", choices=["final", "all"], default="final",
                        help="final (default): after a complete run, delete the intermediate step_*.pt files and keep "
                             "only the last one, to save disk on the shared GPU machine")
    parser.add_argument("--surface", choices=["none", "2dgs"], default="none",
                        help="2dgs: train 2D surfels (gsplat rasterization_2dgs) with the 2DGS distortion and "
                             "normal-consistency losses; none: the frozen 3DGS model")
    parser.add_argument("--distortion-weight", type=float, default=SurfaceConfig.distortion_weight)
    parser.add_argument("--distortion-from-step", type=int, default=SurfaceConfig.distortion_from_step)
    parser.add_argument("--normal-weight", type=float, default=SurfaceConfig.normal_weight)
    parser.add_argument("--normal-from-step", type=int, default=SurfaceConfig.normal_from_step)
    parser.add_argument("--mesh-depth", choices=["auto", "expected", "median"], default="auto",
                        help="depth fused into the TSDF; auto = median for surfels (2DGS DTU), expected otherwise")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("BLOCKER: no CUDA GPU on this machine", file=sys.stderr)
        return 1
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        print(f"BLOCKER: {out} is not empty; refusing to overwrite a run", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    backend_name = dtu_adapter.tsdf_backend(args.tsdf_backend)
    surface_cfg = None
    if args.surface == "2dgs":
        surface_cfg = SurfaceConfig(distortion_weight=args.distortion_weight,
                                    distortion_from_step=args.distortion_from_step,
                                    normal_weight=args.normal_weight, normal_from_step=args.normal_from_step)
    if args.fuse_from_checkpoint is not None:
        recorded = checkpoint_surface_config(args.fuse_from_checkpoint)
        if (recorded is None) != (surface_cfg is None):
            print("BLOCKER: --surface does not match the checkpoint (surface_config.json next to it)",
                  file=sys.stderr)
            return 2
    mesh_depth = args.mesh_depth if args.mesh_depth != "auto" else ("median" if surface_cfg else "expected")

    arm_cfg = resolve_config(load_config(args.arm_config, Pr4fArmConfig))
    base_train_path = REPO / arm_cfg.base_train_config
    train_cfg = resolve_config(load_config(base_train_path, RgbTrainConfig))

    scan = dtu_adapter.load_dtu_scan(args.scan_dir, resolution=args.resolution)
    transform = normalize_scene(scan.cameras)
    cameras = {fid: apply_scene_transform(cam, transform) for fid, cam in scan.cameras.items()}
    points = transform_points(torch.from_numpy(scan.points), transform)
    model = GaussianModel.from_sparse_cloud(
        points.float(), torch.from_numpy(scan.colors).float(), sh_degree=train_cfg.backend.sh_degree_max,
        seed=train_cfg.seed, device=args.device,
    )
    frame_ids = sorted(cameras)

    sampling_bound, focal_record = None, None
    if arm_cfg.sampling_bound.mode != MODE_BASELINE:
        bound_cameras, focal_record = dtu_adapter.unify_focal(cameras)
        # No validation views on DTU: the 2DGS protocol trains on every view and scores geometry.
        training_cameras = build_training_cameras(bound_cameras, frame_ids, [], device=args.device)
        sampling_bound = build_sampling_bound(arm_cfg.sampling_bound, training_cameras, train_cfg.backend)

    rgb_dev = {fid: scan.rgb[fid].to(args.device) for fid in frame_ids}
    valid = {fid: torch.ones(scan.rgb[fid].shape[1:], dtype=torch.bool, device=args.device) for fid in frame_ids}

    def get_frame_sample(fid):
        return FrameSample(frame_id=fid, rgb=rgb_dev[fid], semantic=None, valid=valid[fid], camera=cameras[fid])

    hashes = {
        "train_config_sha256": canonical_config_hash(train_cfg),
        "arm_config_sha256": canonical_config_hash(arm_cfg),
        "arm_config_file_sha256": sha256_file(args.arm_config),
        "sampling_bound_module_sha256": sha256_file(REPO / "src/icshm/training/sampling_bound.py"),
        "trainer_module_sha256": sha256_file(REPO / "src/icshm/training/trainer.py"),
    }
    if surface_cfg is not None:
        hashes["surface_module_sha256"] = sha256_file(REPO / "src/icshm/training/surface.py")
        hashes["surface_trainer_module_sha256"] = sha256_file(REPO / "src/icshm/training/surface_trainer.py")
    if args.fuse_from_checkpoint is not None:
        checkpoint = torch.load(args.fuse_from_checkpoint, map_location=args.device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        sampling_bound = None  # its frozen parameters belong to the original run's record
        hashes["fused_from_checkpoint"] = str(args.fuse_from_checkpoint)
        hashes["checkpoint_recorded_hashes"] = checkpoint.get("hashes", {})
        status = RunStatus(run_dir=out, status="complete", completed_steps=int(checkpoint["completed_step"]),
                           stop_reason="fusion only; training skipped")
    else:
        try:
            common = dict(seed=train_cfg.seed, scene_scale=1.0, max_steps=args.max_steps, hashes=hashes,
                          sampling_bound=sampling_bound)
            if surface_cfg is None:
                status = train(train_cfg, model, cameras, frame_ids, get_frame_sample, out, **common)
            else:
                status = train_surface(train_cfg, model, cameras, frame_ids, get_frame_sample, out,
                                       surface=SurfaceRegularizer(surface_cfg), **common)
        except TrainerError as exc:
            print(f"BLOCKER: {exc}", file=sys.stderr)
            return 1
    if status.status != "complete":
        print(f"BLOCKER: training {status.status}: {status.stop_reason}", file=sys.stderr)
        return 1
    trained_at = time.time()
    pruned = prune_checkpoints(out / "checkpoints") if args.keep_checkpoints == "final" else []

    # Fusion in the 2DGS frame: raw cameras, depth scaled back by 1 / transform.scale.
    render_seconds = []  # efficiency: pure render time per view (CUDA-synchronized), excluding fusion

    def views():
        for fid in frame_ids:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            render_start = time.perf_counter()
            if surface_cfg is None and mesh_depth == "expected":
                rgb, depth, _ = render_rgb_depth(model, cameras[fid], train_cfg.backend)
            elif surface_cfg is not None:
                rgb, depth, _ = render_surfel_rgb_depth(model, cameras[fid], train_cfg.backend, mesh_depth)
            else:
                raise SystemExit("BLOCKER: median depth is only implemented for surfel models")
            depth = depth / transform.scale
            depth[scan.alpha[fid].to(depth.device) < 0.5] = 0.0
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            render_seconds.append(time.perf_counter() - render_start)
            yield (rgb.cpu().numpy(), depth.cpu().numpy(), scan.cameras[fid].K_raw.numpy(),
                   scan.cameras[fid].world_to_camera_raw.numpy())

    fuse = dtu_adapter.fuse_open3d if backend_name == "open3d" else dtu_adapter.fuse_torch
    kwargs = {} if backend_name == "open3d" else {"device": args.device}
    vertices, faces = fuse(views(), args.voxel_size, args.sdf_trunc, args.depth_trunc, args.num_cluster, **kwargs)
    dtu_eval.write_ply_mesh(out / "fuse_post.ply", vertices, faces)

    record = {
        "scan_dir": str(args.scan_dir),
        "scan": dtu_eval.scan_id_from_name(args.scan_dir.name),
        "exact_command": shlex.join([sys.executable, *sys.argv]),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "training": {"status": status.status, "steps": status.completed_steps, "last_loss": status.last_loss,
                     "seconds": round(trained_at - started, 1), "num_gaussians": int(model.num_gaussians)},
        "arm_config": str(args.arm_config), "base_train_config": str(base_train_path), "hashes": hashes,
        "sampling_bound_frozen": None if sampling_bound is None else sampling_bound.frozen_parameters(),
        "bound_focal_unification": focal_record,
        "surface": None if surface_cfg is None else surface_cfg.as_record(),
        "data": {"views": len(frame_ids), "resolution": args.resolution, "source_size": scan.source_size,
                 "train_size": [cameras[frame_ids[0]].width, cameras[frame_ids[0]].height],
                 "init_points": int(len(scan.points)), "background": "black",
                 "scene_transform": {"center": transform.center.tolist(), "scale": transform.scale}},
        "mesh": {"tsdf_backend": backend_name, "voxel_size": args.voxel_size, "sdf_trunc": args.sdf_trunc,
                 "depth_trunc": args.depth_trunc, "num_cluster": args.num_cluster, "depth": mesh_depth,
                 "mask_background": True, "vertices": int(len(vertices)), "faces": int(len(faces)),
                 "seconds": round(time.time() - trained_at, 1)},
        "deleted_intermediate_checkpoints": pruned,
        "efficiency": {
            "train_seconds": round(trained_at - started, 1),
            "num_gaussians": int(model.num_gaussians),
            "render_views": len(render_seconds),
            "render_seconds_per_view_median": (sorted(render_seconds)[len(render_seconds) // 2]
                                               if render_seconds else None),
            "render_fps_median": (1.0 / sorted(render_seconds)[len(render_seconds) // 2]
                                  if render_seconds else None),
            "render_size": [cameras[frame_ids[0]].width, cameras[frame_ids[0]].height],
            "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else None,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
    }
    (out / "dtu_record.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
    print(json.dumps(record["training"] | {"mesh_vertices": record["mesh"]["vertices"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
