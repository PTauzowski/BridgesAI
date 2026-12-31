#!/usr/bin/env python
r"""Train the joint model: Gaussians with colours and class scores (Section 3.8). Needs CUDA and gsplat.

    # 1. shared prefix, steps 1 to 10,000
    python scripts/train_joint_model.py --arm-config configs/train/project_semantic_pr5a2_prefix_seed29.yaml \
        --write-fork-seal <run>/fork_seal.json --output-dir <run>/prefix ...
    # 2. continuation to step 30,000
    python scripts/train_joint_model.py --arm-config configs/train/project_semantic_pr5a2_c0_coupled_seed29.yaml \
        --resume-from <run>/prefix/checkpoints/step_10000.pt --fork-seal <run>/fork_seal.json \
        --output-dir <run>/continue ...

Data, initial points, colours and the footprint regulariser are those of the RGB model. In addition every Gaussian has
five class scores, and the cross-entropy between the rendered class probabilities and the annotation is added with a
weight that is 0 until step 1000, rises to 0.1 at step 2000 and then stays constant. In the joint model of the paper the
label loss changes the geometry through its gradient until the end (c0_coupled). In the variant c1_decoupled the
gradient reaches only the class scores after step 10,000; other variants use scripts/train_joint_variant.py.
Both continuations start from the same prefix, so they differ only in what happens after the fork. The seal file records
the digests of the prefix checkpoint and of the configs, and the continuation refuses to start when they do not match.
--max-steps shortens a run for software checks only.
"""

import argparse
import hashlib
import json
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch  # noqa: E402

from icshm.data.dataset import load_dataset  # noqa: E402
from icshm.data.init_colors import colorize_sparse_cloud  # noqa: E402
from icshm.data.splits import load_split  # noqa: E402
from icshm.geometry.cameras import apply_scene_transform, normalize_scene, transform_points  # noqa: E402
from icshm.geometry.triangulation import read_tracks, triangulate_tracks  # noqa: E402
from icshm.model.gaussian_model import GaussianModel  # noqa: E402
from icshm.training.sampling_bound import (  # noqa: E402
    BACKEND_CUDA_PACKED, build_sampling_bound, build_training_cameras,
)
from icshm.training.semantic import (  # noqa: E402
    build_supervision_gate, initialize_semantic_field, read_training_label_maps,
)
from icshm.training.semantic_fork import seal_fork, verify_fork  # noqa: E402
from icshm.training.semantic_routing import (  # noqa: E402
    replay_frame_sequence, resolve_probe_steps,
)
from icshm.training.semantic_trainer import train_m0  # noqa: E402
from icshm.training.trainer import TrainerError  # noqa: E402
from icshm.utils.config import (  # noqa: E402
    DatasetConfig, Pr5a2ArmConfig, RgbTrainConfig, canonical_config_hash, load_config, resolve_config,
)
from icshm.utils.reproducibility import capture_metadata, write_metadata_atomic  # noqa: E402

PROTOCOL_ID = "ICSHM2026-P2-S1-EPL-001"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _physical_state_digest(model: GaussianModel) -> str:
    """SHA-256 over the six frozen parameter tensors, in the frozen key order.

    Used to PROVE, at run time and not by argument, that constructing the semantic
    field leaves the initial physical Gaussian state bit-identical -- the pairing
    with the sealed B_global seed-17 arm depends on it.
    """
    digest = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(tensor.detach().to("cpu", torch.float32).contiguous().numpy().tobytes())
    return digest.hexdigest()


def yaml_seal(preregistration: Path) -> dict:
    import yaml

    return yaml.safe_load(Path(preregistration).read_text())


def sealed_routing_probe_steps(preregistration: Path) -> list:
    """The routing probe steps, READ FROM the sealed preregistration -- not chosen here."""
    return [int(step) for step in yaml_seal(preregistration)["routing_diagnostic"]["probe_steps"]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm-config", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path, default=REPO_ROOT / "configs/dataset/icshm2026.yaml")
    parser.add_argument("--split-path", type=Path, default=REPO_ROOT / "splits/stage1_primary.json")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="SOFTWARE CHECKS ONLY. A short run is not scientific evidence; "
                             "the frozen comparison is 30k.")
    parser.add_argument("--decouple-after-step", type=int, default=None,
                        help="PROBE ONLY override of the sealed switch step; requires --max-steps")
    parser.add_argument("--routing-probe-steps", type=int, nargs="*", default=None,
                        help="PROBE ONLY explicit probe steps, replacing the sealed set; "
                             "requires --max-steps")
    parser.add_argument("--fork-seal", type=Path, default=None,
                        help="the sealed fork report a continuation must verify against")
    parser.add_argument("--write-fork-seal", type=Path, default=None,
                        help="after a successful shared prefix, seal its fork checkpoint here")
    parser.add_argument("--pilot", action="store_true",
                        help="the permitted calibration pilot: records the means gradient-norm "
                             "ratio at every supervised step. Uses NO validation quantity.")
    parser.add_argument("--tile-size", type=int, default=16, help="performance-only; never scientific")
    parser.add_argument("--channel-chunk", type=int, default=32, help="performance-only; never scientific")
    parser.add_argument("--camera-chunk", type=int, default=16, help="performance-only; never scientific")
    parser.add_argument("--allow-cpu-reference-projection", action="store_true",
                        help="permit gsplat's pure-torch projection fallback. DRY RUNS ONLY.")
    args = parser.parse_args()

    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        print("BLOCKER: no CUDA GPU on this machine; PR5-A2 training cannot run here.", file=sys.stderr)
        return 1

    arm_cfg = resolve_config(load_config(args.arm_config, Pr5a2ArmConfig))
    base_train_path = REPO_ROOT / arm_cfg.base_train_config
    prereg_path = REPO_ROOT / arm_cfg.preregistration

    actual_base = sha256_file(base_train_path)
    if actual_base != arm_cfg.expected_base_train_config_sha256:
        print(f"BLOCKER: frozen training config changed ({actual_base} != "
              f"{arm_cfg.expected_base_train_config_sha256}); STOP", file=sys.stderr)
        return 2
    actual_prereg = sha256_file(prereg_path)
    if actual_prereg != arm_cfg.expected_preregistration_sha256:
        print(f"BLOCKER: preregistration digest changed ({actual_prereg} != "
              f"{arm_cfg.expected_preregistration_sha256}); STOP", file=sys.stderr)
        return 2

    # THE SWITCH. Taken from the SEALED arm config. The command-line override exists only
    # so the pre-production probe can cross the switch in a few hundred steps, and it is
    # refused without --max-steps so no formal arm can ever run with a moved switch.
    if args.decouple_after_step is not None and args.max_steps is None:
        print("BLOCKER: --decouple-after-step is a PROBE-ONLY override and requires "
              "--max-steps. The formal switch step is sealed at "
              f"{arm_cfg.decouple_after_step!r} and is NOT swept.", file=sys.stderr)
        return 2
    decouple_after_step = (args.decouple_after_step if args.decouple_after_step is not None
                           else arm_cfg.decouple_after_step)
    total_steps = args.max_steps if args.max_steps is not None else arm_cfg.max_steps
    if args.routing_probe_steps is not None and args.max_steps is None:
        print("BLOCKER: --routing-probe-steps is a PROBE-ONLY override and requires "
              "--max-steps. The formal diagnostic plan is sealed.", file=sys.stderr)
        return 2
    # Sparse routing probes. REQUESTED steps are the sealed set that falls inside this
    # run, plus a window either side of the switch so the boundary itself is measured.
    # They are RESOLVED to steps that actually carry a semantic term further down, once
    # the split and the frame order are known -- see the call to resolve_probe_steps().
    if args.routing_probe_steps is not None:
        sealed_probe_steps = list(args.routing_probe_steps)
    else:
        sealed_probe_steps = sealed_routing_probe_steps(prereg_path)
    boundary_window = int(
        yaml_seal(prereg_path)["routing_diagnostic"]["boundary_window_steps"]
    )
    requested_probe_steps = {step for step in sealed_probe_steps if step <= total_steps}
    if decouple_after_step is not None and decouple_after_step < total_steps:
        requested_probe_steps |= {
            decouple_after_step - offset for offset in range(boundary_window)
        } | {decouple_after_step + 1 + offset for offset in range(boundary_window)}
    requested_probe_steps = sorted(step for step in requested_probe_steps if step >= 1)

    # A continuation must PROVE it starts from the sealed fork state before it trains.
    fork_verification = None
    if args.fork_seal is not None:
        if args.resume_from is None:
            print("BLOCKER: --fork-seal given without --resume-from", file=sys.stderr)
            return 2
        try:
            fork_verification = verify_fork(args.resume_from, json.loads(args.fork_seal.read_text()))
        except Exception as exc:  # ForkIdentityError, or an unreadable seal
            print(f"BLOCKER: fork identity check failed: {exc}", file=sys.stderr)
            return 2

    dataset_cfg = resolve_config(load_config(args.dataset_config, DatasetConfig))
    train_cfg = resolve_config(load_config(base_train_path, RgbTrainConfig))
    semantic_cfg = arm_cfg.semantic
    dataset_config_hash = canonical_config_hash(dataset_cfg)
    train_config_hash = canonical_config_hash(train_cfg)
    arm_config_hash = canonical_config_hash(arm_cfg)

    if semantic_cfg.num_classes != len(dataset_cfg.classes):
        print(f"BLOCKER: semantic num_classes {semantic_cfg.num_classes} != frozen ontology "
              f"size {len(dataset_cfg.classes)}", file=sys.stderr)
        return 2

    dataset = load_dataset(dataset_cfg)
    split = load_split(args.split_path, expected_manifest_sha256=dataset.manifest.sha256)

    transform = normalize_scene(dataset.cameras.cameras)
    normalized_cameras = {fid: apply_scene_transform(cam, transform) for fid, cam in dataset.cameras.cameras.items()}

    tracks = read_tracks(Path(dataset_cfg.root) / dataset_cfg.colmap_dir / "images.txt")
    raw_cloud = triangulate_tracks(tracks, dataset.cameras, dataset_cfg.initialization, max_tracks=None)
    normalized_points = transform_points(raw_cloud.points, transform)
    train_frame_ids = list(split.train_labeled) + list(split.train_unlabeled)
    colors = colorize_sparse_cloud(raw_cloud, tracks, dataset.image_paths, train_frame_ids=train_frame_ids)

    model = GaussianModel.from_sparse_cloud(
        normalized_points, colors, sh_degree=train_cfg.backend.sh_degree_max,
        seed=train_cfg.seed, device=args.device,
    )
    digest_before_semantics = _physical_state_digest(model)

    # SEMANTIC INITIALIZATION (spec section 3.4). Labels are read from LABELED
    # TRAINING frames only; a validation annotation is never opened.
    label_maps = read_training_label_maps(
        dataset.annotation_paths, split.train_labeled, dataset.cameras.cameras, dataset_cfg,
    )
    unexpected = sorted(set(label_maps) - set(split.train_labeled))
    if unexpected:
        print(f"BLOCKER: semantic initialization read non-training annotations {unexpected}", file=sys.stderr)
        return 2
    field, semantic_init_provenance = initialize_semantic_field(
        raw_cloud.point3d_ids, tracks, label_maps, num_classes=semantic_cfg.num_classes,
        smoothing_count=semantic_cfg.smoothing_count, device=args.device,
    )
    digest_after_semantics = _physical_state_digest(model)
    if digest_before_semantics != digest_after_semantics:
        print("BLOCKER: constructing the semantic field changed the initial physical Gaussian "
              "state; the pairing with the sealed B_global arm is void", file=sys.stderr)
        return 2

    frame_ids = list(split.train_labeled)
    if train_cfg.include_train_unlabeled_rgb:
        frame_ids += list(split.train_unlabeled)

    # THE TWO LEAKAGE GATES, both live on the real split.
    validation_frame_ids = list(split.val_interpolation) + list(split.val_extrapolation)
    supervision_gate = build_supervision_gate(split, train_cfg.include_train_unlabeled_rgb)
    training_cameras = build_training_cameras(
        normalized_cameras, frame_ids, validation_frame_ids, device=args.device,
    )
    sampling_bound = build_sampling_bound(
        arm_cfg.sampling_bound, training_cameras, train_cfg.backend, camera_chunk=args.camera_chunk,
    )
    if sampling_bound is None:
        print("BLOCKER: the frozen B_global bound did not build; PR5-A must inherit it", file=sys.stderr)
        return 2

    def get_frame_sample(frame_id):
        sample = dataset.get(frame_id)
        semantic = sample.semantic
        return type(sample)(
            frame_id=sample.frame_id, rgb=sample.rgb.to(args.device),
            semantic=None if semantic is None else semantic.to(args.device),
            valid=sample.valid.to(args.device), camera=sample.camera,
        )

    # RESOLVE the probe plan against the ACTUAL frame order this run will draw. The
    # sampler is seeded and, for a continuation, restored from the fork checkpoint, so the
    # frame at every future step is known before training starts. Production run
    # 20260910T085457Z aborted because a requested probe step drew an unlabeled frame and
    # the routing evidence was therefore empty; this makes that outcome impossible by
    # construction rather than unlikely.
    resume_completed_step = 0
    resume_sampler_state = None
    if args.resume_from is not None:
        _resume_payload = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        resume_completed_step = int(_resume_payload["completed_step"])
        resume_sampler_state = _resume_payload["sampler_state"]
        del _resume_payload
    frame_at_step = replay_frame_sequence(
        frame_ids, train_cfg.seed, total_steps - resume_completed_step,
        sampler_state=resume_sampler_state,
    )
    if resume_completed_step:
        frame_at_step = {step + resume_completed_step: frame
                         for step, frame in frame_at_step.items()}
    probe_plan = resolve_probe_steps(
        requested_probe_steps,
        frame_at_step=lambda step: frame_at_step.get(step),
        is_supervised=lambda frame: frame is not None and supervision_gate.is_supervised(frame),
        first_step=resume_completed_step + 1,
        last_step=total_steps,
        lambda_positive_after=semantic_cfg.warmup_end_step,
    )
    routing_probe_steps = probe_plan["resolved_steps"]
    if requested_probe_steps and not routing_probe_steps:
        print("BLOCKER: no requested routing probe step can carry a semantic term in this "
              f"run (requested {requested_probe_steps}, executed range "
              f"{resume_completed_step + 1}..{total_steps}). The routing diagnostic would "
              "produce no evidence, so the arm would be unprovable.", file=sys.stderr)
        return 2

    run_dir = Path(args.output_dir) if args.output_dir is not None else Path(train_cfg.output_root) / arm_cfg.run_prefix
    run_dir.mkdir(parents=True, exist_ok=True)
    hashes = {
        # The five keys the FROZEN evaluator cross-checks, with the frozen values.
        "protocol_id": PROTOCOL_ID,
        "dataset_config_sha256": dataset_config_hash,
        "train_config_sha256": train_config_hash,
        "dataset_manifest_sha256": dataset.manifest.sha256,
        "split_sha256": split.sha256,
        # PR5-A's own identity.
        "pr5a2_arm": arm_cfg.arm,
        "pr5a2_arm_config_sha256": arm_config_hash,
        "pr5a2_arm_config_file_sha256": sha256_file(args.arm_config),
        "pr5a2_preregistration_sha256": actual_prereg,
        "pr5a2_routing_module_sha256": sha256_file(REPO_ROOT / "src/icshm/training/semantic_routing.py"),
        "pr5a2_fork_module_sha256": sha256_file(REPO_ROOT / "src/icshm/training/semantic_fork.py"),
        "pr5a_semantic_module_sha256": sha256_file(REPO_ROOT / "src/icshm/training/semantic.py"),
        "pr5a_semantic_trainer_module_sha256": sha256_file(REPO_ROOT / "src/icshm/training/semantic_trainer.py"),
        "pr5a_semantic_render_module_sha256": sha256_file(REPO_ROOT / "src/icshm/model/semantic_render.py"),
        "pr5a_losses_module_sha256": sha256_file(REPO_ROOT / "src/icshm/training/losses.py"),
        # The frozen RGB surface, recorded so a drift is visible without git.
        "sampling_bound_module_sha256": sha256_file(REPO_ROOT / "src/icshm/training/sampling_bound.py"),
        "trainer_module_sha256": sha256_file(REPO_ROOT / "src/icshm/training/trainer.py"),
        "gaussian_model_module_sha256": sha256_file(REPO_ROOT / "src/icshm/model/gaussian_model.py"),
        "render_module_sha256": sha256_file(REPO_ROOT / "src/icshm/model/render.py"),
        "backend_module_sha256": sha256_file(REPO_ROOT / "src/icshm/model/backend.py"),
    }
    mode = "pilot" if args.pilot else ("probe" if args.max_steps is not None else "formal")
    (run_dir / "arm_provenance.json").write_text(json.dumps({
        **hashes,
        "mode": mode,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "exact_command": shlex.join([sys.executable, *sys.argv]),
        "seed": train_cfg.seed,
        "sampling_bound_config": {
            field_name: getattr(arm_cfg.sampling_bound, field_name)
            for field_name in ("mode", "activation_step", "recompute_every", "activation_ratio",
                               "strength_ratio", "distance_floor", "visibility_source")
        },
        "semantic_config": {f.name: getattr(semantic_cfg, f.name)
                            for f in semantic_cfg.__dataclass_fields__.values()},
        "semantic_initialization": semantic_init_provenance,
        "initial_physical_state_sha256": digest_before_semantics,
        "initial_physical_state_unchanged_by_semantics": True,
        "initial_gaussians": int(model.num_gaussians),
        "sparse_cloud_rejection_counts": raw_cloud.rejection_counts,
        "training_cameras": training_cameras.num_cameras,
        "validation_cameras_visible_to_intervention": 0,
        "semantic_validation_masks_readable_by_training": 0,
        "labeled_training_annotations_read": len(label_maps),
        "train_frames": len(frame_ids),
        "max_steps_override": args.max_steps,
        "camera_chunk": args.camera_chunk,
        # --- PR5-A2's declared factor, and the evidence about it -----------------
        "decouple_after_step": decouple_after_step,
        "decouple_after_step_sealed": arm_cfg.decouple_after_step,
        "decouple_after_step_overridden": args.decouple_after_step is not None,
        "lambda_sem_final": semantic_cfg.lambda_final,
        "total_steps": total_steps,
        "routing_probe_steps": routing_probe_steps,
        "routing_probe_requested_steps": requested_probe_steps,
        "routing_probe_plan": probe_plan,
        "routing_probe_steps_overridden": args.routing_probe_steps is not None,
        "resumed_from": None if args.resume_from is None else str(args.resume_from),
        "resumed_from_completed_step": resume_completed_step,
        "fork_verification": fork_verification,
    }, indent=2, sort_keys=True))

    try:
        status = train_m0(
            train_cfg, semantic_cfg, model, field, normalized_cameras, frame_ids,
            get_frame_sample, supervision_gate,
            run_dir=run_dir, seed=train_cfg.seed, scene_scale=1.0,
            max_steps=total_steps, hashes=hashes, resume_from=args.resume_from,
            tile_size=args.tile_size, channel_chunk=args.channel_chunk,
            sampling_bound=sampling_bound, measure_gradient_ratio=args.pilot,
            decouple_after_step=decouple_after_step,
            routing_probe_steps=routing_probe_steps,
        )
    except TrainerError as exc:
        print(f"BLOCKER: {exc}", file=sys.stderr)
        return 1

    frozen = sampling_bound.frozen_parameters()
    if not args.allow_cpu_reference_projection:
        if frozen.get("visibility_backend") != BACKEND_CUDA_PACKED:
            print(f"BLOCKER: visibility came from {frozen.get('visibility_backend')!r}, not the CUDA "
                  "projection kernel; this run is NOT a scientific result", file=sys.stderr)
            return 2

    leakage = supervision_gate.report()
    metadata = capture_metadata(
        {**hashes, "stage": "project_semantic_pr5a2_training", "mode": mode,
         "decouple_after_step": decouple_after_step,
         "lambda_sem_final": semantic_cfg.lambda_final,
         "routing_probe_steps": routing_probe_steps,
         "routing_probe_plan": probe_plan,
         "fork_verification": fork_verification,
         "run_status": status.status, "completed_steps": status.completed_steps,
         "final_loss": status.last_loss,
         "sampling_bound_frozen_parameters": frozen,
         "semantic_initialization": semantic_init_provenance,
         "leakage_accounting": leakage,
         "final_gaussians": int(model.num_gaussians),
         "final_semantic_logits": int(field.num_gaussians),
         "semantic_population_aligned": int(model.num_gaussians) == int(field.num_gaussians),
         "peak_vram_allocated_bytes": (int(torch.cuda.max_memory_allocated())
                                       if torch.cuda.is_available() else None),
         "peak_vram_reserved_bytes": (int(torch.cuda.max_memory_reserved())
                                      if torch.cuda.is_available() else None),
         "finished_at_utc": datetime.now(timezone.utc).isoformat()},
        repo_root=REPO_ROOT,
    )
    write_metadata_atomic(metadata, run_dir / "metadata.json")

    # Seal the fork ONCE, from the shared prefix, so both continuations verify against
    # the same recorded state rather than against each other.
    if args.write_fork_seal is not None:
        if status.status != "complete":
            print("BLOCKER: refusing to seal a fork from an incomplete prefix", file=sys.stderr)
            return 1
        fork_checkpoint = run_dir / "checkpoints" / f"step_{total_steps}.pt"
        sealed = seal_fork(fork_checkpoint, expected_completed_step=total_steps)
        args.write_fork_seal.parent.mkdir(parents=True, exist_ok=True)
        args.write_fork_seal.write_text(json.dumps(sealed, indent=2, sort_keys=True) + "\n")
        print(f"fork sealed at step {total_steps}: {sealed['fork_checkpoint_sha256']}")

    print(json.dumps({"arm": arm_cfg.arm, "mode": mode, "status": status.status,
                      "completed_steps": status.completed_steps, "last_loss": status.last_loss,
                      "decouple_after_step": decouple_after_step,
                      "sampling_bound": frozen, "leakage_accounting": leakage,
                      "semantic_initialization": semantic_init_provenance}, indent=2, sort_keys=True))
    return 0 if status.status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
