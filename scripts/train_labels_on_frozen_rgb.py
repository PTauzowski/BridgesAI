#!/usr/bin/env python
r"""Class scores trained on the frozen RGB model (Section 4.4, Table 7: control without any influence on the geometry).

    python scripts/train_labels_on_frozen_rgb.py --rgb-checkpoint <RGB model of seed S, step_30000.pt> --seed S \
        --output-dir <run> [--device cuda]

What is frozen: every parameter of the RGB model (means, rotations, scales, opacities, colours); there is no
densification, pruning, opacity reset or RGB optimiser at all, and the semantic pass hands the rasteriser detached
physical tensors (icshm.model.semantic_render.physical_inputs(detach=True)). Only the class scores (one logit vector
per Gaussian of the RGB checkpoint) are trained.
What is the same as the joint model (configs/train/project_semantic_pr5a2_c0_coupled_seed<S>.yaml):
  the frame sequence (FrameSampler over train_labeled + train_unlabeled, the seed), the label term only on labelled
  frames, the label-weight schedule lambda_sem (0 until 1000, ramp to 0.1 at 2000), ordinary cross-entropy
  (icshm.training.losses.semantic_loss), the semantic rasteriser and its temperature, the Adam optimiser of the class
  scores (lr 0.01), 30,000 steps.
Initial class scores: the rule of the joint model (labelled-track class frequencies, log, smoothing 1; initialize_semantic_field)
on the initial triangulated points, TRANSFERRED to each Gaussian of the RGB checkpoint from its nearest initial point
(normalised scene, Euclidean). This is well defined because every Gaussian descends from an initial point; the
distance to that point is recorded (median, 95th percentile).
Checks: the SHA-256 of the RGB model state and the RGB renders of five fixed training views are recorded before and
after training and must be bit-identical, otherwise the run fails. Output: checkpoints/step_<N>.pt in the format of
the joint model (model_state of the RGB checkpoint + semantic_state.logits) so that the label evaluator
(scripts/evaluate_labels.py with the arm config of the joint model, whose hash is recorded) scores it unchanged;
frozen_rgb_record.json describes the checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def sha_state(state: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode()); h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rgb-checkpoint", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=30000)
    ap.add_argument("--dataset-config", type=Path, default=REPO / "configs/dataset/icshm2026.yaml")
    ap.add_argument("--split-path", type=Path, default=REPO / "splits/stage1_primary.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tile-size", type=int, default=16)
    ap.add_argument("--channel-chunk", type=int, default=32)
    ap.add_argument("--smoke", action="store_true",
                    help="SMOKE TEST ONLY: label weight at its final value from step 1 (the frozen schedule starts at 1000)")
    a = ap.parse_args()
    from scipy.spatial import cKDTree
    from icshm.data.dataset import load_dataset
    from icshm.data.splits import load_split
    from icshm.geometry.cameras import apply_scene_transform, normalize_scene, transform_points
    from icshm.geometry.triangulation import read_tracks, triangulate_tracks
    from icshm.model.gaussian_model import GaussianModel
    from icshm.model.render import render
    from icshm.model.semantic_render import rasterize_semantic
    from icshm.training.losses import semantic_loss
    from icshm.training.semantic import initialize_semantic_field, lambda_sem, read_training_label_maps
    from icshm.training.trainer import FrameSampler
    from icshm.utils.config import (DatasetConfig, RgbTrainConfig, canonical_config_hash, load_config,
                                    load_semantic_arm_config, resolve_config)

    t0 = time.time()
    out = a.output_dir
    if out.exists() and any(out.iterdir()):
        print(f"BLOCKER: output directory not empty: {out}", file=sys.stderr); return 2
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    arm_path = REPO / f"configs/train/project_semantic_pr5a2_c0_coupled_seed{a.seed}.yaml"
    arm_cfg, arm_hash_key = load_semantic_arm_config(arm_path)
    sem = arm_cfg.semantic
    train_cfg = resolve_config(load_config(REPO / arm_cfg.base_train_config, RgbTrainConfig))
    dcfg = resolve_config(load_config(a.dataset_config, DatasetConfig))
    ds = load_dataset(dcfg)
    split = load_split(a.split_path, expected_manifest_sha256=ds.manifest.sha256)

    ck = torch.load(a.rgb_checkpoint, map_location="cpu", weights_only=False)
    hashes = dict(ck.get("hashes") or {})
    expect = {"dataset_manifest_sha256": ds.manifest.sha256, "split_sha256": split.sha256,
              "train_config_sha256": canonical_config_hash(train_cfg)}
    bad = {k: (hashes.get(k), v) for k, v in expect.items() if hashes.get(k) != v}
    if bad or ck.get("completed_step") != 30000 or "semantic_state" in ck:
        print(f"BLOCKER: not a 30k RGB checkpoint of this seed/split/config: {bad}, step {ck.get('completed_step')}",
              file=sys.stderr); return 2
    model = GaussianModel.from_state_dict({k: v.to(a.device) for k, v in ck["model_state"].items()})
    PHYS = ("means", "quats", "log_scales", "opacity_logits", "sh_dc", "sh_rest")
    phys = [getattr(model, n) for n in PHYS]
    for p in phys:
        p.requires_grad_(False)
    state_sha_before = sha_state(model.state_dict())

    tr = normalize_scene(ds.cameras.cameras)
    cams = {f: apply_scene_transform(c, tr) for f, c in ds.cameras.cameras.items()}
    # initial class scores: frozen rule on the initial points, transferred by nearest initial point
    tracks = read_tracks(Path(dcfg.root) / dcfg.colmap_dir / "images.txt")
    cloud = triangulate_tracks(tracks, ds.cameras, dcfg.initialization, max_tracks=None)
    init_pts = transform_points(cloud.points, tr).double().numpy()
    label_maps = read_training_label_maps(ds.annotation_paths, split.train_labeled, ds.cameras.cameras, dcfg)
    if set(label_maps) - set(split.train_labeled):
        print("BLOCKER: non-training annotations read", file=sys.stderr); return 2
    field0, init_prov = initialize_semantic_field(cloud.point3d_ids, tracks, label_maps, num_classes=sem.num_classes,
                                                  smoothing_count=sem.smoothing_count, device="cpu")
    d, j = cKDTree(init_pts).query(model.means.detach().double().cpu().numpy(), k=1)
    logits = torch.nn.Parameter(field0.logits.detach()[torch.from_numpy(j)].clone().to(a.device))
    transfer = {"rule": "nearest initial point (normalised scene)", "num_initial_points": int(len(init_pts)),
                "num_gaussians": int(model.means.shape[0]), "distance_median_units": float(np.median(d)),
                "distance_p95_units": float(np.percentile(d, 95))}
    opt = torch.optim.Adam([logits], lr=sem.optimizer_lr, eps=train_cfg.optimizer.adam_eps)

    check_ids = sorted(split.train_labeled)[:: max(1, len(split.train_labeled) // 5)][:5]

    def rgb_digest():
        h = hashlib.sha256()
        with torch.no_grad():
            for f in check_ids:
                o = render(model, cams[f], train_cfg.backend, sh_degree_active=train_cfg.backend.sh_degree_max,
                           tile_size=a.tile_size, channel_chunk=a.channel_chunk)
                h.update(o.rgb.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    rgb_before = rgb_digest()
    frame_ids = list(split.train_labeled) + (list(split.train_unlabeled) if train_cfg.include_train_unlabeled_rgb else [])
    labelled = set(split.train_labeled)
    sampler = FrameSampler(frame_ids, seed=train_cfg.seed)
    torch.manual_seed(train_cfg.seed)
    log = open(out / "train.jsonl", "w")
    n_sup, last = 0, None
    for step in range(1, a.max_steps + 1):
        fid = sampler.next()
        w = sem.lambda_final if a.smoke else lambda_sem(step, sem.warmup_end_step, sem.ramp_end_step, sem.lambda_final)
        if fid not in labelled or w <= 0.0:
            continue
        s = ds.get(fid)
        sp = rasterize_semantic(model, logits, cams[fid], train_cfg.backend, temperature=sem.temperature,
                                probability_epsilon=sem.probability_epsilon, background_id=sem.background_id,
                                tile_size=a.tile_size, channel_chunk=a.channel_chunk, detach_physical=True)
        res = semantic_loss(torch.log(sp.probabilities), s.semantic.to(a.device), s.valid.to(a.device), mode=sem.loss)
        loss = w * res.value
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if any(p.grad is not None for p in phys):
            print("BLOCKER: a physical parameter received a gradient", file=sys.stderr); return 3
        opt.step()
        n_sup += 1; last = float(res.value.detach())
        if step % 100 == 0 or step == a.max_steps:
            log.write(json.dumps({"step": step, "semantic_ce": last, "lambda_sem": w, "supervised_steps": n_sup}) + "\n"); log.flush()
    log.close()
    rgb_after = rgb_digest()
    state_sha_after = sha_state(model.state_dict())
    ok = rgb_before == rgb_after and state_sha_before == state_sha_after
    hashes[arm_hash_key] = canonical_config_hash(arm_cfg)
    hashes["train_labels_on_frozen_rgb"] = {"rgb_checkpoint": str(a.rgb_checkpoint), "frozen_physical_state_sha256": state_sha_before,
                          "note": "class scores trained on the frozen RGB model; the arm-config hash is recorded so that "
                                  "scripts/evaluate_labels.py reads the label render parameters of the joint model"}
    torch.save({"completed_step": a.max_steps, "model_state": ck["model_state"],
                "semantic_state": {"logits": logits.detach().cpu()}, "hashes": hashes},
               out / "checkpoints" / f"step_{a.max_steps}.pt")
    rec = {"PASS_rgb_bit_identical": ok, "rgb_render_sha256_before": rgb_before, "rgb_render_sha256_after": rgb_after,
           "check_views": check_ids, "physical_state_sha256_before": state_sha_before,
           "physical_state_sha256_after": state_sha_after, "steps": a.max_steps, "supervised_steps": n_sup,
           "last_semantic_ce": last, "initialisation": init_prov, "transfer": transfer, "seed": a.seed,
           "arm_config": str(arm_path), "seconds": round(time.time() - t0), "smoke": a.smoke,
           "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None}
    (out / "frozen_rgb_record.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k not in ("initialisation",)}, indent=1))
    return 0 if ok else 4


if __name__ == "__main__":
    raise SystemExit(main())
