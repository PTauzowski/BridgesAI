#!/usr/bin/env python
"""Train ISENet (or one of its Table 3 ablation variants) on DTU, single GPU.

    python train.py --variant isenet --train-root <dtu_training> --prior-root <priors> --logdir <run>

Defaults follow the paper (section 4.2.1): 3 views at 640 x 512, 48/32/8 hypotheses, stage loss
weights 0.5/1/2, Adam lr 1e-3, 16 epochs, lr x0.5 after epochs 10, 12 and 14. Batch size, the
500-iteration linear warm-up and the seed are not in the paper; warm-up and the schedule are
CasMVSNet's. Run it behind scripts/check_gpu_free.py.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from isenet.data import DtuTrainDataset  # noqa: E402
from isenet.model import ISENet, IsenetConfig, isenet_loss  # noqa: E402
from isenet.variants import VARIANTS, needs_inputs  # noqa: E402

HERE = Path(__file__).resolve().parent


def to_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    return obj


def lr_factor(step, epoch, milestones, gamma, warmup_iters, warmup_factor):
    factor = gamma ** sum(epoch >= m for m in milestones)
    if step < warmup_iters:
        alpha = step / warmup_iters
        factor *= warmup_factor * (1 - alpha) + alpha
    return factor


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="isenet")
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--prior-root", type=Path)
    parser.add_argument("--train-list", default=str(HERE / "lists/dtu/train.txt"))
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--milestones", type=str, default="10,12,14")
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--warmup-iters", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--nviews", type=int, default=3)
    parser.add_argument("--stage-weights", type=str, default="0.5,1.0,2.0")
    parser.add_argument("--sh-interval-ratio", type=float, default=4.0)
    parser.add_argument("--top2-mode", choices=["top2", "peaks"], default="top2")
    parser.add_argument("--sh-downsample", choices=["min", "stride"], default="stride")
    parser.add_argument("--grad-log", choices=["log1p", "log"], default="log1p")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--max-steps-per-epoch", type=int, default=0, help="for smoke tests; 0 = full epoch")
    parser.add_argument("--summary-freq", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    flags = VARIANTS[args.variant]
    use_sparse, use_edges = needs_inputs(flags)
    config = IsenetConfig(**flags, sh_interval_ratio=args.sh_interval_ratio, top2_mode=args.top2_mode,
                          grad_log=args.grad_log, sh_downsample=args.sh_downsample)
    model = ISENet(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))

    dataset = DtuTrainDataset(str(args.train_root), args.train_list, nviews=args.nviews,
                              prior_root=str(args.prior_root) if args.prior_root else None,
                              use_sparse=use_sparse, use_edges=use_edges)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        drop_last=True, pin_memory=True, persistent_workers=args.workers > 0)

    args.logdir.mkdir(parents=True, exist_ok=True)
    start_epoch, step = 0, 0
    checkpoints = sorted(args.logdir.glob("model_*.ckpt"))
    if args.resume and checkpoints:
        state = torch.load(checkpoints[-1], map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, step = state["epoch"] + 1, state["step"]
        print(f"resumed from {checkpoints[-1]}")
    (args.logdir / "run_config.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(args).items()}, "model": config.to_dict(),
         "samples": len(dataset), "torch": torch.__version__}, indent=2))

    milestones = [int(x) for x in args.milestones.split(",") if x]
    stage_weights = [float(x) for x in args.stage_weights.split(",")]
    log = open(args.logdir / "train_log.jsonl", "a")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    timing = {"variant": args.variant, "batch_size": args.batch_size, "parameters": sum(p.numel() for p in model.parameters()),
              "epochs": []}
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_started = time.time()
        for batch_idx, sample in enumerate(loader):
            if args.max_steps_per_epoch and batch_idx >= args.max_steps_per_epoch:
                break
            for group in optimizer.param_groups:
                group["lr"] = args.lr * lr_factor(step, epoch, milestones, args.gamma, args.warmup_iters, 1.0 / 3)
            sample = to_device(sample, device)
            outputs = model(sample["imgs"], sample["proj_matrices"], sample["depth_values"],
                            sparse=sample.get("sparse"), edges=sample.get("edges"))
            loss, per_stage = isenet_loss(outputs, sample["depth"], sample["mask"], stage_weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step % args.summary_freq == 0:
                with torch.no_grad():
                    mask = sample["mask"]["stage3"] > 0.5
                    err = (outputs["depth"] - sample["depth"]["stage3"]).abs()[mask]
                entry = {"epoch": epoch, "iter": batch_idx, "step": step, "lr": optimizer.param_groups[0]["lr"],
                         "loss": float(loss), **{k: float(v) for k, v in per_stage.items()},
                         "abs_err_mm": float(err.mean()), "thres2mm": float((err < 2).float().mean()),
                         "elapsed_s": round(time.time() - epoch_started, 1)}
                entry["stage1_pmax"] = float(outputs["stage1"]["prob_volume"].max(dim=1).values.mean())
                if "edge_mask" in outputs["stage3"]:
                    edge = outputs["stage3"]["edge_mask"]
                    abs_err = (outputs["depth"] - sample["depth"]["stage3"]).abs().detach()
                    entry["edge_frac"] = float(edge.float().mean())
                    entry["err_edge_mm"] = float(abs_err[mask & edge].mean())
                    entry["err_flat_mm"] = float(abs_err[mask & ~edge].mean())
                if device.type == "cuda":
                    entry["peak_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
                print(json.dumps(entry), flush=True)
                log.write(json.dumps(entry) + "\n")
                log.flush()
            step += 1
        torch.save({"epoch": epoch, "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "config": config.to_dict()}, args.logdir / f"model_{epoch:06d}.ckpt")
        timing["epochs"].append({"epoch": epoch, "seconds": round(time.time() - epoch_started, 1)})
        print(f"epoch {epoch} done in {time.time() - epoch_started:.0f}s", flush=True)
    log.close()
    timing["total_seconds"] = round(sum(e["seconds"] for e in timing["epochs"]), 1)
    if device.type == "cuda":
        timing["peak_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        timing["gpu"] = torch.cuda.get_device_name()
    (args.logdir / "timing.json").write_text(json.dumps(timing, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
