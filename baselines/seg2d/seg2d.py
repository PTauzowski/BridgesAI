"""Per-view 2D segmentation baseline (SegFormer) on the BridgesAI baseline export.

The segmenter is fine-tuned on the 228 labeled TRAINING frames of the export (images/,
semantics/, valid_masks/) and nothing else: no held-out image or label is read during training,
and the final iteration is the model that is evaluated (no selection on the 60 validation views).

At test time it labels any directory of images. Two uses in the paper:

  oracle input    the real held-out photographs (scripts/export_heldout_photos.py). This is
                  an upper reference "with the photo", NOT a competitor on the novel-view task.
  render input    a novel-view method's RGB renders (ours, nerfacto). This asks whether 3D
                  semantics add anything over segmenting the rendered image.

Training recipe follows the SegFormer ADE20K schedule (Xie et al. 2021, mmseg config):
AdamW lr 6e-5, weight decay 0.01, head lr x10, linear warm-up 1500 iterations, poly decay power
1.0, random resize 0.5-2.0, 640x640 random crop, horizontal flip. Only the iteration count is
scaled to the 228-image training set (--iters); it is fixed before any run and never tuned on
validation views.
"""

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IGNORE_INDEX = 255
NUM_CLASSES = 5
CLASS_NAMES = ("background", "deck", "stay_cable", "tower", "foundation")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
DEFAULT_MODEL = "nvidia/segformer-b5-finetuned-ade-640-640"
# The safetensors conversion (Hub PR 3): tensors identical to pytorch_model.bin on main. transformers
# refuses .bin weights on torch < 2.6, and .venv_prod has 2.5.1.
DEFAULT_REVISION = "f4c8e8f5b581b6bc8ed5208e4bd139d95f65610f"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_labeled_frames(export_dir: Path) -> list:
    """[(frame_id, rgb uint8 [H,W,3], target uint8 [H,W] with 255 outside the valid mask)]."""
    export_dir = Path(export_dir)
    meta = json.loads((export_dir / "transforms.json").read_text())
    frames = []
    for frame in meta["frames"]:
        if not frame.get("labeled"):
            continue
        rgb = np.asarray(Image.open(export_dir / frame["file_path"]).convert("RGB"), dtype=np.uint8)
        target = np.asarray(Image.open(export_dir / frame["semantic_path"]), dtype=np.uint8).copy()
        valid = np.asarray(Image.open(export_dir / frame["mask_path"]), dtype=np.uint8) > 127
        if target.shape != rgb.shape[:2] or valid.shape != rgb.shape[:2]:
            raise ValueError(f"frame {frame['frame_id']}: image, labels and mask differ in size")
        if target.max() >= NUM_CLASSES:
            raise ValueError(f"frame {frame['frame_id']}: class id {target.max()} >= {NUM_CLASSES}")
        target[~valid] = IGNORE_INDEX
        frames.append((int(frame["frame_id"]), rgb, target))
    if not frames:
        raise ValueError(f"no labeled frames in {export_dir}/transforms.json")
    return frames


def normalize(rgb_u8: torch.Tensor) -> torch.Tensor:
    """[B,3,H,W] uint8 -> ImageNet-normalized float."""
    x = rgb_u8.float() / 255.0
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)


def random_sample(rgb: np.ndarray, target: np.ndarray, crop: int, rng: np.random.Generator,
                  scale_range=(0.5, 2.0)) -> tuple:
    """mmseg-style RandomResize(ratio 0.5-2.0) + RandomCrop + RandomFlip; pads with ignore."""
    h, w = target.shape
    s = rng.uniform(*scale_range)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float()
    x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)[0].round().clamp(0, 255).byte()
    y = torch.from_numpy(target)[None, None].float()
    y = F.interpolate(y, size=(nh, nw), mode="nearest")[0, 0].byte()
    ph, pw = max(0, crop - nh), max(0, crop - nw)
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), value=0)
        y = F.pad(y, (0, pw, 0, ph), value=IGNORE_INDEX)
    hh, ww = y.shape
    top, left = int(rng.integers(0, hh - crop + 1)), int(rng.integers(0, ww - crop + 1))
    x, y = x[:, top:top + crop, left:left + crop], y[top:top + crop, left:left + crop]
    if rng.random() < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    return x.contiguous(), y.contiguous()


def poly_lr(step: int, total: int, base: float, warmup: int, warmup_ratio: float = 1e-6, power: float = 1.0) -> float:
    if step < warmup:
        k = (1 - step / warmup) * (1 - warmup_ratio)
        return base * (1 - k)
    return base * (1 - step / total) ** power


def build_model(model_name: str, num_classes: int = NUM_CLASSES):
    from transformers import SegformerForSemanticSegmentation
    return SegformerForSemanticSegmentation.from_pretrained(
        model_name, revision=DEFAULT_REVISION if model_name == DEFAULT_MODEL else None,
        num_labels=num_classes, ignore_mismatched_sizes=True,
        id2label=dict(enumerate(CLASS_NAMES)), label2id={n: i for i, n in enumerate(CLASS_NAMES)},
        semantic_loss_ignore_index=IGNORE_INDEX)


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """logits [B,C,h,w] at 1/4 resolution are upsampled to the label size (as SegFormer does)."""
    up = F.interpolate(logits.float(), size=target.shape[-2:], mode="bilinear", align_corners=False)
    valid = target != IGNORE_INDEX
    if not valid.any():
        return up.sum() * 0.0
    return F.cross_entropy(up, target.long(), ignore_index=IGNORE_INDEX)


def train(export_dir: Path, output_dir: Path, seed: int, iters: int, batch_size: int, crop: int = 640,
          lr: float = 6e-5, weight_decay: float = 0.01, head_lr_mult: float = 10.0, warmup: int = 1500,
          model_name: str = DEFAULT_MODEL, device: str = "cuda", amp: bool = True, log_every: int = 50,
          model=None) -> dict:
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    frames = load_labeled_frames(export_dir)
    model = (model if model is not None else build_model(model_name)).to(device).train()

    head, body = [], []
    for name, p in model.named_parameters():
        (head if name.startswith("decode_head") else body).append(p)
    optimizer = torch.optim.AdamW([{"params": body, "lr": lr, "base_lr": lr},
                                   {"params": head, "lr": lr * head_lr_mult, "base_lr": lr * head_lr_mult}],
                                  lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999))
    rng = np.random.default_rng(seed)
    use_amp = amp and device.startswith("cuda")
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    log, t0 = [], time.time()
    for step in range(iters):
        for group in optimizer.param_groups:
            group["lr"] = poly_lr(step, iters, group["base_lr"], warmup)
        batch = [random_sample(rgb, target, crop, rng) for _, rgb, target in
                 (frames[i] for i in rng.integers(0, len(frames), size=batch_size))]
        x = normalize(torch.stack([b[0] for b in batch]).to(device))
        y = torch.stack([b[1] for b in batch]).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(pixel_values=x).logits
        loss = segmentation_loss(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % log_every == 0 or step == iters - 1:
            log.append({"step": step, "loss": float(loss.item()), "lr": optimizer.param_groups[0]["lr"],
                        "elapsed_s": time.time() - t0})
            print(f"step {step:6d}/{iters} loss {loss.item():.4f}", flush=True)
    train_s = time.time() - t0
    model.save_pretrained(output_dir / "model")
    record = {
        "method": "segformer_2d", "model_name": model_name, "seed": seed, "iters": iters, "batch_size": batch_size,
        "crop": crop, "lr": lr, "head_lr_mult": head_lr_mult, "weight_decay": weight_decay, "warmup": warmup,
        "amp_bf16": use_amp, "train_frames": [f for f, _, _ in frames], "num_train_frames": len(frames),
        "train_time_s": train_s,
        "peak_vram_gib": (torch.cuda.max_memory_allocated() / 2**30) if device.startswith("cuda") else None,
        "model_selection": "final iteration; no validation view is read",
        "log": log,
    }
    (output_dir / "train_record.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


@torch.no_grad()
def predict_image(model, rgb: np.ndarray, device: str = "cuda") -> np.ndarray:
    """Whole-image inference at full resolution -> [H,W] uint8 class ids."""
    x = normalize(torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device))
    logits = model(pixel_values=x).logits
    logits = F.interpolate(logits.float(), size=rgb.shape[:2], mode="bilinear", align_corners=False)
    return logits.argmax(1)[0].byte().cpu().numpy()


def predict_dir(checkpoint_dir: Path, images_dir: Path, output_dir: Path, pattern: str = "{frame_id}.png",
                frame_ids=None, device: str = "cuda", model=None) -> dict:
    from transformers import SegformerForSemanticSegmentation
    images_dir, output_dir = Path(images_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if model is None:
        model = SegformerForSemanticSegmentation.from_pretrained(Path(checkpoint_dir) / "model")
    model = model.to(device).eval()
    if frame_ids is None:
        frame_ids = sorted(int(p.stem) for p in images_dir.glob("*.png") if p.stem.isdigit())
    times = {}
    for fid in frame_ids:
        rgb = np.asarray(Image.open(images_dir / pattern.format(frame_id=fid)).convert("RGB"), dtype=np.uint8)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t = time.time()
        labels = predict_image(model, rgb, device)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        times[fid] = time.time() - t
        Image.fromarray(labels, mode="L").save(output_dir / f"{fid}.png")
    record = {"checkpoint": str(checkpoint_dir), "images_dir": str(images_dir), "num_views": len(frame_ids),
              "frame_ids": list(frame_ids), "per_view_time_s": times,
              "mean_view_time_s": float(np.mean(list(times.values()))) if times else math.nan}
    (output_dir / "predict_record.json").write_text(json.dumps(record, indent=2) + "\n")
    return record
