#!/usr/bin/env python
"""Rendering time of every method under one protocol (Section 3.14, Table 17). Run it with each method's environment.

    python scripts/time_rendering.py --method ours --out <dir>
    python scripts/time_rendering.py --method ns --ns-config <config.yml> --label nerfacto --out <dir>
    python scripts/time_rendering.py --method gg --gg-root <Gaussian Grouping> --model-dir <run>/model --out <dir>

Protocol (identical for every method): the GPU must be idle (no other process, utilisation 0 %) when a method starts,
otherwise the script waits; the same 10 held-out views (the first 5 interpolation and first 5 extrapolation frames of
eval_cameras.json) at 1320 x 989; 10 warm-up renders; 50 timed renders (the 10 views 5 times);
torch.cuda.synchronize() before starting and before stopping each clock; two timings per render:
  model_only  = the forward render on the GPU, outputs left on the GPU (semantic methods: RGB and class map);
  with_png    = model_only + copy to the host + 8-bit conversion + writing the RGB (and label) PNG to a temporary
                folder.
Loading the data and the model is excluded. Reported: mean and standard deviation per view (s) and the machine.
Ours: near plane 0.2. nerfstudio: its default ray bound. Gaussian Grouping: its own renderer (near plane 0.2).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from paths import EXPORT, checkpoint  # noqa: E402

EVAL_CAMERAS = EXPORT / "eval_cameras.json"
WARMUP, TIMED, NVIEWS = 10, 50, 10


def frames():
    data = json.loads(EVAL_CAMERAS.read_text())
    out = []
    for s in ("val_interpolation", "val_extrapolation"):
        rows = sorted(data["subsets"][s], key=lambda f: int(f["frame_id"]))[:NVIEWS // 2]
        out += [dict(r, subset=s) for r in rows]
    return out


def gpu_idle_wait():
    while True:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.strip().splitlines()
        apps = [a.strip() for a in subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                                  capture_output=True, text=True).stdout.split() if a.strip()]
        apps = [a for a in apps if a != str(os.getpid())]  # this process already holds its model on the GPU
        if q and int(q[0]) == 0 and not apps:
            return {"gpu_util_at_start": int(q[0]), "compute_apps_at_start": 0}
        time.sleep(30)


def machine():
    cpu = subprocess.run(["bash", "-c", "lscpu | grep -E 'Model name|^CPU\\(s\\)'"], capture_output=True, text=True).stdout
    mem = subprocess.run(["bash", "-c", "free -g | awk '/Mem/{print $2}'"], capture_output=True, text=True).stdout.strip()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return {"cpu": " ".join(cpu.split()), "ram_gib": mem, "gpu": gpu, "python": platform.python_version()}


def run(label, render_fn, to_host_fn, out_dir):
    import torch
    from PIL import Image
    idle = gpu_idle_wait()
    tmp = Path(tempfile.mkdtemp(prefix="time_rendering_"))
    n = len(render_fn.views)
    for i in range(WARMUP):
        render_fn(i % n)
    torch.cuda.synchronize()
    t_model, t_png = [], []
    for i in range(TIMED):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = render_fn(i % n)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        imgs = to_host_fn(out)
        for k, im in enumerate(imgs):
            Image.fromarray(im).save(tmp / f"{i}_{k}.png")
        t2 = time.perf_counter()
        t_model.append(t1 - t0); t_png.append(t2 - t0)
    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()
    rec = {"label": label, "views": render_fn.views, "warmup": WARMUP, "timed": TIMED,
           "model_only_s": {"mean": statistics.fmean(t_model), "sd": statistics.stdev(t_model)},
           "with_png_s": {"mean": statistics.fmean(t_png), "sd": statistics.stdev(t_png)},
           "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30, **idle}
    print(json.dumps({k: rec[k] for k in ("label", "model_only_s", "with_png_s")}), flush=True)
    return rec


def ours(a):
    sys.path.insert(0, str(REPO / "src"))
    import dataclasses
    import torch
    from icshm.data.dataset import load_dataset
    from icshm.geometry.cameras import apply_scene_transform, normalize_scene
    from icshm.model.backend import rasterize_rgb
    from icshm.model.gaussian_model import GaussianModel
    from icshm.model.semantic_render import rasterize_semantic, semantic_class_ids
    from icshm.utils.config import DatasetConfig, RgbTrainConfig, load_config, resolve_config
    ck = {k: checkpoint(f"{k}_s29") for k in ("plain", "rgb", "joint")}
    ds = load_dataset(resolve_config(load_config(REPO / "configs/dataset/icshm2026.yaml", DatasetConfig)))
    tr = normalize_scene(ds.cameras.cameras)
    fr = frames(); ids = [int(f["frame_id"]) for f in fr]
    cams = [apply_scene_transform(ds.cameras.cameras[f], tr) for f in ids]
    backend = dataclasses.replace(resolve_config(load_config(REPO / "configs/train/project_rgb_pr4g_seed29.yaml", RgbTrainConfig)).backend,
                                  near_plane=0.2)
    dev = torch.device("cuda")
    models, logits = {}, None
    for k, p in ck.items():
        c = torch.load(p, map_location="cpu", weights_only=False)
        models[k] = GaussianModel.from_state_dict({n: v.to(dev) for n, v in c["model_state"].items()})
        if k == "joint":
            logits = c["semantic_state"]["logits"].to(dev)
    sh = backend.sh_degree_max

    def rgb(m, cam):
        return rasterize_rgb(m, cam, backend, sh_degree_active=sh).rgb

    def sem(m, cam):
        return semantic_class_ids(rasterize_semantic(m, logits, cam, backend, temperature=1.0, probability_epsilon=1e-8).probabilities)

    def host(out):
        res = []
        for t in out:
            x = t.detach()
            res.append((x.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8) if x.dtype.is_floating_point else x.to(torch.uint8).cpu().numpy())
        return res
    specs = {"plain 3DGS (RGB only)": lambda i: (rgb(models["plain"], cams[i]),),
             "RGB model": lambda i: (rgb(models["rgb"], cams[i]),),
             "joint model (RGB + labels)": lambda i: (rgb(models["joint"], cams[i]), sem(models["joint"], cams[i])),
             "two-model system (RGB model + joint-model labels)": lambda i: (rgb(models["rgb"], cams[i]), sem(models["joint"], cams[i]))}
    recs = []
    with torch.no_grad():
        for label, fn in specs.items():
            fn.views = ids
            recs.append(run(label, fn, host, a.out))
    return recs


def ns(a):
    import torch
    from nerfstudio.utils.eval_utils import eval_setup
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baselines/nerfstudio"))
    import render_eval as re_
    config, pipeline, _, _ = eval_setup(a.ns_config, test_mode="inference")
    pipeline.eval()
    dpo = pipeline.datamanager.train_dataparser_outputs
    T = dpo.dataparser_transform.cpu().numpy().astype(np.float64); sc = float(dpo.dataparser_scale)
    fr = frames()
    cams = [re_.build_camera(f, re_.to_nerfstudio_c2w(f["transform_matrix"], T, sc)).to(pipeline.device) for f in fr]

    def fn(i):
        o = pipeline.model.get_outputs_for_camera(cams[i])
        return (o["rgb"],) + ((o["semantics"].argmax(dim=-1),) if "semantics" in o else ())
    fn.views = [int(f["frame_id"]) for f in fr]

    def host(out):
        return [(out[0].clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)] + [t.to(torch.uint8).cpu().numpy() for t in out[1:]]
    with torch.no_grad():
        return [run(a.label, fn, host, a.out)]


def gg(a):
    import torch
    sys.path.insert(0, str(a.gg_root.resolve()))
    sys.path.insert(0, str(REPO / "baselines/gaussian_grouping"))
    import render_eval as ge
    from types import SimpleNamespace
    from gaussian_renderer import render
    from scene.gaussian_model import GaussianModel
    it = ge.latest_iteration(a.model_dir); d = a.model_dir / "point_cloud" / f"iteration_{it}"
    with torch.no_grad():
        g = GaussianModel(3); g.load_ply(str(d / "point_cloud.ply"))
        cls = torch.nn.Conv2d(g.num_objects, 5, kernel_size=1).cuda()
        cls.load_state_dict(torch.load(d / "classifier.pth", map_location="cuda", weights_only=True)); cls.eval()
        pipe = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
        bg = torch.zeros(3, dtype=torch.float32, device="cuda")
        fr = frames(); cams = [ge.EvalCamera(f) for f in fr]

        def fn(i):
            o = render(cams[i], g, pipe, bg)
            return o["render"], torch.argmax(cls(o["render_object"]), dim=0)
        fn.views = [int(f["frame_id"]) for f in fr]

        def host(out):
            return [(out[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8), out[1].to(torch.uint8).cpu().numpy()]
        return [run(a.label or "Gaussian Grouping", fn, host, a.out)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=("ours", "ns", "gg"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--ns-config", type=Path)
    ap.add_argument("--gg-root", type=Path)
    ap.add_argument("--model-dir", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    recs = {"ours": ours, "ns": ns, "gg": gg}[a.method](a)
    name = a.method if a.method == "ours" else (a.label or a.method).replace(" ", "_")
    (a.out / f"timing_{name}.json").write_text(json.dumps({"protocol": __doc__.split("Protocol")[1].strip(), "machine": machine(),
                                                           "results": recs}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
