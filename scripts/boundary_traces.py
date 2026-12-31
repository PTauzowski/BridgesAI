#!/usr/bin/env python
"""Do the RGB model and the joint model show the same deck and tower edges as the predicted labels? (Section 4.5)
CPU only. Maps: output of `render_views.py maps`.

  manual   traces drawn by hand on the blind-coded renders prepared by scripts/boundary_traces_prepare.py:
    python scripts/boundary_traces.py manual --traces <traces.json> --key <trace_key.csv> --maps <dir> --out <file.tsv>
  auto     edges found automatically, all 60 held-out views and three seeds:
    python scripts/boundary_traces.py auto --maps <dir> --camera-distance <camera_to_member_m.json> --out <file.tsv>
  figs     overlays of traces and predicted contours:
    python scripts/boundary_traces.py figs --mode auto|manual --maps <dir> --out <dir> [--traces ... --key ...]

Format of the manual traces (JSON): {"format": "boundary_traces_v1", "traces": [{"image": "K01", "cls": "deck" or
"tower", "uncertain": false, "points": [[x, y], ...]}, ...]}, with the points of a polyline in image pixels.
--camera-distance is camera_to_member_m.json of `render_views.py nearplane` (distances per view in metres).

Definitions (pixels of the 1320 x 989 undistorted image):
  predicted contour   for class c (deck = 1, tower = 3): the pixels of the joint model's rendered label map of the same
                      seed and view (near plane 0.2) that carry c and have a 4-neighbour inside the image with
                      another label. The same contour serves the traces on the RGB render and on the joint render.
  trace samples       manual: points every 1 px along each polyline (linear between vertices), rounded to pixels;
                      automatic: the label-free edge pixels of scripts/edge_recall.py (Canny of the
                      render and skeleton of the depth-gradient edges) lying within 10 px of the annotated deck or
                      tower boundary (the annotation only selects which edges count, as a human tracing deck and tower
                      edges would; the class is that of the nearest annotated boundary).
  (i) distance        from each trace sample to the nearest predicted-contour pixel of the same class; median and
                      95th percentile per class, render (RGB / joint) and distance group; traced length in px.
  (ii) missing        missing_contour_share: share of predicted-contour pixels of the class with no trace sample
                      within 10 px; unmatched_trace_share: share of trace samples with no predicted contour of the
                      class within 10 px. Reported separately from (i).
  junction columns    the tracing instruction says to trace the edge where deck meets tower only once. In
                      missing_contour_share_junction a predicted-contour pixel of class c also counts as covered when it
                      lies on the deck/tower interface (a pixel of the other of the two classes within 2 px) and a trace
                      sample of the OTHER class is within 10 px. In unmatched_trace_share_junction a trace sample also
                      counts as matched when a predicted contour of either class is within 10 px and the sample lies
                      within 10 px of the deck/tower interface. The strict columns are kept.
  neighbour split     contour_share_next_to_* and missing_share_next_to_*: the predicted contour of class c and its
                      strictly missing part, by the class on the other side of the contour (priority: the other of
                      deck/tower, cable, foundation, background). Edges against cable and foundation were not to be
                      traced (by instruction), so their missing part is expected.
  uncertain modes     uncertain = no: certain lines only; yes: lines flagged uncertain only (distances only);
                      all: both together (distances and missing).
  (iii) RGB vs joint  distance from the samples on the RGB render to the nearest sample of the same class on the joint
                      render of the same view (and the reverse), median and 95th percentile.
  groups              near / far by the camera-to-structure distance (1/3 and 2/3 quantiles over the 60 views; the
                      key file gives the group for the manual set); `mid` only in the automatic run; `all`.
Manual polylines flagged "uncertain" are scored in separate rows (uncertain = yes).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
CLS = {"deck": 1, "tower": 3}
TOL = 10


def contour(lab, c):
    m = lab == c
    b = np.zeros_like(m)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        sh = np.zeros_like(m)
        ys = slice(max(dy, 0), m.shape[0] + min(dy, 0)); yd = slice(max(-dy, 0), m.shape[0] + min(-dy, 0))
        xs = slice(max(dx, 0), m.shape[1] + min(dx, 0)); xd = slice(max(-dx, 0), m.shape[1] + min(-dx, 0))
        sh[yd, xd] = m[ys, xs] != m[yd, xd]  # neighbour differs (inside the image only)
        b |= sh
    return m & b


def edt_to(mask):
    from scipy.ndimage import distance_transform_edt
    if not mask.any():
        return np.full(mask.shape, np.inf)
    return distance_transform_edt(~mask)


def sample_polyline(pts, shape):
    out = []
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        n = max(int(np.ceil(np.hypot(x1 - x0, y1 - y0))), 1)
        t = np.arange(n) / n
        out.append(np.stack([x0 + t * (x1 - x0), y0 + t * (y1 - y0)], 1))
    if pts:
        out.append(np.array([pts[-1]], float))
    p = np.concatenate(out) if out else np.zeros((0, 2))
    ix = np.clip(np.floor(p).astype(int), 0, [shape[1] - 1, shape[0] - 1])
    return ix  # (x, y) pixel indices


def stats(d):
    d = np.asarray(d, float)
    return (f"{np.median(d):.2f}", f"{np.percentile(d, 95):.2f}") if len(d) else ("", "")


def load_label(maps, seed, f):
    from PIL import Image
    return np.asarray(Image.open(maps / f"joint_s{seed}" / f"{f}_labels.png"))


def dil(m, r):
    from scipy.ndimage import binary_dilation
    return binary_dilation(m, iterations=r) if m.any() else m


NB = ("other_deck_tower", "cable", "foundation", "background")


def view_geometry(lab, region):
    """Predicted contours per class, the neighbour class of each contour pixel, the deck/tower interface."""
    H, W = lab.shape
    g = {"ct": {}, "nb": {}, "dct": {}}
    shifts = []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        nbr = np.full(lab.shape, -1, np.int16)
        ys = slice(max(dy, 0), H + min(dy, 0)); yd = slice(max(-dy, 0), H + min(-dy, 0))
        xs = slice(max(dx, 0), W + min(dx, 0)); xd = slice(max(-dx, 0), W + min(-dx, 0))
        nbr[yd, xd] = lab[ys, xs]
        shifts.append(nbr)
    for c, v in CLS.items():
        ct = contour(lab, v)
        if region is not None:
            ct &= region
        o = CLS["tower" if c == "deck" else "deck"]
        has = lambda val: np.logical_or.reduce([n == val for n in shifts])
        cat = np.full(lab.shape, 3, np.int8)                       # background unless one of the below
        cat[has(4)] = 2; cat[has(2)] = 1; cat[has(o)] = 0         # priority: other deck/tower > cable > foundation
        g["ct"][c] = ct; g["nb"][c] = cat; g["dct"][c] = edt_to(ct)
    g["iface"] = ((lab == 1) & dil(lab == 3, 2)) | ((lab == 3) & dil(lab == 1, 2))
    g["d_if"] = edt_to(g["iface"])
    g["d_any"] = np.minimum(g["dct"]["deck"], g["dct"]["tower"])
    return g


def score(items, groups_of, per_view=False):
    """items: dict(view=(seed, frame), model, cls, uncertain, samples (bool mask), lab (predicted label map),
    region (bool mask or None), group). Modes: certain lines only ("no"), uncertain only ("yes", distances only),
    both together ("all"). Returns group rows (and per-view rows when per_view)."""
    S, V = {}, {}
    for it in items:
        k = (it["view"], it["model"], it["cls"], bool(it["uncertain"]))
        S[k] = S[k] | it["samples"] if k in S else it["samples"].copy()
        V.setdefault(it["view"], {"lab": it["lab"], "region": it.get("region"), "it": it})
    geo = {v: view_geometry(d["lab"], d["region"]) for v, d in V.items()}
    z = lambda: np.zeros(next(iter(V.values()))["lab"].shape, bool)
    def smp(view, model, c, mode):
        a_, b_ = S.get((view, model, c, False)), S.get((view, model, c, True))
        if mode == "no":
            return a_ if a_ is not None else z()
        if mode == "yes":
            return b_ if b_ is not None else z()
        return (a_ if a_ is not None else z()) | (b_ if b_ is not None else z())
    acc, pv = {}, []
    models = sorted({k[1] for k in S})
    for view, g in geo.items():
        lab = V[view]["lab"]
        for model in models:
            for mode in ("no", "yes", "all"):
                for c, v in CLS.items():
                    own = smp(view, model, c, mode)
                    if mode == "yes" and not own.any():
                        continue
                    oth = smp(view, model, "tower" if c == "deck" else "deck", mode)
                    ct = g["ct"][c]
                    r = dict(n_t=int(own.sum()), d=g["dct"][c][own])
                    r["unm"] = int((r["d"] > TOL).sum())
                    r["unm_j"] = int(((r["d"] > TOL) & ~((g["d_any"][own] <= TOL) & (g["d_if"][own] <= TOL))).sum())
                    r["n_c"] = int(ct.sum())
                    if mode != "yes":
                        d_own, d_oth = edt_to(own), edt_to(oth)
                        o = CLS["tower" if c == "deck" else "deck"]
                        on_if = ct & dil(lab == o, 2)
                        miss = ct & (d_own > TOL)
                        miss_j = miss & ~(on_if & (d_oth <= TOL))
                        r["miss"], r["miss_j"] = int(miss.sum()), int(miss_j.sum())
                        r["nb_ct"] = [int((ct & (g["nb"][c] == q)).sum()) for q in range(4)]
                        r["nb_miss"] = [int((miss & (g["nb"][c] == q)).sum()) for q in range(4)]
                    it = V[view]["it"]
                    for grp in groups_of(it):
                        e = acc.setdefault((c, model, grp, mode), {"views": set(), "d": [], "n_t": 0, "unm": 0, "unm_j": 0,
                                                                  "n_c": 0, "miss": 0, "miss_j": 0, "nb_ct": [0] * 4, "nb_miss": [0] * 4})
                        if r["n_t"] or mode != "yes":
                            e["views"].add(view)
                        e["d"].append(r["d"]); e["n_t"] += r["n_t"]; e["unm"] += r["unm"]; e["unm_j"] += r["unm_j"]
                        if mode != "yes":
                            e["n_c"] += r["n_c"]; e["miss"] += r["miss"]; e["miss_j"] += r["miss_j"]
                            e["nb_ct"] = [x + y for x, y in zip(e["nb_ct"], r["nb_ct"])]
                            e["nb_miss"] = [x + y for x, y in zip(e["nb_miss"], r["nb_miss"])]
                    if per_view:
                        pv.append(row_of(c, model, f"s{view[0]}_f{view[1]}", mode, {**r, "views": {view},
                                         "d": [r["d"]], "nb_ct": r.get("nb_ct"), "nb_miss": r.get("nb_miss")}))
    rows = [row_of(c, m, grp, mode, e) for (c, m, grp, mode), e in sorted(acc.items())]
    # (iii) RGB render vs joint render, same view and class, certain lines
    for c in CLS:
        for grp in sorted({x for it in items for x in groups_of(it)}):
            for a_, b_ in (("rgb", "joint"), ("joint", "rgb")):
                d, nv = [], 0
                for view in geo:
                    if grp not in groups_of(V[view]["it"]):
                        continue
                    A_, B_ = smp(view, a_, c, "no"), smp(view, b_, c, "no")
                    if not A_.any() or not B_.any():
                        continue
                    nv += 1; d += list(edt_to(B_)[A_])
                med, p95 = stats(d)
                rows.append({"part": "iii", "class": c, "render": f"{a_}_to_{b_}", "group": grp, "uncertain": "no",
                             "views": nv, "traced_px": len(d), "median_px": med, "p95_px": p95})
    return rows, pv


def row_of(c, model, grp, mode, e):
    d = np.concatenate(e["d"]) if e["d"] else np.zeros(0)
    med, p95 = stats(d)
    f = lambda x, y: f"{x / y:.4f}" if y else ""
    r = {"part": "i_ii", "class": c, "render": model, "group": grp, "uncertain": mode, "views": len(e["views"]),
         "traced_px": e["n_t"], "median_px": med, "p95_px": p95, "unmatched_trace_share": f(e["unm"], e["n_t"]),
         "unmatched_trace_share_junction": f(e["unm_j"], e["n_t"])}
    if mode != "yes" and e.get("nb_ct") is not None:
        r.update(contour_px=e["n_c"], missing_contour_share=f(e["miss"], e["n_c"]),
                 missing_contour_share_junction=f(e["miss_j"], e["n_c"]))
        for q, name in enumerate(NB):
            r[f"contour_share_next_to_{name}"] = f(e["nb_ct"][q], e["n_c"])
            r[f"missing_share_next_to_{name}"] = f(e["nb_miss"][q], e["n_c"])
    return r


COLS = (["part", "class", "render", "group", "uncertain", "views", "traced_px", "median_px", "p95_px", "contour_px",
         "missing_contour_share", "missing_contour_share_junction", "unmatched_trace_share", "unmatched_trace_share_junction"]
        + [f"contour_share_next_to_{n}" for n in NB] + [f"missing_share_next_to_{n}" for n in NB])


def write(rows, path, note):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        f.write(f"# {note}\n")
        w = csv.DictWriter(f, COLS, delimiter="\t", restval="", lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print(open(path).read())


def cmd_manual(a):
    tr = a.traces
    data = json.loads(tr.read_text())
    assert data.get("format") == "boundary_traces_v1", data.get("format")
    key = {r["code"]: r for r in csv.DictReader(open(a.key))}
    shape = (989, 1320)
    acc = {}
    excl = {int(x) for x in a.exclude_frames.split(",")} if a.exclude_frames else set()
    for t in data["traces"]:
        k = key[t["image"]]
        if int(k["frame"]) in excl:
            continue
        s = (k["frame"], k["model"], t["cls"], bool(t.get("uncertain", False)))
        m = acc.setdefault(s, np.zeros(shape, bool))
        ix = sample_polyline([tuple(p) for p in t["points"]], shape)
        m[ix[:, 1], ix[:, 0]] = True
    items, labs = [], {}
    for (f, model, cls, unc), m in acc.items():
        g = next(r["group"] for r in key.values() if r["frame"] == f)
        items.append({"view": (29, int(f)), "model": model, "cls": cls, "uncertain": unc, "samples": m, "group": g,
                      "lab": labs.setdefault(int(f), load_label(a.maps, 29, int(f))), "region": None})
    rows, pv = score(items, lambda it: (it["group"], "all"), per_view=True)
    note = (f"MANUAL traces from {tr} (saved_at {data.get('saved_at')}), {len(data['traces'])} polylines"
            + (f"; frames {sorted(excl)} EXCLUDED (sensitivity check)" if excl else ""))
    write(rows, a.out, note)
    write(pv, a.out.with_name(a.out.stem + "_per_view.tsv"), note + "; one row per seed/frame, render, class, mode")


def cmd_auto(a):
    from PIL import Image
    from scipy.ndimage import distance_transform_edt
    from edge_recall import load, maps_for, traced
    ds, split = load()
    md = json.loads(a.camera_distance.read_text())
    held = list(split.val_interpolation) + list(split.val_extrapolation)
    q1, q2 = statistics.quantiles([md[str(f)]["structure"] for f in held], n=3)
    grp = lambda f: "near" if md[str(f)]["structure"] < q1 else "far" if md[str(f)]["structure"] > q2 else "mid"
    frames = [int(x) for x in a.frames.split(",")] if a.frames else held
    seeds = [int(x) for x in a.seeds.split(",")]
    items = []
    for f in frames:
        s = ds.get(f); sem = s.semantic.numpy(); valid = s.valid.numpy().astype(bool)
        from scipy.ndimage import binary_erosion
        inner = binary_erosion(valid, iterations=2)
        gtb = {c: contour(np.where(valid, sem, 255), v) & inner for c, v in CLS.items()}
        dist = {c: distance_transform_edt(~b) if b.any() else np.full(b.shape, np.inf) for c, b in gtb.items()}
        for seed in seeds:
            lab = load_label(a.maps, seed, f)
            for model in ("rgb", "joint"):
                rgb, depth = maps_for(a.maps, f"{model}_s{seed}", f)
                tex, dep = traced(rgb, depth)
                e = (tex | dep) & valid
                near_cls = np.where(dist["deck"] <= dist["tower"], "deck", "tower")
                for c in CLS:
                    smp = e & (np.minimum(dist["deck"], dist["tower"]) <= TOL) & (near_cls == c)
                    if not gtb[c].any():
                        continue
                    items.append({"view": (seed, f), "model": model, "cls": c, "uncertain": False, "samples": smp,
                                  "group": grp(f), "lab": lab, "region": inner})
        print(f"frame {f} done", flush=True)
    rows, pv = score(items, lambda it: (it["group"], "all"), per_view=bool(a.frames))
    if pv:
        write(pv, a.out.with_name(a.out.stem + "_per_view.tsv"), "AUTOMATIC edges, not manual; one row per seed/frame")
    write(rows, a.out, f"AUTOMATIC edges, not manual: label-free edges (Canny + depth-gradient skeleton) within "
                       f"{TOL} px of the annotated deck/tower boundary; frames {a.frames or 'all 60 held-out'} x seeds {a.seeds}, near 0.2; "
                       f"near < {q1:.1f} m, far > {q2:.1f} m")


def auto_samples(maps, ds, seed, f, model):
    """Automatic trace samples of one view and render (the same selection as cmd_auto)."""
    from scipy.ndimage import binary_erosion, distance_transform_edt
    from edge_recall import maps_for, traced
    s = ds.get(f); sem = s.semantic.numpy(); valid = s.valid.numpy().astype(bool)
    inner = binary_erosion(valid, iterations=2)
    gtb = {c: contour(np.where(valid, sem, 255), v) & inner for c, v in CLS.items()}
    dist = {c: distance_transform_edt(~b) if b.any() else np.full(b.shape, np.inf) for c, b in gtb.items()}
    rgb, depth = maps_for(maps, f"{model}_s{seed}", f)
    tex, dep = traced(rgb, depth)
    e = (tex | dep) & valid
    near_cls = np.where(dist["deck"] <= dist["tower"], "deck", "tower")
    return rgb, {c: e & (np.minimum(dist["deck"], dist["tower"]) <= TOL) & (near_cls == c) for c in CLS}, inner


def overlay(ax, rgb, samples, lab, zoom=None, title=None):
    import matplotlib.patches as mp
    ax.imshow(rgb)
    col = {"deck": (0.0, 0.9, 1.0), "tower": (1.0, 0.55, 0.0)}
    for c, v in CLS.items():
        cy, cx = np.nonzero(contour(lab, v))
        ax.scatter(cx, cy, s=0.15, c=[(1.0, 0.0, 1.0) if c == "deck" else (1.0, 1.0, 0.0)], lw=0, rasterized=True)
        ty, tx = np.nonzero(samples[c])
        ax.scatter(tx, ty, s=0.8, c=[col[c]], lw=0, rasterized=True)
    ax.set_xticks([]); ax.set_yticks([])
    if title:  # panel label inside the image (the figures carry no title)
        ax.text(0.01, 0.99, title, transform=ax.transAxes, fontsize=7, va="top", ha="left",
                bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=0.8))
    if zoom is not None:
        x0, y0, w, h = zoom
        ax.add_patch(mp.Rectangle((x0, y0), w, h, fill=False, ec="white", lw=0.8))
        ins = ax.inset_axes([0.6, 0.0, 0.4, 0.4])
        overlay(ins, rgb, samples, lab)
        ins.set_xlim(x0, x0 + w); ins.set_ylim(y0 + h, y0)
        for sp in ins.spines.values():
            sp.set_edgecolor("white")


def cmd_figs(a):
    """Overlay figures: a near view and a far view (RGB render | joint render, traces, the joint model's predicted
    contour of deck and tower, a zoomed inset, a legend), and the view and class with the largest median distance."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.ndimage import distance_transform_edt
    from edge_recall import load
    ds, split = load()
    tag = "automatic" if a.mode == "auto" else "manual"
    seed = 29
    if a.mode == "auto":
        views = {"near": a.near_frame, "far": a.far_frame}
        get = lambda f, m: auto_samples(a.maps, ds, seed, f, m)[:2]
    else:
        tr = a.traces
        data = json.loads(tr.read_text()); key = {r["code"]: r for r in csv.DictReader(open(a.key))}
        views = {g: min(int(r["frame"]) for r in key.values() if r["group"] == g) for g in ("near", "far")}
        from PIL import Image
        def get(f, m):
            code = next(c for c, r in key.items() if int(r["frame"]) == f and r["model"] == m)
            rgb = np.asarray(Image.open(a.maps / f"{m}_s{seed}" / f"{f}_rgb.png").convert("RGB"))
            smp = {c: np.zeros(rgb.shape[:2], bool) for c in CLS}
            for t in data["traces"]:
                if t["image"] == code and not t.get("uncertain"):
                    ix = sample_polyline([tuple(p) for p in t["points"]], rgb.shape[:2]); smp[t["cls"]][ix[:, 1], ix[:, 0]] = True
            return rgb, smp
    legend = [Line2D([], [], ls="", marker="s", color=c, label=l) for c, l in (((0.0, 0.9, 1.0), f"{tag} trace, deck"),
              ((1.0, 0.55, 0.0), f"{tag} trace, tower"), ((1.0, 0.0, 1.0), "predicted contour, deck (joint labels)"),
              ((1.0, 1.0, 0.0), "predicted contour, tower (joint labels)"))]
    worst = (-1, None)
    for g, f in views.items():
        lab = load_label(a.maps, seed, f)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
        data_ = {m: get(f, m) for m in ("rgb", "joint")}
        ty, tx = np.nonzero(contour(lab, 3))
        cy, cx = (int(np.median(ty)), int(np.median(tx))) if len(ty) else (lab.shape[0] // 2, lab.shape[1] // 2)
        zoom = (max(cx - 100, 0), max(cy - 75, 0), 200, 150)
        for ax, m in zip(axes, ("rgb", "joint")):
            overlay(ax, data_[m][0], data_[m][1], lab, zoom, f"{m.upper() if m == 'rgb' else 'joint'} render, view {f} ({g})")
        fig.legend(handles=legend, loc="lower center", ncol=4, fontsize=7, frameon=False, markerscale=1.5)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(a.out / f"overlay_{g}_view{f}_{tag}.png", dpi=200); plt.close(fig)
    # largest disagreement: median distance trace -> predicted contour over the seed-29 views of the set
    frames = list(split.val_interpolation) + list(split.val_extrapolation) if a.mode == "auto" else list(views.values())
    for f in frames:
        lab = load_label(a.maps, seed, f)
        for m in ("rgb", "joint"):
            smp = get(f, m)[1]
            for c, v in CLS.items():
                ct = contour(lab, v)
                if smp[c].sum() < 200 or not ct.any():
                    continue
                med = float(np.median(distance_transform_edt(~ct)[smp[c]]))
                if med > worst[0]:
                    worst = (med, (f, m, c))
    if worst[1]:
        f, m, c = worst[1]
        lab = load_label(a.maps, seed, f); rgb, smp = get(f, m)
        ys, xs = np.nonzero(smp[c]); d = distance_transform_edt(~contour(lab, CLS[c]))[ys, xs]
        k = int(np.argmax(d)); zoom = (max(int(xs[k]) - 100, 0), max(int(ys[k]) - 75, 0), 200, 150)
        fig, ax = plt.subplots(1, 1, figsize=(6, 4.6))
        overlay(ax, rgb, smp, lab, zoom, f"{m} render, view {f}: largest median distance ({worst[0]:.1f} px, {c})")
        fig.legend(handles=legend, loc="lower center", ncol=2, fontsize=7, frameon=False)
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.savefig(a.out / f"overlay_largest_disagreement_view{f}_{tag}.png", dpi=200); plt.close(fig)
        print("largest disagreement", worst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("manual"); m.add_argument("--traces", type=Path, required=True); m.add_argument("--key", type=Path, required=True)
    m.add_argument("--maps", type=Path, required=True); m.add_argument("--out", type=Path, required=True)
    m.add_argument("--exclude-frames", default=None, help="comma-separated frames left out (sensitivity check)")
    u = sub.add_parser("auto"); u.add_argument("--maps", type=Path, required=True); u.add_argument("--camera-distance", type=Path, required=True)
    u.add_argument("--out", type=Path, required=True)
    u.add_argument("--frames", default=None, help="comma-separated frames (default: all 60 held-out views)")
    u.add_argument("--seeds", default="17,29,43")
    fg = sub.add_parser("figs"); fg.add_argument("--mode", choices=("auto", "manual"), required=True)
    fg.add_argument("--maps", type=Path, required=True); fg.add_argument("--out", type=Path, required=True)
    fg.add_argument("--traces", type=Path); fg.add_argument("--key", type=Path)
    fg.add_argument("--near-frame", type=int, default=3); fg.add_argument("--far-frame", type=int, default=82)
    a = ap.parse_args()
    {"manual": cmd_manual, "auto": cmd_auto, "figs": cmd_figs}[a.cmd](a)


if __name__ == "__main__":
    main()
