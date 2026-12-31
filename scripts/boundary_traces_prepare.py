#!/usr/bin/env python
r"""Blind-coded renders for tracing deck and tower edges by hand (Section 4.5). CPU only.

    python scripts/boundary_traces_prepare.py --maps <dir of render_views.py maps> --camera-distance <camera_to_member_m.json> \
        --split splits/stage1_primary.json --out <dir> --key-out <trace_key.csv>

View choice, fixed before any trace or score is seen; first split, the 60 held-out views, seed 29, near 0.2:
  distance  camera-to-structure distance of the view = 5th percentile of the view depth of the opaque structural
            Gaussians of the joint model seed 29 (scripts/render_views.py member_distances; geometry only).
  groups    near: distance below the 1/3 quantile over the 60 views; far: above the 2/3 quantile.
  eligible  annotated deck >= 40,000 px and tower >= 15,000 px (both clearly visible), and no frame within 3 frame
            numbers of a view already chosen (neighbouring frames are near duplicates).
  choice    near: the closest eligible views; far: the farthest eligible views; 3 per group, and each group must hold
            at least one interpolation and one extrapolation view (if the first three are all of one set, the third is
            replaced by the closest/farthest eligible view of the other set).
Images: the clean renders of the RGB model and the joint model (`<frame>_rgb.png`, native 1320 x 989, no
overlays), copied unchanged under blind codes K01..K12. The order is shuffled with random.Random(20261228) and
reshuffled until the two renders of one view are not adjacent. The key (code -> view, set, model, group, distance)
is written to a separate file, so that the person who traces does not see it.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import statistics
import struct
from pathlib import Path

DECK_MIN, TOWER_MIN, GAP = 40000, 15000, 3


def png_size(p):
    with open(p, "rb") as f:
        h = f.read(24)
    return struct.unpack(">II", h[16:24])


def choose(cands, far):
    cands = sorted(cands, key=lambda r: -r["distance_m"] if far else r["distance_m"])
    out = []
    for r in cands:
        if all(abs(r["frame"] - o["frame"]) > GAP for o in out):
            out.append(r)
        if len(out) == 3:
            break
    if len({r["set"] for r in out}) < 2:
        other = next(r for r in cands if r["set"] != out[0]["set"] and all(abs(r["frame"] - o["frame"]) > GAP for o in out[:2]))
        out[2] = other
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=Path, required=True)
    ap.add_argument("--camera-distance", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--key-out", type=Path, required=True)
    a = ap.parse_args()
    md = json.loads(a.camera_distance.read_text())
    sp = json.loads(a.split.read_text())
    sets = sp.get("sets", sp)
    held = [("val_interpolation", f) for f in sets["val_interpolation"]] + [("val_extrapolation", f) for f in sets["val_extrapolation"]]
    rows = []
    for s, f in held:
        cp = sp["frames"][str(f)]["class_pixels"]
        rows.append({"frame": f, "set": s, "distance_m": md[str(f)]["structure"], "deck_px": int(cp["1"]), "tower_px": int(cp["3"])})
    q1, q2 = statistics.quantiles([r["distance_m"] for r in rows], n=3)
    ok = lambda r: r["deck_px"] >= DECK_MIN and r["tower_px"] >= TOWER_MIN
    near = choose([r for r in rows if r["distance_m"] < q1 and ok(r)], far=False)
    far = choose([r for r in rows if r["distance_m"] > q2 and ok(r)], far=True)
    items = [dict(r, group=g, model=m) for g, grp in (("near", near), ("far", far)) for r in grp for m in ("rgb", "joint")]
    rnd = random.Random(20261228)
    while True:
        rnd.shuffle(items)
        if all(items[i]["frame"] != items[i + 1]["frame"] for i in range(len(items) - 1)):
            break
    img = a.out / "images"
    img.mkdir(parents=True, exist_ok=True)
    key = []
    for k, it in enumerate(items, 1):
        code = f"K{k:02d}"
        src = a.maps / f"{it['model']}_s29" / f"{it['frame']}_rgb.png"
        assert png_size(src) == (1320, 989), (src, png_size(src))
        shutil.copyfile(src, img / f"{code}.png")
        key.append({"code": code, "frame": it["frame"], "set": it["set"], "model": it["model"], "seed": 29, "near_plane": 0.2,
                    "group": it["group"], "camera_to_structure_m": f"{it['distance_m']:.1f}", "deck_px": it["deck_px"],
                    "tower_px": it["tower_px"], "source": f"{it['model']}_s29/{it['frame']}_rgb.png"})
    man = {"id": "boundary_traces_v1", "images": [{"code": k["code"], "file": f"images/{k['code']}.png"} for k in key]}
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    for p in [a.key_out]:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, list(key[0]), lineterminator="\n"); w.writeheader(); w.writerows(key)
    print(f"near < {q1:.1f} m, far > {q2:.1f} m (1/3 and 2/3 quantiles of 60 views)")
    for g, grp in (("near", near), ("far", far)):
        print(g, [(r["frame"], r["set"], round(r["distance_m"]), r["deck_px"], r["tower_px"]) for r in grp])


if __name__ == "__main__":
    main()
