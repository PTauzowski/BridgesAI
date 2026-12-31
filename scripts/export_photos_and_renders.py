#!/usr/bin/env python
"""SegFormer training data with rendered training views added (Section 4.7). CPU only.

    python scripts/export_photos_and_renders.py --export $EXPORT --renders <dir with <frame>.png of the labelled
        training views> --output-dir <dir>

Writes <output-dir>/transforms.json with every labelled training frame twice: the photograph (images/<frame>.png, as in
the export) and the render of the same camera by the RGB model (renders/<frame>.png), both with the class mask and the
validity mask of the frame. images/, semantics/ and valid_masks/ are links to the export, renders/ to the renders.
The export holds no held-out frame, so only training frames occur.
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--renders", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    out = a.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("images", "semantics", "valid_masks"):
        if not (out / sub).exists():
            (out / sub).symlink_to(a.export / sub)
    if not (out / "renders").exists():
        (out / "renders").symlink_to(a.renders)
    meta = json.loads((a.export / "transforms.json").read_text())
    rec = json.loads((a.export / "export_record.json").read_text())
    labelled = [f for f in meta["frames"] if f.get("labeled")]
    frames = []
    missing = []
    for f in labelled:
        fid = Path(f["file_path"]).stem
        frames.append(dict(f))
        r = dict(f)
        r["file_path"] = f"renders/{fid}.png"
        r["source"] = "render"
        if not (a.renders / f"{fid}.png").exists():
            missing.append(fid)
        frames.append(r)
    if missing:
        raise SystemExit(f"BLOCKER: renders missing for {missing[:10]}")
    meta2 = dict(meta)
    meta2["frames"] = frames
    meta2["note"] = "each labelled training frame twice: photograph and render of the RGB model (seed 29, near 0.2)"
    (out / "transforms.json").write_text(json.dumps(meta2, indent=1) + "\n")
    (out / "export_record.json").write_text(json.dumps({**rec, "with_renders": {
        "photos": len(labelled), "renders": len(labelled), "renders_dir": str(a.renders)}}, indent=1) + "\n")
    print(f"{len(frames)} training samples ({len(labelled)} photos + {len(labelled)} renders) -> {out}")


if __name__ == "__main__":
    main()
