"""SEALED exact renders: outputs the frozen renderer already produced on the A6000, for machines
without CUDA (e.g. an Apple-Silicon Mac, where gsplat cannot run and must not be emulated).

Nothing is rendered here. A sealed render is an existing PNG from a sealed run directory, read
only after its SHA-256 has been checked against that run's own manifest. Two artifact kinds:

  package            a final-submission package (WP5-E / WP5-FINAL): rgb/<stem>.png + semantic/<stem>.png,
                     exactly what the exporter wrote (RGB truncated to uint8), both output spaces
  formal_evaluation  a PR5-A2/A3/A4 formal evaluation: undistorted RGB prediction.png (rounded,
                     invalid undistortion border zeroed) for every held-out view, and semantic ids
                     only for the views that evaluator kept as `representative`

Sealed renders exist only for the RELEASED cameras those runs rendered (the 60 held-out views, plus
the renamed/interpolated rehearsal sets), keyed by released frame id. A user-supplied camera
file never matches a sealed render, because its poses are not those frames.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

PACKAGE = "package"
FORMAL_EVALUATION = "formal_evaluation"
SUBSETS = ("val_interpolation", "val_extrapolation")


class SealedRenderError(RuntimeError):
    pass


@dataclass(frozen=True)
class SealedSource:
    kind: str
    space: str
    label: str
    path: Path            # package dir, or run dir for formal_evaluation
    manifest: Path
    arm: Optional[str] = None
    channels: tuple = ("rgb", "semantic")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SealedRenders:
    def __init__(self, sources: dict, root: Path):
        """sources: model key (or "ACTIVE_WP5E") -> list of SealedSource, in preference order."""
        self.sources, self.root = sources, root
        self._manifests = {}
        self._package_index = {}

    @classmethod
    def from_registry_yaml(cls, data: dict, root: Path) -> "SealedRenders":
        sources = {}
        for key, entries in ((data or {}).get("sources") or {}).items():
            items = []
            for spec in entries:
                path = root / spec["path"]
                manifest = root / spec["manifest"] if spec.get("manifest") else path / "SHA256SUMS"
                items.append(SealedSource(kind=spec["kind"], space=spec["space"], label=spec["label"], path=path,
                                          manifest=manifest, arm=spec.get("arm"),
                                          channels=tuple(spec.get("channels") or ("rgb", "semantic"))))
            sources[key] = items
        return cls(sources, root)

    # --- manifests ---------------------------------------------------------------------------------
    def _manifest(self, path: Path) -> dict:
        if path not in self._manifests:
            if not path.is_file():
                raise SealedRenderError(f"sealed manifest missing: {path}")
            entries = {}
            for line in path.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2:
                    entries[parts[1][2:] if parts[1].startswith("./") else parts[1]] = parts[0]
            self._manifests[path] = entries
        return self._manifests[path]

    def _verified(self, source: SealedSource, file: Path) -> Path:
        relative = file.relative_to(source.manifest.parent).as_posix()
        expected = self._manifest(source.manifest).get(relative)
        if expected is None:
            raise SealedRenderError(f"{relative} is not listed in {source.manifest}; refusing an unsealed file")
        if _sha256(file) != expected:
            raise SealedRenderError(f"{file} does not match its sealed digest; refusing it")
        return file

    # --- lookup ------------------------------------------------------------------------------------
    def _package_stems(self, source: SealedSource) -> dict:
        if source.path not in self._package_index:
            metadata = self._verified(source, source.path / "metadata.json")
            views = json.loads(metadata.read_text())["views"]
            self._package_index[source.path] = {int(v["input_image_id"]): Path(v["rgb_png"]).stem for v in views}
        return self._package_index[source.path]

    def _files(self, source: SealedSource, frame_id: int) -> dict:
        files = {}
        if source.kind == PACKAGE:
            if not source.path.is_dir():
                return files
            stem = self._package_stems(source).get(int(frame_id))
            if stem is None:
                return files
            for channel in source.channels:
                candidate = source.path / channel / f"{stem}.png"
                if candidate.is_file():
                    files[channel] = candidate
        elif source.kind == FORMAL_EVALUATION:
            for subset in SUBSETS:
                rgb = source.path / "rgb_evaluation" / source.arm / subset / "renders" / str(frame_id) / "prediction.png"
                sem = (source.path / "semantic_evaluation" / source.arm / subset / "representative" / str(frame_id)
                       / "semantic_prediction_ids.png")
                if "rgb" in source.channels and rgb.is_file():
                    files["rgb"] = rgb
                if "semantic" in source.channels and sem.is_file():
                    files["semantic"] = sem
        return files

    def available(self, key: str, space: str, frame_id: int) -> dict:
        """channel -> SealedSource that can supply it (first in preference order)."""
        found = {}
        for source in self.sources.get(key, []):
            if source.space != space:
                continue
            for channel in self._files(source, frame_id):
                found.setdefault(channel, source)
        return found

    def spaces(self, key: str) -> list:
        return sorted({s.space for s in self.sources.get(key, [])})

    def load(self, key: str, space: str, frame_id: int, prefer_kind: Optional[str] = None) -> dict:
        """-> {"rgb": array|None, "semantic": array|None, "provenance": {channel: label}}. Files are
        verified against their sealed manifests before they are decoded."""
        ordered = sorted(self.sources.get(key, []), key=lambda s: (s.kind != prefer_kind) if prefer_kind else 0)
        out = {"rgb": None, "semantic": None, "provenance": {}, "kinds": {}}
        for source in ordered:
            if source.space != space:
                continue
            for channel, file in self._files(source, frame_id).items():
                if out[channel] is not None:
                    continue
                with Image.open(self._verified(source, file)) as image:
                    out[channel] = np.asarray(image).copy()
                out["provenance"][channel] = source.label
                out["kinds"][channel] = source.kind
        return out
