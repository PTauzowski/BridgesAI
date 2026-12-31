"""Content-addressed inventory of raw dataset files.

Implements docs/STAGE1_IMPLEMENTATION_SPEC.md section 6.1. Never overwrites or
mutates raw files; only inventories and hashes them.
"""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class FileRecord:
    relative_path: str
    size_bytes: int
    sha256: str
    role: str
    frame_id: Optional[int]


@dataclass(frozen=True)
class DatasetManifest:
    root: str
    files: tuple  # tuple[FileRecord, ...], sorted by relative_path
    sha256: str
    issues: tuple  # tuple[str, ...]: unreadable file, duplicate frame ID, case collision


def _parse_frame_id(stem: str) -> Optional[int]:
    try:
        return int(stem)
    except ValueError:
        return None


def build_manifest(root: Path, images_dir: str, annotations_dir: str, unlabeled_images_dir: str, colmap_dir: str) -> DatasetManifest:
    root = Path(root)
    records = []
    issues = []
    seen_lower = {}

    def add_directory(subdir: str, role: str, parse_frame_id: bool) -> None:
        dir_path = root / subdir
        if not dir_path.is_dir():
            issues.append(f"missing directory: {dir_path}")
            return
        for path in sorted(dir_path.iterdir()):
            if not path.is_file():
                continue
            try:
                data = path.read_bytes()
            except OSError as exc:
                issues.append(f"unreadable file {path}: {exc}")
                continue
            rel = str(path.relative_to(root))
            lower_key = rel.lower()
            if lower_key in seen_lower:
                issues.append(f"case-colliding filename: {rel!r} vs {seen_lower[lower_key]!r}")
            seen_lower[lower_key] = rel
            frame_id = _parse_frame_id(path.stem) if parse_frame_id else None
            records.append(
                FileRecord(
                    relative_path=rel,
                    size_bytes=len(data),
                    sha256=hashlib.sha256(data).hexdigest(),
                    role=role,
                    frame_id=frame_id,
                )
            )

    add_directory(images_dir, "labeled_image", parse_frame_id=True)
    add_directory(annotations_dir, "annotation", parse_frame_id=True)
    add_directory(unlabeled_images_dir, "unlabeled_image", parse_frame_id=True)
    add_directory(colmap_dir, "camera_parameters", parse_frame_id=False)

    for role in ("labeled_image", "annotation", "unlabeled_image"):
        ids = [r.frame_id for r in records if r.role == role and r.frame_id is not None]
        for frame_id, count in Counter(ids).items():
            if count > 1:
                issues.append(f"duplicate frame ID {frame_id} within role {role}")

    records = tuple(sorted(records, key=lambda r: r.relative_path))
    canonical = "\n".join(f"{r.relative_path}:{r.sha256}" for r in records)
    manifest_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return DatasetManifest(root=str(root), files=records, sha256=manifest_hash, issues=tuple(issues))


def write_manifest(manifest: DatasetManifest, path: Path) -> None:
    payload = {
        "root": manifest.root,
        "sha256": manifest.sha256,
        "issues": list(manifest.issues),
        "files": [
            {
                "relative_path": r.relative_path,
                "size_bytes": r.size_bytes,
                "sha256": r.sha256,
                "role": r.role,
                "frame_id": r.frame_id,
            }
            for r in manifest.files
        ],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
    tmp.replace(path)
