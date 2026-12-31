"""Seeding and provenance capture.

Implements docs/STAGE1_IMPLEMENTATION_SPEC.md section 6.19. If the workspace
is not a git repository, `capture_metadata` records `UNVERSIONED` for the
commit fields (spec section 11) instead of raising -- but such a run is
explicitly not eligible as a final Stage 1 comparison until corrected.
"""

import json
import platform
import random
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Optional

import numpy as np
import torch


@dataclass(frozen=True)
class SeedState:
    seed: int
    deterministic: bool


def seed_everything(seed: int, deterministic: bool = True) -> SeedState:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    return SeedState(seed=seed, deterministic=deterministic)


def _run_git(args: list, cwd: Path) -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def git_provenance(repo_root: Path) -> dict:
    """Returns {"commit": ..., "dirty": ...}; UNVERSIONED commit if not a git repo."""
    repo_root = Path(repo_root)
    inside = _run_git(["rev-parse", "--is-inside-work-tree"], repo_root)
    if inside != "true":
        return {"commit": "UNVERSIONED", "dirty": None}
    commit = _run_git(["rev-parse", "HEAD"], repo_root) or "UNVERSIONED"
    status = _run_git(["status", "--porcelain"], repo_root)
    dirty = bool(status) if status is not None else None
    return {"commit": commit, "dirty": dirty}


def environment_versions() -> dict:
    packages = ["numpy", "pillow", "pyyaml", "torch", "lpips", "scipy", "pytest"]
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = None
    versions["python"] = platform.python_version()
    versions["gsplat"] = "NOT_INSTALLED_NO_LOCAL_CUDA"  # see PROJECT_READINESS_1_REPORT.md
    return versions


def hardware_summary() -> dict:
    cuda_available = torch.cuda.is_available()
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cuda_available": cuda_available,
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
        "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
    }


def capture_metadata(context: dict, repo_root: Path) -> dict:
    """context: run-specific fields (protocol_id, config_hash, dataset_manifest_sha256, ...)."""
    metadata = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_provenance(repo_root),
        "dependencies": environment_versions(),
        "hardware": hardware_summary(),
    }
    metadata.update(context)
    return metadata


def write_metadata_atomic(metadata: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(metadata, indent=2, sort_keys=True, default=str))
    tmp.replace(path)
