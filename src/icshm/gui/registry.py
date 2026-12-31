"""Read-only model registry of the inspector (configs/gui/model_registry.yaml).

GUI metadata only: it names checkpoints, their roles and where their digests were sealed. It
cannot define provenance -- every digest is checked against its sealed manifest by
`verify_against_sealed_records`, and every file is hashed again before it is loaded.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REGISTRY = REPO_ROOT / "configs/gui/model_registry.yaml"
KINDS = ("rgb_only", "semantic")


class RegistryError(ValueError):
    pass


@dataclass(frozen=True)
class ModelEntry:
    key: str
    display_name: str
    role: str
    kind: str
    source_work_package: str
    seed: int
    step: int
    checkpoint: Path
    sha256: str
    sealed_manifest: Path
    sealed_entry: str
    arm_config: Optional[Path]
    has_rgb: bool
    has_semantics: bool

    def exists(self) -> bool:
        return self.checkpoint.is_file()


@dataclass(frozen=True)
class ActiveSubmission:
    label: str
    rgb: str
    semantic: str
    coordinate_identity: Path
    freeze_document: str
    rollback: str


@dataclass(frozen=True)
class Registry:
    path: Path
    train_config: Path
    models: dict  # key -> ModelEntry, in file order
    active: ActiveSubmission
    released_colmap_dir: Path
    split: Path
    split_manifest_sha256: str
    diagnostic_shortcuts: tuple
    root: Path = REPO_ROOT
    sealed_renders: Optional[dict] = None   # raw `sealed_renders` section (icshm.gui.sealed)
    lineage: Optional[dict] = None          # model key -> Gaussian-lineage group (WP6-A index identity)
    lineage_groups: Optional[dict] = None   # group -> raw declaration (members, ancestor, evidence)

    def semantic_keys(self) -> list:
        return [k for k, m in self.models.items() if m.has_semantics]

    def rgb_keys(self) -> list:
        return [k for k, m in self.models.items() if m.has_rgb]


def _resolve(root: Path, value) -> Optional[Path]:
    return None if value is None else (root / value)


def load_registry(path=DEFAULT_REGISTRY, root: Path = REPO_ROOT) -> Registry:
    path = Path(path)
    data = yaml.safe_load(path.read_text())
    models = {}
    for key, spec in (data.get("models") or {}).items():
        try:
            kind = spec["kind"]
            if kind not in KINDS:
                raise RegistryError(f"model {key!r}: unknown kind {kind!r}")
            has_semantics = bool(spec["has_semantics"])
            if has_semantics != (kind == "semantic"):
                raise RegistryError(f"model {key!r}: kind {kind!r} contradicts has_semantics={has_semantics}")
            if has_semantics and not spec.get("arm_config"):
                raise RegistryError(f"model {key!r}: a semantic model needs its sealed arm config")
            sha = str(spec["sha256"]).lower()
            if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                raise RegistryError(f"model {key!r}: malformed sha256")
            models[key] = ModelEntry(
                key=key, display_name=spec["display_name"], role=spec["role"], kind=kind,
                source_work_package=spec["source_work_package"], seed=int(spec["seed"]), step=int(spec["step"]),
                checkpoint=root / spec["checkpoint"], sha256=sha,
                sealed_manifest=root / spec["sealed_record"]["manifest"], sealed_entry=spec["sealed_record"]["entry"],
                arm_config=_resolve(root, spec.get("arm_config")), has_rgb=bool(spec["has_rgb"]),
                has_semantics=has_semantics)
        except KeyError as exc:
            raise RegistryError(f"model {key!r}: missing field {exc}") from exc
    active_spec = data["active_submission"]
    for role, needs in (("rgb", "has_rgb"), ("semantic", "has_semantics")):
        key = active_spec[role]
        if key not in models or not getattr(models[key], needs):
            raise RegistryError(f"active submission {role} model {key!r} is not a registered model with {needs}")
    active = ActiveSubmission(label=active_spec["label"], rgb=active_spec["rgb"], semantic=active_spec["semantic"],
                              coordinate_identity=root / active_spec["coordinate_identity"],
                              freeze_document=active_spec["freeze_document"], rollback=active_spec["rollback"])
    cameras = data["cameras"]
    groups = data.get("gaussian_lineage") or {}
    lineage = {}
    for group, spec in groups.items():
        for member in spec.get("members") or ():
            if member not in models:
                raise RegistryError(f"gaussian_lineage {group!r}: unknown model {member!r}")
            if member in lineage:
                raise RegistryError(f"model {member!r} is declared in two Gaussian lineages")
            lineage[member] = group
    return Registry(path=path, train_config=root / data["train_config"], models=models, active=active,
                    released_colmap_dir=root / cameras["released_colmap_dir"], split=root / cameras["split"],
                    split_manifest_sha256=cameras["split_manifest_sha256"],
                    diagnostic_shortcuts=tuple(int(f) for f in cameras.get("diagnostic_shortcuts") or ()),
                    root=root, sealed_renders=data.get("sealed_renders"), lineage=lineage, lineage_groups=groups)


def sealed_digest(entry: ModelEntry) -> Optional[str]:
    """The digest the sealed run manifest records for this checkpoint (None if not listed)."""
    if not entry.sealed_manifest.is_file():
        return None
    for line in entry.sealed_manifest.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == entry.sealed_entry:
            return parts[0]
    return None


def verify_against_sealed_records(registry: Registry) -> dict:
    """key -> {"sealed": digest or None, "matches": bool}. The registry never outranks the seal."""
    return {key: {"sealed": sealed_digest(m), "matches": sealed_digest(m) == m.sha256}
            for key, m in registry.models.items()}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
