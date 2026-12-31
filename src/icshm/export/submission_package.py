"""Validation, comparison and manifesting of a rendered submission package (WP5-FINAL).

A package is what `scripts/run_final_submission.py` writes, and it is exactly what
`scripts/render_test_views.py` has always written -- this module adds no new format:

    <package>/rgb/<stem>.png        uint8 RGB, the camera's own width x height
    <package>/semantic/<stem>.png   uint8 single channel, class ids in {0, 1, 2, 3, 4}
    <package>/metadata.json         the per-view camera, output-space and provenance record

Nothing here renders, re-samples or repairs anything. It reads the files that were written and
either accepts them or names what is wrong, so a packaging defect is caught before the package
leaves the machine. The class policy is the frozen ontology (`configs/dataset/icshm2026.yaml`,
`main_cable` is an annotation alias of `stay_cable`); there is no sixth class, and no palette.

The checks are validity checks. None of them is a model-selection criterion: this module is not
allowed to prefer one checkpoint over another, and it reports what it measured either way.
"""

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

OFFICIAL_CLASS_IDS = (0, 1, 2, 3, 4)
OFFICIAL_CLASS_NAMES = {0: "background", 1: "deck", 2: "stay_cable", 3: "tower", 4: "foundation"}
STRUCTURAL_CLASS_IDS = (1, 2, 3, 4)
STAY_CABLE_ID = 2
RGB_SUBDIR = "rgb"
SEMANTIC_SUBDIR = "semantic"
METADATA_NAME = "metadata.json"
# Files a package may carry besides rgb/, semantic/ and metadata.json. Anything else is
# reported, so ground truth or scratch files can never ride along unnoticed.
ALLOWED_EXTRA_NAMES = ("SHA256SUMS", "final_submission_record.json", "package_validation.json",
                       "leakage_audit.json", "inspection")


class PackageValidationError(ValueError):
    """The package cannot even be read as a package (missing directory, unreadable metadata)."""


@dataclass(frozen=True)
class ViewExpectation:
    """One camera the package must carry exactly once."""
    stem: str
    width: int
    height: int
    camera_key: str  # the input's image name (organizer-facing identity of the view)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_package_metadata(package_dir) -> dict:
    path = Path(package_dir) / METADATA_NAME
    if not path.is_file():
        raise PackageValidationError(f"no {METADATA_NAME} in {package_dir}")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise PackageValidationError(f"{path} is not valid JSON: {exc}") from exc


def expectations_from_metadata(metadata: dict) -> list:
    """The cameras the metadata says were rendered. Used when no external camera list is given,
    so the correspondence check still runs on a package handed over on its own."""
    views = metadata.get("views")
    if not isinstance(views, list) or not views:
        raise PackageValidationError("metadata carries no 'views' list")
    expectations = []
    for view in views:
        try:
            rgb_png = view["rgb_png"]
            expectations.append(ViewExpectation(stem=Path(rgb_png).stem, width=int(view["width"]),
                                                height=int(view["height"]), camera_key=str(view["name"])))
        except KeyError as exc:
            raise PackageValidationError(f"metadata view record lacks {exc}") from exc
    return expectations


def expectations_from_views(views) -> list:
    """The cameras an `icshm.export.test_views` input file asked for -- the organizer's own list,
    independent of anything the renderer wrote."""
    return [ViewExpectation(stem=v.output_stem, width=v.camera.width, height=v.camera.height, camera_key=v.name)
            for v in views]


def _stems(directory: Path) -> list:
    return sorted(p.stem for p in directory.glob("*.png"))


def _decode(path: Path) -> tuple:
    """-> (mode, size, array, info). Opened twice on purpose: once for the header, once decoded."""
    with Image.open(path) as image:
        mode, size, info = image.mode, image.size, dict(image.info)
        palette = image.palette
        array = np.asarray(image.convert(image.mode) if mode in ("RGB", "L") else image)
    return mode, size, array, {"info": info, "palette": palette}


def _roundtrip_identical(array: np.ndarray, mode: str) -> bool:
    """Re-encode the decoded array as PNG and decode it again: an exact PNG round trip.
    For semantic maps this is the guarantee that no class id is altered by serialization.
    An array that cannot even be re-encoded in the mode it claims is a failed round trip, not
    an exception: the format check above already names the real fault."""
    try:
        buffer = io.BytesIO()
        Image.fromarray(array, mode=mode).save(buffer, format="PNG")
        buffer.seek(0)
        with Image.open(buffer) as reopened:
            return bool(np.array_equal(np.asarray(reopened), array))
    except (ValueError, TypeError, OSError):
        return False


def validate_package(package_dir, expected=None, min_structural_fraction: float = 0.0,
                     require_class_ids=(), cable_expected_stems=(), min_rgb_dynamic_range: int = 16,
                     require_semantic: bool = True, min_structural_fraction_by_stem=None) -> dict:
    """Validate a written package. Returns a report; never raises on a *content* fault.

    expected                  ViewExpectation list; default: taken from the package metadata
    min_structural_fraction   a BLANKET floor on the fraction of pixels in classes 1-4 per view
                              (0.0 disables it). A constant is blunt: on this scene the frozen
                              reference itself predicts between 0.2 % and 33 % structural pixels
                              depending on the view, so prefer the per-view floors below.
    min_structural_fraction_by_stem
                              {stem: floor}, derived from frozen reference evaluation of the same
                              checkpoint; the effective floor for a view is the larger of the two
    require_class_ids         class ids that must appear somewhere in the package
    cable_expected_stems      views in which class 2 must appear (a rehearsal-only expectation,
                              taken from frozen reference evaluation, never from live labels)
    min_rgb_dynamic_range     per view, required max-min over all channels, in uint8 levels
    """
    package_dir = Path(package_dir)
    if not package_dir.is_dir():
        raise PackageValidationError(f"not a directory: {package_dir}")
    rgb_dir, semantic_dir = package_dir / RGB_SUBDIR, package_dir / SEMANTIC_SUBDIR
    for required in (rgb_dir, semantic_dir):
        if not required.is_dir():
            raise PackageValidationError(f"package lacks {required.name}/: {package_dir}")
    metadata = read_package_metadata(package_dir)
    if expected is None:
        expected = expectations_from_metadata(metadata)

    checks, failures, per_view = {}, [], []

    def record(name: str, passed: bool, detail) -> None:
        checks[name] = {"passed": bool(passed), "detail": detail}
        if not passed:
            failures.append(f"{name}: {detail}")

    # --- the package as a whole -----------------------------------------------------------
    expected_stems = [e.stem for e in expected]
    duplicate_stems = sorted({s for s in expected_stems if expected_stems.count(s) > 1})
    record("expected_stems_unique", not duplicate_stems, {"duplicates": duplicate_stems})
    lowered = [s.lower() for s in expected_stems]
    collisions = sorted({s for s in lowered if lowered.count(s) > 1})
    record("stems_unique_case_insensitively", not collisions, {"colliding_lowercase_stems": collisions})

    for kind, directory in (("rgb", rgb_dir), ("semantic", semantic_dir)):
        found = _stems(directory)
        missing = sorted(set(expected_stems) - set(found))
        extra = sorted(set(found) - set(expected_stems))
        duplicates = sorted({s for s in found if found.count(s) > 1})
        record(f"{kind}_view_set_matches_cameras", not (missing or extra or duplicates),
               {"expected": len(expected_stems), "found": len(found), "missing": missing,
                "extra": extra, "duplicates": duplicates})
        non_png = sorted(p.name for p in directory.iterdir() if p.suffix.lower() != ".png")
        record(f"{kind}_dir_holds_only_png", not non_png, {"unexpected_files": non_png})

    metadata_views = metadata.get("views") or []
    metadata_stems = [Path(v.get("rgb_png", "")).stem for v in metadata_views]
    semantic_stems = [Path(v.get("semantic_png", "")).stem for v in metadata_views]
    camera_keys = [v.get("name") for v in metadata_views]
    record("metadata_rgb_and_semantic_names_agree_per_view", metadata_stems == semantic_stems,
           {"differing": [a for a, b in zip(metadata_stems, semantic_stems) if a != b]})
    record("metadata_camera_keys_unique", len(set(camera_keys)) == len(camera_keys),
           {"num_cameras": len(camera_keys), "unique": len(set(camera_keys))})
    record("metadata_num_views_matches_records", metadata.get("num_views") == len(metadata_views),
           {"num_views": metadata.get("num_views"), "records": len(metadata_views)})
    declared_ids = metadata.get("class_ids")
    official_map = {name: cid for cid, name in OFFICIAL_CLASS_NAMES.items()}
    record("metadata_declares_official_class_ids", declared_ids == official_map,
           {"declared": declared_ids, "official": official_map})
    record("metadata_semantic_interpolation_is_nearest", metadata.get("semantic_interpolation") == "nearest",
           {"semantic_interpolation": metadata.get("semantic_interpolation")})
    record("metadata_records_output_space", metadata.get("output_space") in ("undistorted", "distorted"),
           {"output_space": metadata.get("output_space")})
    record("renderer_reported_no_format_issues", not (metadata.get("format_issues") or []),
           {"format_issues": metadata.get("format_issues")})

    unexpected_entries = sorted(p.name for p in package_dir.iterdir()
                                if p.name not in (RGB_SUBDIR, SEMANTIC_SUBDIR, METADATA_NAME, *ALLOWED_EXTRA_NAMES))
    record("no_unexpected_files_in_package", not unexpected_entries, {"unexpected": unexpected_entries})

    # --- per view ------------------------------------------------------------------------
    aggregate_counts = {cid: 0 for cid in OFFICIAL_CLASS_IDS}
    total_pixels = 0
    faults = {"rgb_format": [], "rgb_sanity": [], "rgb_roundtrip": [], "semantic_format": [],
              "semantic_ids": [], "semantic_roundtrip": [], "semantic_palette": [],
              "semantic_structural": [], "cable_missing": []}
    for expectation in expected:
        entry = {"stem": expectation.stem, "camera_key": expectation.camera_key,
                 "expected_size": [expectation.width, expectation.height]}
        rgb_path, semantic_path = rgb_dir / f"{expectation.stem}.png", semantic_dir / f"{expectation.stem}.png"
        if not rgb_path.is_file() or (require_semantic and not semantic_path.is_file()):
            entry["present"] = False
            per_view.append(entry)
            continue
        entry["present"] = True

        mode, size, array, extras = _decode(rgb_path)
        entry["rgb"] = {"mode": mode, "size": list(size), "dtype": str(array.dtype), "shape": list(array.shape)}
        if not (mode == "RGB" and size == (expectation.width, expectation.height)
                and array.dtype == np.uint8 and array.ndim == 3 and array.shape[2] == 3
                and "transparency" not in extras["info"]):
            faults["rgb_format"].append(entry["rgb"] | {"stem": expectation.stem})
        low, high = int(array.min()), int(array.max())
        mean = float(array.mean())
        entry["rgb"].update({"min": low, "max": high, "mean": mean, "dynamic_range": high - low,
                             "finite": bool(np.isfinite(array).all())})
        if high - low < min_rgb_dynamic_range or mean <= 1.0 or mean >= 254.0:
            faults["rgb_sanity"].append({"stem": expectation.stem, "min": low, "max": high, "mean": mean})
        if not _roundtrip_identical(array, "RGB"):
            faults["rgb_roundtrip"].append(expectation.stem)

        if require_semantic:
            mode, size, labels, extras = _decode(semantic_path)
            ids = sorted(int(v) for v in np.unique(labels).tolist())
            counts = {int(cid): int((labels == cid).sum()) for cid in OFFICIAL_CLASS_IDS}
            structural = sum(counts[cid] for cid in STRUCTURAL_CLASS_IDS)
            entry["semantic"] = {"mode": mode, "size": list(size), "dtype": str(labels.dtype),
                                 "shape": list(labels.shape), "class_ids_present": ids,
                                 "class_pixel_counts": counts,
                                 "structural_fraction": structural / labels.size}
            if not (mode == "L" and size == (expectation.width, expectation.height)
                    and labels.dtype == np.uint8 and labels.ndim == 2):
                faults["semantic_format"].append(entry["semantic"] | {"stem": expectation.stem})
            if extras["palette"] is not None or "transparency" in extras["info"]:
                faults["semantic_palette"].append({"stem": expectation.stem,
                                                   "has_palette": extras["palette"] is not None,
                                                   "info_keys": sorted(extras["info"])})
            illegal = sorted(set(ids) - set(OFFICIAL_CLASS_IDS))
            if illegal:
                faults["semantic_ids"].append({"stem": expectation.stem, "illegal_ids": illegal})
            if not _roundtrip_identical(labels, "L"):
                faults["semantic_roundtrip"].append(expectation.stem)
            per_view_floor = float((min_structural_fraction_by_stem or {}).get(expectation.stem, 0.0))
            floor = max(min_structural_fraction, per_view_floor)
            entry["semantic"]["min_structural_fraction"] = floor
            if entry["semantic"]["structural_fraction"] < floor:
                faults["semantic_structural"].append({
                    "stem": expectation.stem, "structural_fraction": entry["semantic"]["structural_fraction"],
                    "floor": floor, "floor_source": "per_view_frozen_reference" if per_view_floor >= min_structural_fraction
                    else "blanket"})
            if expectation.stem in set(cable_expected_stems) and counts[STAY_CABLE_ID] == 0:
                faults["cable_missing"].append(expectation.stem)
            for cid in OFFICIAL_CLASS_IDS:
                aggregate_counts[cid] += counts[cid]
            total_pixels += int(labels.size)
        per_view.append(entry)

    present = [e for e in per_view if e.get("present")]
    record("every_camera_has_an_rgb_and_a_semantic_output", len(present) == len(expected),
           {"cameras": len(expected), "complete": len(present),
            "incomplete": [e["stem"] for e in per_view if not e.get("present")]})
    record("rgb_format_correct", not faults["rgb_format"], {"offenders": faults["rgb_format"][:5],
                                                            "count": len(faults["rgb_format"])})
    record("rgb_not_blank_and_has_dynamic_range", not faults["rgb_sanity"],
           {"offenders": faults["rgb_sanity"][:5], "count": len(faults["rgb_sanity"]),
            "min_dynamic_range": min_rgb_dynamic_range})
    record("rgb_png_roundtrip_exact", not faults["rgb_roundtrip"], {"offenders": faults["rgb_roundtrip"][:5]})
    if require_semantic:
        record("semantic_format_correct", not faults["semantic_format"],
               {"offenders": faults["semantic_format"][:5], "count": len(faults["semantic_format"])})
        record("semantic_ids_subset_of_official", not faults["semantic_ids"],
               {"offenders": faults["semantic_ids"][:5], "official_ids": list(OFFICIAL_CLASS_IDS)})
        record("semantic_has_no_palette_or_transparency", not faults["semantic_palette"],
               {"offenders": faults["semantic_palette"][:5]})
        record("semantic_png_roundtrip_preserves_ids_exactly", not faults["semantic_roundtrip"],
               {"offenders": faults["semantic_roundtrip"][:5]})
        record("semantic_structural_content_present", not faults["semantic_structural"],
               {"offenders": faults["semantic_structural"][:5],
                "blanket_min_structural_fraction": min_structural_fraction,
                "views_with_a_per_view_floor": len(min_structural_fraction_by_stem or {})})
        present_ids = sorted(cid for cid, count in aggregate_counts.items() if count > 0)
        missing_required = sorted(set(require_class_ids) - set(present_ids))
        record("required_class_ids_present_in_package", not missing_required,
               {"required": sorted(require_class_ids), "present": present_ids, "missing": missing_required})
        record("stay_cable_present_where_the_frozen_reference_expects_it", not faults["cable_missing"],
               {"expected_in_views": len(set(cable_expected_stems)), "missing_in": faults["cable_missing"][:10]})

    class_frequency = {
        OFFICIAL_CLASS_NAMES[cid]: {"class_id": cid, "pixels": aggregate_counts[cid],
                                    "fraction": (aggregate_counts[cid] / total_pixels) if total_pixels else None}
        for cid in OFFICIAL_CLASS_IDS
    }
    return {
        "kind": "ICSHM2026_SUBMISSION_PACKAGE_VALIDATION",
        "package_dir": str(package_dir),
        "status": "PASS" if not failures else "FAIL",
        "num_cameras": len(expected),
        "output_space": metadata.get("output_space"),
        "rgb_interpolation": metadata.get("rgb_interpolation"),
        "semantic_interpolation": metadata.get("semantic_interpolation"),
        "class_policy": {"official_ids": OFFICIAL_CLASS_NAMES, "structural_ids": list(STRUCTURAL_CLASS_IDS)},
        "checks": checks,
        "failures": failures,
        "class_frequency": class_frequency,
        "total_semantic_pixels": total_pixels,
        "per_view": per_view,
    }


# --- repeat-render comparison ---------------------------------------------------------------

VOLATILE_METADATA_KEYS = ("created_at_utc", "captured_at_utc", "exact_command", "environment",
                          "started_at_utc", "finished_at_utc", "wall_seconds", "runtime_seconds")


def compare_packages(package_a, package_b) -> dict:
    """Two renders of the same checkpoint and cameras: byte identity and decoded-array identity.

    Decoded identity is the minimum the project requires of a repeated final render; byte
    identity is the preferred (and expected) result, because the writer stores no timestamp.
    """
    a, b = Path(package_a), Path(package_b)
    rows, byte_same, decoded_same = [], 0, 0
    files_a = sorted(p.relative_to(a).as_posix() for kind in (RGB_SUBDIR, SEMANTIC_SUBDIR)
                     for p in (a / kind).glob("*.png"))
    files_b = sorted(p.relative_to(b).as_posix() for kind in (RGB_SUBDIR, SEMANTIC_SUBDIR)
                     for p in (b / kind).glob("*.png"))
    for relative in files_a:
        if relative not in files_b:
            rows.append({"file": relative, "present_in_both": False})
            continue
        pa, pb = a / relative, b / relative
        bytes_identical = pa.read_bytes() == pb.read_bytes()
        with Image.open(pa) as ia, Image.open(pb) as ib:
            array_a, array_b = np.asarray(ia), np.asarray(ib)
        arrays_identical = bool(array_a.shape == array_b.shape and np.array_equal(array_a, array_b))
        byte_same += bytes_identical
        decoded_same += arrays_identical
        row = {"file": relative, "present_in_both": True, "bytes_identical": bytes_identical,
               "decoded_identical": arrays_identical}
        if not arrays_identical and array_a.shape == array_b.shape:
            row["max_abs_difference"] = int(np.abs(array_a.astype(np.int64) - array_b.astype(np.int64)).max())
            row["differing_pixel_fraction"] = float((array_a != array_b).mean())
        rows.append(row)

    metadata_differences = {}
    try:
        meta_a, meta_b = read_package_metadata(a), read_package_metadata(b)
        for key in sorted(set(meta_a) | set(meta_b)):
            if key in VOLATILE_METADATA_KEYS:
                continue
            if key == "views":
                continue  # per-view timings are volatile; the PNGs above are the substance
            if meta_a.get(key) != meta_b.get(key):
                metadata_differences[key] = {"a": meta_a.get(key), "b": meta_b.get(key)}
    except PackageValidationError as exc:
        metadata_differences["metadata_unreadable"] = str(exc)

    complete = sorted(files_a) == sorted(files_b) and bool(files_a)
    return {
        "kind": "ICSHM2026_SUBMISSION_PACKAGE_REPEAT_COMPARISON",
        "package_a": str(a),
        "package_b": str(b),
        "files_compared": len(files_a),
        "same_file_set": complete,
        "only_in_a": sorted(set(files_a) - set(files_b)),
        "only_in_b": sorted(set(files_b) - set(files_a)),
        "byte_identical_files": byte_same,
        "decoded_identical_files": decoded_same,
        "byte_identical": complete and byte_same == len(files_a),
        "decoded_identical": complete and decoded_same == len(files_a),
        "status": "PASS" if (complete and decoded_same == len(files_a) and not metadata_differences) else "FAIL",
        "stable_metadata_differences": metadata_differences,
        "rows": rows,
    }


# --- manifest --------------------------------------------------------------------------------

def package_manifest(package_dir, skip_names=("SHA256SUMS",)) -> dict:
    package_dir = Path(package_dir)
    entries = {}
    for path in sorted(package_dir.rglob("*")):
        if path.is_dir() or path.name in skip_names:
            continue
        entries[path.relative_to(package_dir).as_posix()] = sha256_file(path)
    return entries


def write_manifest(package_dir, manifest_name: str = "SHA256SUMS") -> tuple:
    """Write `sha256sum`-compatible lines (the format every other run directory uses).
    -> (relative path, entry count, sha256 of the manifest file itself)."""
    package_dir = Path(package_dir)
    entries = package_manifest(package_dir, skip_names=(manifest_name,))
    target = package_dir / manifest_name
    target.write_text("".join(f"{digest}  ./{relative}\n" for relative, digest in entries.items()))
    return target, len(entries), sha256_file(target)


def verify_manifest(package_dir, manifest_name: str = "SHA256SUMS") -> dict:
    package_dir = Path(package_dir)
    target = package_dir / manifest_name
    if not target.is_file():
        raise PackageValidationError(f"no {manifest_name} in {package_dir}")
    recorded = {}
    for line in target.read_text().splitlines():
        if not line.strip():
            continue
        digest, _, relative = line.partition("  ")
        recorded[relative.lstrip("./")] = digest
    current = package_manifest(package_dir, skip_names=(manifest_name,))
    mismatched = sorted(k for k in set(recorded) & set(current) if recorded[k] != current[k])
    return {
        "manifest": str(target),
        "entries": len(recorded),
        "verified": len(set(recorded) & set(current)) - len(mismatched),
        "missing": sorted(set(recorded) - set(current)),
        "unlisted": sorted(set(current) - set(recorded)),
        "mismatched": mismatched,
        "status": "PASS" if not (mismatched or set(recorded) ^ set(current)) else "FAIL",
    }
