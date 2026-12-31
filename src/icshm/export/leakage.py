"""Leakage audit for the organizer-facing render path (WP5-FINAL §7).

The final renderer may read only a trained checkpoint, its configs and the test cameras'
calibration and poses. It may NOT read ground-truth semantics, the validation masks, the test
target images, local metric artifacts, or class statistics derived from test labels -- neither
as a required argument nor incidentally.

Two audits, both cheap and both testable without CUDA:

`audit_interface(parser_or_options)`  static: no CLI option of the entrypoint may name or accept
    ground truth. A packaging defect that quietly adds a `--labels` argument fails here.

`record_reads()`                      dynamic: a context manager that records every path opened
    through `builtins.open` / `io.open` / `Path.open` while it is active (PIL, `torch.load`,
    `numpy.load`, `json` and `yaml` all go through one of them), so the render stage can be asked
    afterwards what it actually read and wrote. `classify_reads` measures the reads against the
    forbidden roots; `classify_writes` requires every write to land in the export's own output
    directory, ignoring interpreter and library housekeeping.

The dynamic audit observes Python-level file opens. It is evidence, not a sandbox: a C
extension that opened a file by itself would not appear. Nothing in the render path does that
(gsplat receives tensors, never paths), and the static audit covers the interface.
"""

import builtins
import io
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path

# Single words that, appearing as a token of an option name, would mean the renderer was handed
# ground truth. Option names are split on "-" and "_" before matching, so "--target-image",
# "--semantic-gt" and "--validation-mask" are all caught.
FORBIDDEN_OPTION_TOKENS = ("gt", "groundtruth", "truth", "label", "labels", "mask", "masks",
                           "annotation", "annotations", "target", "targets", "metric", "metrics",
                           "reference")
# Options that legitimately contain a forbidden token but carry no ground truth.
OPTION_ALLOWLIST = ("--expected-checkpoint-sha256",)


def audit_interface(option_strings) -> dict:
    """`option_strings`: every CLI flag the entrypoint accepts (`--foo`). -> report dict."""
    offenders = []
    for option in option_strings:
        if option in OPTION_ALLOWLIST:
            continue
        normalized = option.lower().lstrip("-")
        tokens = re.split(r"[-_]", normalized)
        if any(token in FORBIDDEN_OPTION_TOKENS for token in tokens):
            offenders.append(option)
    return {
        "kind": "render_interface_leakage_audit",
        "options": sorted(option_strings),
        "forbidden_option_tokens": list(FORBIDDEN_OPTION_TOKENS),
        "offending_options": sorted(offenders),
        "status": "PASS" if not offenders else "FAIL",
    }


def default_forbidden_patterns(repo_root, dataset_root="Dataset") -> tuple:
    """Paths the render path must never read. Camera calibration (`camera_parameters`) is NOT
    here: poses and intrinsics are exactly what the competition supplies for test viewpoints."""
    root = Path(repo_root).resolve().as_posix()
    dataset = (Path(repo_root).resolve() / dataset_root).as_posix()
    return (
        rf"^{re.escape(dataset)}/images(/|$)",             # labeled RGB targets
        rf"^{re.escape(dataset)}/unlabeled_Images(/|$)",
        rf"^{re.escape(dataset)}/json(/|$)",               # labelme annotations = semantic GT
        rf"^{re.escape(root)}/splits(/|$)",                # which views are held out
        rf"^{re.escape(root)}/data_cache(/|$)",            # rasterized masks and undistortion caches
        r"(^|/)semantic_evaluation(/|$)",
        r"(^|/)rgb_evaluation(/|$)",
        r"(^|/)submission_validation(/|$)",
        r"(^|/)semantic_mask_manifest\.json$",
        r"(^|/)(masks?|labels?|annotations?)(/|$)",
    )


@contextmanager
def record_reads():
    """Record the absolute path of every file opened for reading while active.

    Yields the dict that is being filled. Writes are recorded separately under 'written' so a
    caller can also show that nothing was written outside its own output directory.

    `builtins.open`, `io.open` and `pathlib.Path.open` are all wrapped: which of them a library
    reaches for differs between Python versions (in 3.10 `Path.open` holds its own reference to
    the original `io.open`), and the audit must not depend on that.
    """
    observed = {"read": [], "written": []}
    real_builtins_open, real_io_open, real_path_open = builtins.open, io.open, Path.open

    def note(file, mode) -> None:
        try:
            if isinstance(file, int):
                return
            resolved = Path(file).resolve().as_posix()
            bucket = "written" if any(flag in str(mode) for flag in ("w", "a", "x", "+")) else "read"
            observed[bucket].append(resolved)
        except (OSError, ValueError, TypeError):
            pass

    def audited(file, mode="r", *args, **kwargs):
        note(file, kwargs.get("mode", mode))
        return real_builtins_open(file, mode, *args, **kwargs)

    def audited_path_open(self, mode="r", *args, **kwargs):
        note(self, kwargs.get("mode", mode))
        return real_path_open(self, mode, *args, **kwargs)

    builtins.open, io.open, Path.open = audited, audited, audited_path_open
    try:
        yield observed
    finally:
        builtins.open, io.open, Path.open = real_builtins_open, real_io_open, real_path_open


def ignorable_write_patterns() -> tuple:
    """Writes that are an artifact of running Python, not of exporting anything.

    Importing torch materializes a module in the system temp directory
    (`<tmp>/…/_remote_module_non_scriptable.py`), gsplat JIT-builds its CUDA extension under the
    user's cache, and the interpreter writes bytecode caches. None of that is a submission
    output, and the first of them failed the write audit of the first A6000 rehearsal attempt.
    """
    # gettempdir() alone is not enough: it is per-user on macOS while a library may still write
    # to /tmp, and the reverse holds on Linux. Cover the conventional locations as well.
    temp_roots = {Path(tempfile.gettempdir()).resolve().as_posix(), "/tmp", "/private/tmp", "/var/tmp"}
    home = Path.home().resolve().as_posix()
    return tuple(rf"^{re.escape(root)}(/|$)" for root in sorted(temp_roots)) + (
        rf"^{re.escape(home)}/\.(cache|triton|nv)(/|$)",
        r"(^|/)__pycache__(/|$)",
        r"\.pyc$",
    )


def classify_writes(observed_writes, output_dir, ignorable_patterns=None) -> dict:
    """Every write must land in the export's own output directory.

    A write elsewhere is a violation unless it matches `ignorable_patterns` (interpreter and
    library housekeeping, see `ignorable_write_patterns`), in which case it is reported but does
    not fail the audit: it carries no submission content and the exporter did not ask for it.
    """
    patterns = [re.compile(p) for p in (ignorable_patterns if ignorable_patterns is not None
                                        else ignorable_write_patterns())]
    inside_prefix = Path(output_dir).resolve().as_posix()
    inside, ignored, violations = [], [], []
    for path in sorted(set(observed_writes)):
        if path == inside_prefix or path.startswith(inside_prefix + "/"):
            inside.append(path)
        elif any(rx.search(path) for rx in patterns):
            ignored.append(path)
        else:
            violations.append(path)
    return {
        "kind": "render_write_audit",
        "output_dir": inside_prefix,
        "writes_inside_output_dir": len(inside),
        "housekeeping_writes_ignored": ignored,
        "writes_outside_output_dir": violations,
        "status": "PASS" if not violations else "FAIL",
    }


def classify_reads(observed_reads, forbidden_patterns) -> dict:
    compiled = [re.compile(pattern) for pattern in forbidden_patterns]
    unique = sorted(set(observed_reads))
    violations = sorted({path for path in unique for rx in compiled if rx.search(path)})
    return {
        "kind": "render_read_leakage_audit",
        "distinct_paths_read": len(unique),
        "forbidden_patterns": list(forbidden_patterns),
        "violations": violations,
        "status": "PASS" if not violations else "FAIL",
        "paths_read": unique,
    }
