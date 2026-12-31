"""Refuse to start a GPU job while the shared GPU is already in use.

The A6000 is shared with other work. Before any baseline training or rendering, the runner calls
`check_gpu_free()`. A busy GPU is never preempted: the job is not started and the caller is told
what is running, so a person can decide when to retry.

Busy means ANY of: a compute process on the GPU, used memory above `max_used_mib`, or utilization
above `max_utilization_pct`. The memory/utilization floors absorb a display server or an idle
driver context; they are deliberately low.
"""

import shutil
import subprocess
from dataclasses import dataclass, field

DEFAULT_MAX_USED_MIB = 1024
DEFAULT_MAX_UTILIZATION_PCT = 10

GPU_QUERY = ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"]
APPS_QUERY = ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
              "--format=csv,noheader,nounits"]


class GpuGuardError(RuntimeError):
    """nvidia-smi is missing or its output could not be read; the GPU state is unknown."""


@dataclass(frozen=True)
class GpuState:
    index: int
    name: str
    memory_used_mib: int
    memory_total_mib: int
    utilization_pct: int


@dataclass(frozen=True)
class GpuVerdict:
    free: bool
    reasons: tuple = field(default_factory=tuple)
    gpus: tuple = field(default_factory=tuple)
    processes: tuple = field(default_factory=tuple)  # (pid, process_name, used_memory_mib)

    def describe(self) -> str:
        lines = [f"GPU {g.index} {g.name}: {g.memory_used_mib}/{g.memory_total_mib} MiB, {g.utilization_pct}% util"
                 for g in self.gpus]
        lines += [f"  process {pid} {name} ({mem} MiB)" for pid, name, mem in self.processes]
        lines += [f"  busy: {reason}" for reason in self.reasons]
        lines.append("GPU FREE" if self.free else "GPU BUSY -- job not started")
        return "\n".join(lines)


def _int(value: str) -> int:
    value = value.strip()
    if value in ("[N/A]", "N/A", ""):
        return 0
    return int(float(value))


def parse_gpu_query(text: str) -> list:
    gpus = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            raise GpuGuardError(f"unexpected nvidia-smi GPU line: {line!r}")
        gpus.append(GpuState(index=_int(parts[0]), name=parts[1], memory_used_mib=_int(parts[2]),
                             memory_total_mib=_int(parts[3]), utilization_pct=_int(parts[4])))
    if not gpus:
        raise GpuGuardError("nvidia-smi reported no GPU")
    return gpus


def parse_apps_query(text: str) -> list:
    processes = []
    for line in text.splitlines():
        if not line.strip() or "No running processes" in line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            raise GpuGuardError(f"unexpected nvidia-smi process line: {line!r}")
        processes.append((_int(parts[1]), parts[2], _int(parts[3])))
    return processes


def judge(gpus: list, processes: list, max_used_mib: int = DEFAULT_MAX_USED_MIB,
          max_utilization_pct: int = DEFAULT_MAX_UTILIZATION_PCT) -> GpuVerdict:
    reasons = []
    if processes:
        reasons.append(f"{len(processes)} compute process(es) running")
    for gpu in gpus:
        if gpu.memory_used_mib > max_used_mib:
            reasons.append(f"GPU {gpu.index} uses {gpu.memory_used_mib} MiB (> {max_used_mib})")
        if gpu.utilization_pct > max_utilization_pct:
            reasons.append(f"GPU {gpu.index} at {gpu.utilization_pct}% utilization (> {max_utilization_pct}%)")
    return GpuVerdict(free=not reasons, reasons=tuple(reasons), gpus=tuple(gpus), processes=tuple(processes))


def _run(command: list) -> str:
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True, timeout=30).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise GpuGuardError(f"{' '.join(command)} failed: {exc}") from exc


def check_gpu_free(max_used_mib: int = DEFAULT_MAX_USED_MIB,
                   max_utilization_pct: int = DEFAULT_MAX_UTILIZATION_PCT) -> GpuVerdict:
    if shutil.which("nvidia-smi") is None:
        raise GpuGuardError("nvidia-smi not found; baselines run on the A6000")
    return judge(parse_gpu_query(_run(GPU_QUERY)), parse_apps_query(_run(APPS_QUERY)),
                 max_used_mib=max_used_mib, max_utilization_pct=max_utilization_pct)
