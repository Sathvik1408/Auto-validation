"""Profiler: timing and memory measurement for pipeline stages."""

import time
import os
import sys
from contextlib import contextmanager
from typing import Optional


class Profiler:
    """Track timing and memory for pipeline stages."""

    def __init__(self):
        self.stages = {}
        self._current_stage = None
        self._start_time = None
        self.memory_snapshots = []

    def start(self, stage_name: str):
        self._current_stage = stage_name
        self._start_time = time.time()
        self._snapshot_memory()

    def stop(self) -> float:
        if self._current_stage is None:
            return 0.0
        elapsed = time.time() - self._start_time
        self.stages[self._current_stage] = elapsed
        self._snapshot_memory()
        self._current_stage = None
        return elapsed

    def _snapshot_memory(self):
        try:
            import psutil
            process = psutil.Process(os.getpid())
            mem_mb = process.memory_info().rss / 1024 / 1024
            self.memory_snapshots.append({
                "stage": self._current_stage or "unknown",
                "memory_mb": round(mem_mb, 1),
            })
        except ImportError:
            pass

    def get_total_time(self) -> float:
        return sum(self.stages.values())

    def report(self) -> str:
        lines = []
        lines.append("=" * 60)
        lines.append("PROFILING REPORT")
        lines.append("=" * 60)

        total = self.get_total_time()
        for stage, elapsed in self.stages.items():
            pct = (elapsed / total * 100) if total > 0 else 0
            bar = "#" * int(pct / 2)
            lines.append(f"  {stage:30s} {elapsed:7.2f}s ({pct:5.1f}%) {bar}")

        lines.append("-" * 60)
        lines.append(f"  {'TOTAL':30s} {total:7.2f}s")
        lines.append("=" * 60)

        if self.memory_snapshots:
            lines.append("")
            lines.append("MEMORY USAGE:")
            max_mem = max(s["memory_mb"] for s in self.memory_snapshots)
            min_mem = min(s["memory_mb"] for s in self.memory_snapshots)
            lines.append(f"  Peak: {max_mem:.1f} MB")
            lines.append(f"  Min:  {min_mem:.1f} MB")
            for snap in self.memory_snapshots:
                lines.append(f"    {snap['stage']:30s} {snap['memory_mb']:7.1f} MB")

        return "\n".join(lines)


@contextmanager
def timed(label: str, profiler: Optional[Profiler] = None):
    """Context manager for timing a code block."""
    start = time.time()
    if profiler:
        profiler.start(label)
    try:
        yield
    finally:
        if profiler:
            profiler.stop()
        elapsed = time.time() - start
        print(f"  {label}: {elapsed:.2f}s", flush=True)
