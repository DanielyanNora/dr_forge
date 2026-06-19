"""Run a batch of jobs across a GPU pool with a concurrency cap.

Defaults to ONE GPU / concurrency 1 (the current laptop reality); raising ``per_gpu`` or passing
more GPU ids enables the parallel multi-GPU fan-out later with no API change. Each job is pinned to
a GPU via ``CUDA_VISIBLE_DEVICES`` (passed as ``docker exec -e`` for the DockerLauncher, or the
subprocess env for the LocalLauncher) and its combined stdout/stderr is streamed to a log file.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class _Launcher(Protocol):
    def build_command(self, py_args: list[str], *, env: dict[str, str] | None = None) -> list[str]: ...


class _Job(Protocol):
    def py_args(self) -> list[str]: ...


@dataclass(frozen=True)
class RunResult:
    """Outcome of a single launched job."""

    index: int
    returncode: int
    log_path: str
    command: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return self.returncode == 0


class GpuScheduler:
    """Schedule jobs over a GPU pool. ``gpus=[0], per_gpu=1`` => fully sequential."""

    def __init__(self, launcher: _Launcher, gpus: list[int] | None = None, per_gpu: int = 1):
        self._launcher = launcher
        self._gpus = gpus if gpus is not None else [0]
        self._per_gpu = per_gpu
        # one slot queue per gpu, each holding `per_gpu` tokens
        self._free: asyncio.Queue[int] = asyncio.Queue()

    async def _init_pool(self) -> None:
        for gpu in self._gpus:
            for _ in range(self._per_gpu):
                self._free.put_nowait(gpu)

    async def _run_one(self, index: int, job: _Job, log_dir: Path) -> RunResult:
        gpu = await self._free.get()
        log_path = log_dir / f"job_{index:03d}_gpu{gpu}.log"
        log_dir.mkdir(parents=True, exist_ok=True)
        cmd = self._launcher.build_command(job.py_args(), env={"CUDA_VISIBLE_DEVICES": str(gpu)})
        try:
            with open(log_path, "wb") as log:
                proc = await asyncio.create_subprocess_exec(
                    *cmd, stdout=log, stderr=asyncio.subprocess.STDOUT, env={**os.environ}
                )
                returncode = await proc.wait()
            return RunResult(index=index, returncode=returncode, log_path=str(log_path), command=tuple(cmd))
        finally:
            self._free.put_nowait(gpu)

    async def run_all(self, jobs: list[_Job], log_dir: str | Path) -> list[RunResult]:
        """Run all jobs, return results in input order. Never raises on a job's nonzero exit."""
        await self._init_pool()
        log_dir = Path(log_dir)
        tasks = [asyncio.create_task(self._run_one(i, job, log_dir)) for i, job in enumerate(jobs)]
        return list(await asyncio.gather(*tasks))


def run_jobs(launcher: _Launcher, jobs: list[_Job], log_dir: str | Path,
             gpus: list[int] | None = None, per_gpu: int = 1) -> list[RunResult]:
    """Synchronous convenience wrapper around ``GpuScheduler.run_all``."""
    scheduler = GpuScheduler(launcher, gpus=gpus, per_gpu=per_gpu)
    return asyncio.run(scheduler.run_all(jobs, log_dir))
