"""Long-running jobs the UI can watch and stop.

The client picks a job id, sends it with the request and polls GET /api/jobs/{id} for progress.
POST /api/jobs/{id}/cancel stops the job: the asyncio task is cancelled (which also closes any
streaming Ollama request, so Ollama stops generating) and any worker process is killed.
"""
import asyncio
import subprocess
import time
from collections.abc import Awaitable
from typing import TypeVar

from fastapi import HTTPException

T = TypeVar("T")

PROGRESS: dict[str, dict] = {}
_TASKS: dict[str, asyncio.Task] = {}
_PROCS: dict[str, subprocess.Popen] = {}
_STOPPED: set[str] = set()


def clean_id(job_id: str) -> str:
    j = (job_id or "")[:64]
    return j if j.replace("-", "").isalnum() else ""


def set_progress(job: str, started: float, **stats) -> None:
    if job:
        PROGRESS[job] = {**PROGRESS.get(job, {}), **stats, "elapsed_s": round(time.perf_counter() - started, 1)}


def progress_hook(job: str, started: float, **extra):
    """An on_progress callback for OllamaService that records token stats under the job."""
    def hook(stats: dict) -> None:
        if job:
            PROGRESS[job] = {**PROGRESS.get(job, {}), **stats, **extra, "elapsed_s": round(time.perf_counter() - started, 1)}
    return hook


def stopped(job: str) -> bool:
    return job in _STOPPED


def register_process(job: str, proc: subprocess.Popen) -> None:
    if job:
        _PROCS[job] = proc
        if job in _STOPPED:
            proc.kill()


def unregister_process(job: str) -> None:
    _PROCS.pop(job, None)


async def run_job(job: str, work: Awaitable[T]) -> T:
    """Run `work` as a stoppable job. A stopped job answers 409 "Stopped"."""
    task = asyncio.ensure_future(work)
    if job:
        _TASKS[job] = task
    try:
        return await task
    except asyncio.CancelledError:
        task.cancel()
        if job in _STOPPED:
            raise HTTPException(409, "Stopped") from None
        raise
    finally:
        if job:
            _TASKS.pop(job, None)
            _PROCS.pop(job, None)
            PROGRESS.pop(job, None)
            _STOPPED.discard(job)


def cancel(job: str) -> bool:
    """Stop a running job. Returns False when no such job is running."""
    task, proc = _TASKS.get(job), _PROCS.get(job)
    if not task and not proc:
        return False
    _STOPPED.add(job)
    if proc and proc.poll() is None:
        proc.kill()
    if task and not task.done():
        # thread-safe: the cancel request may be handled on another thread than the job's event loop
        task.get_loop().call_soon_threadsafe(task.cancel)
    return True
