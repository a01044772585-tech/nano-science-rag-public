"""Shared bounded queue with optional same-stage batch inference.

Research stages are sequential inside one run, but multiple web requests can
reach the same shared model concurrently.  This scheduler prevents unbounded
model contention and lets a local provider supply a true batch function.  When
the provider has no batch API, jobs are executed serially without changing the
four-stage research contract.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable, Mapping


@dataclass
class _Job:
    stage: str
    function: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    future: Future
    batch_key: str
    batch_function: Callable[[list[Any]], list[Any]] | None = None
    queued_at: float = field(default_factory=time.perf_counter)


class SharedGenerationScheduler:
    """One shared model lane with bounded queue and optional micro-batching."""

    def __init__(self, *, max_queue_size: int = 64, max_batch_size: int = 4,
                 batch_wait_ms: int = 15):
        self.max_queue_size = max(1, int(max_queue_size))
        self.max_batch_size = max(1, int(max_batch_size))
        self.batch_wait_ms = max(0, int(batch_wait_ms))
        self._queue: deque[_Job] = deque()
        self._condition = threading.Condition()
        self._closed = False
        self._metrics = {
            "submitted": 0, "completed": 0, "failed": 0,
            "serial_executions": 0, "batch_executions": 0,
            "batched_jobs": 0, "max_queue_depth": 0,
        }
        self._worker = threading.Thread(
            target=self._run, name="shared-research-generation", daemon=True,
        )
        self._worker.start()

    def call(self, stage: str, function: Callable[..., Any], *args: Any,
             batch_key: str = "", batch_function: Callable[[list[Any]], list[Any]] | None = None,
             timeout: float | None = None, **kwargs: Any) -> Any:
        future: Future = Future()
        job = _Job(
            stage=str(stage), function=function, args=args, kwargs=dict(kwargs), future=future,
            batch_key=str(batch_key or stage), batch_function=batch_function,
        )
        with self._condition:
            if self._closed:
                raise RuntimeError("generation_scheduler_closed")
            if len(self._queue) >= self.max_queue_size:
                raise RuntimeError("generation_queue_full")
            self._queue.append(job)
            self._metrics["submitted"] += 1
            self._metrics["max_queue_depth"] = max(
                self._metrics["max_queue_depth"], len(self._queue),
            )
            self._condition.notify()
        return future.result(timeout=timeout)

    def _take_group(self) -> list[_Job] | None:
        with self._condition:
            while not self._queue and not self._closed:
                self._condition.wait()
            if self._closed and not self._queue:
                return None
            first = self._queue.popleft()
            if first.batch_function is None or self.max_batch_size == 1:
                return [first]
            deadline = time.perf_counter() + self.batch_wait_ms / 1000
            while time.perf_counter() < deadline and len(self._queue) < self.max_batch_size - 1:
                self._condition.wait(timeout=max(0.0, deadline - time.perf_counter()))
            group = [first]
            for candidate in list(self._queue):
                if len(group) >= self.max_batch_size:
                    break
                if (candidate.batch_key == first.batch_key
                        and candidate.batch_function is first.batch_function):
                    self._queue.remove(candidate)
                    group.append(candidate)
            return group

    def _run(self) -> None:
        while True:
            group = self._take_group()
            if group is None:
                return
            first = group[0]
            if first.batch_function is not None and len(group) > 1:
                try:
                    # A batch provider receives the single positional payload
                    # from each job.  This keeps the interface explicit and
                    # prevents accidentally merging prompts from unlike stages.
                    if any(len(job.args) != 1 or job.kwargs for job in group):
                        raise ValueError("batch_jobs_require_one_positional_payload")
                    results = list(first.batch_function([job.args[0] for job in group]))
                    if len(results) != len(group):
                        raise ValueError("batch_result_count_mismatch")
                    for job, result in zip(group, results):
                        job.future.set_result(result)
                    self._metrics["batch_executions"] += 1
                    self._metrics["batched_jobs"] += len(group)
                    self._metrics["completed"] += len(group)
                    continue
                except Exception as error:
                    for job in group:
                        job.future.set_exception(error)
                    self._metrics["failed"] += len(group)
                    continue
            for job in group:
                try:
                    job.future.set_result(job.function(*job.args, **job.kwargs))
                    self._metrics["completed"] += 1
                except Exception as error:
                    job.future.set_exception(error)
                    self._metrics["failed"] += 1
                finally:
                    self._metrics["serial_executions"] += 1

    def metrics(self) -> dict[str, Any]:
        with self._condition:
            return {**self._metrics, "queue_depth": len(self._queue),
                    "max_batch_size": self.max_batch_size,
                    "batch_wait_ms": self.batch_wait_ms, "closed": self._closed}

    def close(self, *, wait: bool = True) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        if wait:
            self._worker.join(timeout=5)


_shared_lock = threading.Lock()
_shared_scheduler: SharedGenerationScheduler | None = None


def shared_generation_scheduler() -> SharedGenerationScheduler:
    global _shared_scheduler
    with _shared_lock:
        if _shared_scheduler is None or _shared_scheduler.metrics()["closed"]:
            _shared_scheduler = SharedGenerationScheduler()
        return _shared_scheduler
