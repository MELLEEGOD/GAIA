"""GAIA Neural OS — NREM Knowledge Seeding background workers (core/wake_sleep.py).

Design overview
---------------
During waking inference, the ``GAIAControlPlane`` accumulates hand-off history
and updates ring weights.  Between requests (the "sleep" phase), the
``NREMKnowledgeSeedingWorker`` can replay that history to consolidate routing
knowledge into durable form — writing checkpoints, compacting history, computing
aggregate statistics, or dispatching downstream tasks.

This module provides two complementary interfaces:

1. **``NREMKnowledgeSeedingWorker``** — a single background worker built on a
   dedicated ``threading.Thread`` with an internal ``asyncio`` event loop.
   It accepts ``SeedingTask`` callables from any thread, runs them on the event
   loop without blocking the main inference stream, and drains cleanly on
   shutdown.

2. **``WakeSleepScheduler``** — a higher-level scheduler that owns one or more
   ``NREMKnowledgeSeedingWorker`` instances and dispatches periodic seeding
   cycles (checkpoint compaction, ring-weight annealing, history export) on a
   configurable interval.

Thread-safety guarantees
------------------------
* The main inference thread (or any other thread) submits work via
  ``NREMKnowledgeSeedingWorker.submit()``, which is non-blocking — it posts the
  callable onto the asyncio loop without waiting for the result.
* The worker thread owns the event loop exclusively; no cross-thread asyncio
  primitives are needed for normal operation.
* ``WakeSleepScheduler`` uses a ``threading.RLock`` to protect its internal
  worker registry.

NREM terminology
----------------
In biological sleep-dependent memory consolidation, NREM (Non-Rapid Eye
Movement) sleep drives the replay of recently acquired memory traces.  Here,
"NREM Knowledge Seeding" is a metaphor for background consolidation of routing
metadata between active inference requests.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

#: A synchronous or coroutine callable that takes no arguments and optionally
#: returns a value.  Used as the unit of work submitted to a seeding worker.
SeedingTask = Union[
    Callable[[], Any],
    Callable[[], Coroutine[Any, Any, Any]],
]


# ---------------------------------------------------------------------------
# NREMKnowledgeSeedingWorker
# ---------------------------------------------------------------------------


class NREMKnowledgeSeedingWorker:
    """Background thread hosting a private asyncio event loop for NREM seeding.

    The worker starts its event loop in a daemon thread on construction.  Work
    is submitted from any thread via ``submit()`` (fire-and-forget) or
    ``submit_and_wait()`` (blocks the caller until the task completes).

    Lifecycle
    ---------
    * Construction starts the background thread immediately.
    * ``shutdown(wait=True)`` signals the loop to stop after draining queued
      tasks, then joins the thread.
    * The worker can be used as a context manager::

          with NREMKnowledgeSeedingWorker(name="nrem_primary") as worker:
              worker.submit(my_seeding_task)

    Parameters
    ----------
    name:
        Descriptive name used in log messages and the thread name.
    max_queue:
        Maximum number of pending tasks.  ``submit()`` raises ``BufferError``
        when this limit is exceeded.
    drain_timeout:
        Seconds to wait for queued tasks to complete during ``shutdown(wait=True)``.
    """

    def __init__(
        self,
        name: str = "nrem_worker",
        max_queue: int = 256,
        drain_timeout: float = 30.0,
    ) -> None:
        if max_queue < 1:
            raise ValueError("max_queue must be a positive integer")
        if drain_timeout <= 0:
            raise ValueError("drain_timeout must be positive")

        self.name = name
        self.max_queue = max_queue
        self.drain_timeout = drain_timeout

        # Asyncio state — created in the worker thread.
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_ready = threading.Event()
        self._pending: int = 0
        self._pending_lock = threading.Lock()
        self._closed = False
        self._closed_lock = threading.Lock()

        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"gaia.{name}",
            daemon=True,
        )
        self._thread.start()

        # Wait until the loop is ready before returning.
        if not self._loop_ready.wait(timeout=5.0):
            raise RuntimeError(
                f"NREMKnowledgeSeedingWorker '{name}' failed to start event loop"
            )
        logger.info("NREMKnowledgeSeedingWorker '%s' started (max_queue=%d)", name, max_queue)

    # ------------------------------------------------------------------
    # Internal event-loop thread
    # ------------------------------------------------------------------

    def _run_loop(self) -> None:
        """Entry-point for the background daemon thread."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop_ready.set()
        try:
            self._loop.run_forever()
        finally:
            # Drain remaining callbacks before the loop closes.
            try:
                pending = asyncio.all_tasks(self._loop)
                if pending:
                    self._loop.run_until_complete(
                        asyncio.wait(pending, timeout=self.drain_timeout)
                    )
            finally:
                self._loop.close()
                logger.info("NREMKnowledgeSeedingWorker '%s' event loop closed.", self.name)

    # ------------------------------------------------------------------
    # Task submission
    # ------------------------------------------------------------------

    def _decrement_pending(self, future: asyncio.Future) -> None:
        with self._pending_lock:
            self._pending -= 1

    def submit(self, task: SeedingTask, *, label: str = "") -> None:
        """Schedule *task* on the worker's event loop without blocking.

        Parameters
        ----------
        task:
            A zero-argument callable (sync or async).  Exceptions are logged
            but do not propagate to the caller.
        label:
            Optional description used in log messages.

        Raises
        ------
        RuntimeError
            If the worker has been shut down.
        BufferError
            If the pending task count exceeds ``max_queue``.
        """
        with self._closed_lock:
            if self._closed:
                raise RuntimeError(
                    f"NREMKnowledgeSeedingWorker '{self.name}' is shut down"
                )
        with self._pending_lock:
            if self._pending >= self.max_queue:
                raise BufferError(
                    f"NREMKnowledgeSeedingWorker '{self.name}' queue is full "
                    f"({self._pending}/{self.max_queue} tasks pending)"
                )
            self._pending += 1

        loop = self._loop
        if loop is None or not loop.is_running():
            with self._pending_lock:
                self._pending -= 1
            raise RuntimeError(
                f"NREMKnowledgeSeedingWorker '{self.name}' event loop is not running"
            )

        async def _wrapper() -> None:
            task_label = label or getattr(task, "__name__", repr(task))
            try:
                result = task()
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                logger.error(
                    "NREMKnowledgeSeedingWorker '%s': task '%s' raised an exception",
                    self.name, task_label, exc_info=True,
                )

        future = asyncio.run_coroutine_threadsafe(_wrapper(), loop)
        future.add_done_callback(self._decrement_pending)

    def submit_and_wait(
        self, task: SeedingTask, *, timeout: Optional[float] = None, label: str = ""
    ) -> Any:
        """Schedule *task* and block the caller until it completes.

        Parameters
        ----------
        task:
            A zero-argument callable (sync or async).
        timeout:
            Maximum seconds to wait.  Raises ``TimeoutError`` if exceeded.
        label:
            Optional description used in log messages.

        Returns
        -------
        Any
            The return value of *task*, or ``None`` for coroutines that return
            nothing.

        Raises
        ------
        RuntimeError, BufferError
            Same as ``submit()``.
        TimeoutError
            If the task does not complete within *timeout* seconds.
        """
        with self._closed_lock:
            if self._closed:
                raise RuntimeError(
                    f"NREMKnowledgeSeedingWorker '{self.name}' is shut down"
                )
        with self._pending_lock:
            if self._pending >= self.max_queue:
                raise BufferError(
                    f"NREMKnowledgeSeedingWorker '{self.name}' queue is full"
                )
            self._pending += 1

        loop = self._loop
        if loop is None or not loop.is_running():
            with self._pending_lock:
                self._pending -= 1
            raise RuntimeError(
                f"NREMKnowledgeSeedingWorker '{self.name}' event loop is not running"
            )

        async def _wrapper() -> Any:
            result = task()
            if asyncio.iscoroutine(result):
                return await result
            return result

        future = asyncio.run_coroutine_threadsafe(_wrapper(), loop)
        future.add_done_callback(self._decrement_pending)
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            future.cancel()
            raise TimeoutError(
                f"NREMKnowledgeSeedingWorker '{self.name}': "
                f"task timed out after {timeout}s"
            )

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    @property
    def pending_count(self) -> int:
        """Number of tasks currently queued or executing."""
        with self._pending_lock:
            return self._pending

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self, wait: bool = True) -> None:
        """Stop the worker and optionally drain remaining tasks.

        Parameters
        ----------
        wait:
            If ``True``, block until the background thread exits or
            ``drain_timeout`` elapses.
        """
        with self._closed_lock:
            if self._closed:
                return
            self._closed = True

        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(loop.stop)

        if wait:
            self._thread.join(timeout=self.drain_timeout + 2.0)
            if self._thread.is_alive():
                logger.warning(
                    "NREMKnowledgeSeedingWorker '%s' thread did not exit within timeout.",
                    self.name,
                )
            else:
                logger.info("NREMKnowledgeSeedingWorker '%s' shut down cleanly.", self.name)

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "NREMKnowledgeSeedingWorker":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.shutdown(wait=True)

    def __repr__(self) -> str:
        return (
            f"NREMKnowledgeSeedingWorker(name={self.name!r}, "
            f"pending={self.pending_count}, alive={self.is_alive})"
        )


# ---------------------------------------------------------------------------
# Built-in seeding task factories
# ---------------------------------------------------------------------------


def make_checkpoint_task(
    control_plane: Any,  # GAIAControlPlane — avoids circular import at module level
    label: str = "",
) -> SeedingTask:
    """Return a task that checkpoints the given ``GAIAControlPlane``.

    Parameters
    ----------
    control_plane:
        A ``GAIAControlPlane`` instance with a ``checkpoint()`` method.
    label:
        Checkpoint filename label.
    """
    def _task() -> None:
        try:
            path = control_plane.checkpoint(label=label or "nrem")
            if path:
                logger.debug("NREM checkpoint saved: %s", path)
        except Exception:
            logger.error("NREM checkpoint task failed", exc_info=True)

    _task.__name__ = f"nrem_checkpoint[{label or 'nrem'}]"
    return _task


def make_history_export_task(
    control_plane: Any,
    export_path: Union[str, Path],
) -> SeedingTask:
    """Return a task that exports the hand-off history to a JSON file.

    The export captures a snapshot of the graph's current hand-off history
    without blocking inference.  Useful for offline analysis or rehydrating a
    fresh graph with historical routing patterns.

    Parameters
    ----------
    control_plane:
        A ``GAIAControlPlane`` instance.
    export_path:
        Destination JSON file path.
    """
    import json as _json
    from pathlib import Path as _Path

    dest = _Path(export_path).resolve()

    def _task() -> None:
        try:
            history = control_plane.graph.handoff_history
            payload = {
                "graph_id": control_plane.graph.graph_id,
                "exported_at": time.time(),
                "handoff_count": len(history),
                "handoffs": [h.to_dict() for h in history],
            }
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_text(_json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            import os as _os
            _os.replace(tmp, dest)
            logger.debug("NREM history export saved: %s (%d handoffs)", dest, len(history))
        except Exception:
            logger.error("NREM history export task failed", exc_info=True)

    _task.__name__ = f"nrem_history_export[{dest.name}]"
    return _task


def make_weight_annealing_task(
    control_plane: Any,
    annealing_factor: float = 0.98,
) -> SeedingTask:
    """Return a task that gently anneals all ring weights toward the uniform distribution.

    This models the consolidation phase of NREM sleep: routing biases accumulated
    during waking inference are softened, preventing runaway preference collapse
    while preserving the relative ordering of ring weights.

    The update rule is::

        w_r ← w_r * annealing_factor + (1 - annealing_factor) / num_rings

    which is a convex combination between the current distribution and uniform.

    Parameters
    ----------
    control_plane:
        A ``GAIAControlPlane`` instance.
    annealing_factor:
        Interpolation coefficient in [0, 1].  Values close to 1 preserve the
        current distribution; 0 resets to uniform immediately.
    """
    if not 0.0 <= annealing_factor <= 1.0:
        raise ValueError("annealing_factor must be in [0, 1]")

    def _task() -> None:
        try:
            graph = control_plane.graph
            num_rings = graph.num_rings
            uniform = 1.0 / num_rings
            current = graph.decay_schedule.weights
            annealed = [
                w * annealing_factor + (1.0 - annealing_factor) * uniform
                for w in current
            ]
            graph.decay_schedule.inject(annealed)
            logger.debug(
                "NREM annealing applied (factor=%.4f): %s",
                annealing_factor,
                [f"{w:.4f}" for w in graph.decay_schedule.weights],
            )
        except Exception:
            logger.error("NREM weight annealing task failed", exc_info=True)

    _task.__name__ = f"nrem_anneal[factor={annealing_factor:.4f}]"
    return _task


# ---------------------------------------------------------------------------
# NREM Hot-Patch Task
# ---------------------------------------------------------------------------


def make_hot_patch_task(
    control_plane: Any,
    target_ring_id: int,
    lora_delta_weights: "Sequence[float]",
    *,
    label: str = "",
) -> "SeedingTask":
    """Return a ``SeedingTask`` that formats ΔW as FP16 and calls
    ``atomic_hot_patch_slab``.

    The LoRA delta weight vector (*lora_delta_weights*) is converted to a
    contiguous CUDA FP16 tensor that meets the ``StaticSlabAllocator``
    contract (same device, contiguous, no gradient, owned by the native
    caching allocator).  The staging tensor is then passed to
    ``allocator.atomic_hot_patch_slab(page_id, staging)``, which queues an
    async CUDA device-to-device memcpy on the transfer stream **without**
    blocking the calling thread.

    GPU-free fallback
    -----------------
    When the control plane's allocator is ``None`` (CPU-only mode), or when
    ``torch.cuda`` is unavailable, the function logs a warning and returns
    immediately so that the NREM worker never blocks in CI.

    Parameters
    ----------
    control_plane:
        A ``SlabBackedGAIAControlPlane`` instance with a live
        ``slab_entry(ring_id)`` and an ``allocator`` attribute.
    target_ring_id:
        The ring whose VRAM slab receives the patch.
    lora_delta_weights:
        The LoRA ΔW values as a plain Python sequence of floats.  Only the
        first ``numel(slab_view)`` elements are used if the sequence is
        longer than the slab.
    label:
        Optional human-readable label for log messages.

    Returns
    -------
    SeedingTask
        A zero-argument callable suitable for submission to
        ``NREMKnowledgeSeedingWorker.submit()``.
    """

    def _task() -> None:  # noqa: D401
        allocator = getattr(control_plane, "allocator", None)
        entry = control_plane.slab_entry(target_ring_id)

        if allocator is None:
            logger.warning(
                "make_hot_patch_task: allocator is None (CPU-only mode); "
                "hot-patch skipped for ring %d.",
                target_ring_id,
            )
            return

        if entry is None:
            logger.warning(
                "make_hot_patch_task: ring %d has no live slab entry; "
                "hot-patch skipped.",
                target_ring_id,
            )
            return

        # ------------------------------------------------------------------
        # Build a contiguous CUDA FP16 staging tensor.
        # ------------------------------------------------------------------
        # The staging tensor must satisfy these constraints from bindings.cpp:
        #   • dtype = torch.float16
        #   • device matches the slab (same CUDA device)
        #   • contiguous (no strides)
        #   • no gradient
        #   • owned by PyTorch's native CUDA caching allocator
        #   • must NOT alias pool memory (we always allocate fresh)
        # ------------------------------------------------------------------
        try:
            import torch  # deferred so the module loads without CUDA

            default_device = "cuda" if torch.cuda.is_available() else "cpu"
            device = getattr(entry, "device", None) or getattr(
                entry.tensor_view, "device", default_device
            )
            tensor_view = getattr(entry, "tensor_view", None)
            max_numel: int = (
                tensor_view.numel()
                if tensor_view is not None and hasattr(tensor_view, "numel")
                else len(lora_delta_weights)
            )
            numel = min(len(lora_delta_weights), max_numel)

            staging: torch.Tensor = torch.tensor(
                list(lora_delta_weights[:numel]),
                dtype=torch.float16,
                device=device,
            ).contiguous()

            # Queue async copy — does NOT block the calling thread.
            allocator.atomic_hot_patch_slab(entry.page_id, staging, expected_ring_id=target_ring_id)

            logger.debug(
                "NREM hot-patch queued%s: ring=%d page=%d numel=%d device=%s",
                f" ({label!r})" if label else "",
                target_ring_id,
                entry.page_id,
                numel,
                device,
            )

        except Exception:
            logger.error(
                "make_hot_patch_task: failed for ring %d", target_ring_id, exc_info=True
            )

    _tag = label or f"ring={target_ring_id}"
    _task.__name__ = f"nrem_hot_patch[{_tag}]"
    return _task


# ---------------------------------------------------------------------------
# WakeSleepScheduler
# ---------------------------------------------------------------------------


class WakeSleepScheduler:
    """Periodic NREM seeding scheduler.

    Manages a fleet of ``NREMKnowledgeSeedingWorker`` instances and dispatches
    seeding tasks on a configurable interval using a dedicated scheduler thread.

    The scheduler does **not** block the main inference stream.  It runs its
    own lightweight loop in a daemon thread, waking up at ``interval`` seconds
    to check whether any registered periodic tasks are due.

    Parameters
    ----------
    interval:
        Seconds between seeding cycles.  Minimum 1 second.
    num_workers:
        Number of ``NREMKnowledgeSeedingWorker`` instances to create.
        Work is dispatched round-robin across workers.
    worker_max_queue:
        ``max_queue`` forwarded to each worker.
    worker_drain_timeout:
        ``drain_timeout`` forwarded to each worker.
    """

    def __init__(
        self,
        interval: float = 60.0,
        num_workers: int = 1,
        worker_max_queue: int = 256,
        worker_drain_timeout: float = 30.0,
    ) -> None:
        if interval < 1.0:
            raise ValueError("interval must be >= 1 second")
        if num_workers < 1:
            raise ValueError("num_workers must be a positive integer")

        self.interval = interval

        self._lock = threading.RLock()
        self._closed = False
        self._closed_event = threading.Event()

        # Create worker pool.
        self._workers: List[NREMKnowledgeSeedingWorker] = [
            NREMKnowledgeSeedingWorker(
                name=f"nrem_worker_{i}",
                max_queue=worker_max_queue,
                drain_timeout=worker_drain_timeout,
            )
            for i in range(num_workers)
        ]
        self._rr_index: int = 0  # round-robin counter

        # Registered periodic seeding task entries.
        # Each entry: {"task": SeedingTask, "label": str, "last_run": float, "every_n": int, "tick": int}
        self._periodic_tasks: List[Dict[str, Any]] = []

        # Scheduler thread.
        self._scheduler_thread = threading.Thread(
            target=self._scheduler_loop,
            name="gaia.wake_sleep_scheduler",
            daemon=True,
        )
        self._scheduler_thread.start()
        logger.info(
            "WakeSleepScheduler started (interval=%.1fs, workers=%d)",
            interval, num_workers,
        )

    # ------------------------------------------------------------------
    # Task registration
    # ------------------------------------------------------------------

    def register(
        self,
        task: SeedingTask,
        *,
        label: str = "",
        every_n_cycles: int = 1,
    ) -> None:
        """Register a periodic seeding task.

        Parameters
        ----------
        task:
            A zero-argument sync or async callable.
        label:
            Human-readable name for logging.
        every_n_cycles:
            Run *task* every this many scheduler cycles (default: every cycle).
        """
        if every_n_cycles < 1:
            raise ValueError("every_n_cycles must be a positive integer")
        with self._lock:
            if self._closed:
                raise RuntimeError("WakeSleepScheduler is shut down")
            self._periodic_tasks.append({
                "task": task,
                "label": label or getattr(task, "__name__", repr(task)),
                "every_n": every_n_cycles,
                "tick": 0,
            })
            logger.debug(
                "WakeSleepScheduler: registered task '%s' (every %d cycles)",
                label, every_n_cycles,
            )

    def unregister_all(self) -> None:
        """Remove all registered periodic tasks."""
        with self._lock:
            count = len(self._periodic_tasks)
            self._periodic_tasks.clear()
            logger.debug("WakeSleepScheduler: unregistered %d tasks.", count)

    # ------------------------------------------------------------------
    # On-demand submission
    # ------------------------------------------------------------------

    def dispatch(self, task: SeedingTask, *, label: str = "") -> None:
        """Submit a one-shot task to the next available worker (non-blocking).

        Parameters
        ----------
        task:
            A zero-argument sync or async callable.
        label:
            Optional description for logging.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("WakeSleepScheduler is shut down")
            worker = self._pick_worker()
        worker.submit(task, label=label)

    def _pick_worker(self) -> NREMKnowledgeSeedingWorker:
        """Round-robin worker selection (caller must hold ``_lock``)."""
        worker = self._workers[self._rr_index % len(self._workers)]
        self._rr_index += 1
        return worker

    # ------------------------------------------------------------------
    # Scheduler loop
    # ------------------------------------------------------------------

    def _scheduler_loop(self) -> None:
        """Main body of the scheduler thread.

        Sleeps for ``interval`` seconds between cycles (using an event so that
        ``shutdown()`` can interrupt mid-sleep cleanly).
        """
        while True:
            stopped = self._closed_event.wait(timeout=self.interval)
            if stopped:
                break  # Scheduler was shut down.

            with self._lock:
                if self._closed:
                    break
                tasks_to_run = []
                for entry in self._periodic_tasks:
                    entry["tick"] += 1
                    if entry["tick"] % entry["every_n"] == 0:
                        tasks_to_run.append((entry["task"], entry["label"]))

            for task, label in tasks_to_run:
                try:
                    worker = None
                    with self._lock:
                        if not self._closed:
                            worker = self._pick_worker()
                    if worker is not None:
                        worker.submit(task, label=label)
                except (RuntimeError, BufferError):
                    logger.warning(
                        "WakeSleepScheduler: could not submit task '%s'", label, exc_info=True
                    )

        logger.info("WakeSleepScheduler: scheduler loop exited.")

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    @property
    def worker_count(self) -> int:
        return len(self._workers)

    @property
    def total_pending(self) -> int:
        return sum(w.pending_count for w in self._workers)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self, wait: bool = True) -> None:
        """Stop the scheduler and all workers.

        Parameters
        ----------
        wait:
            If ``True``, block until all worker threads have exited.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True

        self._closed_event.set()
        if wait:
            self._scheduler_thread.join(timeout=5.0)
            for worker in self._workers:
                worker.shutdown(wait=True)
        logger.info("WakeSleepScheduler shut down.")

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "WakeSleepScheduler":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.shutdown(wait=True)

    def __repr__(self) -> str:
        return (
            f"WakeSleepScheduler(interval={self.interval}s, "
            f"workers={self.worker_count}, "
            f"pending={self.total_pending}, "
            f"tasks={len(self._periodic_tasks)})"
        )
