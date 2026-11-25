"""Stress real Dynamic Ring leases, native GPU reads and trained NREM copies."""

import argparse
from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from itertools import count
import json
import os
from pathlib import Path
from random import Random
from statistics import median, quantiles
import subprocess
from threading import Thread
from time import perf_counter

import torch
from torch.nn import functional as F

from core.neural_os_control import (DEFAULT_SLAB_PAGE_BYTES, AsymmetricDecaySchedule, IntentMatcher,
                                    ObsidianRingGraph, SlabBackedGAIAControlPlane)
from core.wake_sleep import NREMKnowledgeSeedingWorker
from moe2council.native_slab import load_native


def latency(values):
    pct = quantiles(values, n=100, method="inclusive")
    return dict(p50=median(values), p95=pct[94], p99=pct[98], max=max(values))


def memory():
    free, total = torch.cuda.mem_get_info()
    return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                device_used=total - free)


class TimedLock:
    """Measure the acquisition of an existing Python routing lock."""

    def __init__(self, lock, samples):
        self.lock, self.samples = lock, samples

    def __enter__(self):
        start = perf_counter()
        result = self.lock.__enter__()
        self.samples.append((perf_counter() - start) * 1000)
        return result

    def __exit__(self, *exc):
        return self.lock.__exit__(*exc)


class GPUClocks:
    """Collect 1 Hz hardware telemetry from one NVML client during the run."""

    def __enter__(self):
        self.samples = []
        self.process = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,utilization.gpu,temperature.gpu,power.draw,pstate",
             "--format=csv,noheader,nounits", "-lms", "1000"],
            stdout=subprocess.PIPE, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.thread = Thread(target=self.collect, daemon=True)
        self.thread.start()
        return self

    def collect(self):
        for line in self.process.stdout:
            now = perf_counter()
            fields = line.strip().split(", ")
            if len(fields) != 6 or not fields[-1].startswith("P"):
                continue
            try:
                sm, mem, util, temp, power = map(float, fields[:5])
            except ValueError:
                continue
            self.samples.append((now, dict(sm_mhz=sm, memory_mhz=mem, utilization_pct=util,
                                           temperature_c=temp, power_w=power, pstate=fields[-1])))

    def window(self, start, end):
        samples = [dict(seconds_into_window=when - start, **sample)
                   for when, sample in self.samples if start <= when < end]
        if not samples:
            raise RuntimeError("No NVIDIA GPU telemetry was received during the measurement window")
        return samples

    def __exit__(self, *exc):
        self.process.terminate()
        self.process.wait(timeout=5)
        self.thread.join(timeout=5)
        self.process.stdout.close()


class ProjectionTiming:
    names = ("queue_wait", "gpu_projection", "host_completion_tail")
    tail_names = ("end_to_host_completion_check", "completion_after_check_or_end")

    def __init__(self, allocator, rings, event_factory=None):
        self.allocator = allocator
        event_factory = event_factory or torch.cuda.Event
        self.starts = [event_factory(enable_timing=True) for _ in range(rings)]
        self.ends = [event_factory(enable_timing=True) for _ in range(rings)]
        self.origin = event_factory(enable_timing=True)
        self.anchor = event_factory(enable_timing=True)
        self.submitted = [0.0] * rings
        self.checked = [0.0] * rings
        self.completed = [0.0] * rings
        allocator.run_on_compute_stream(self.origin.record)
        self.calibrate()

    def calibrate(self):
        """Bracket the CUDA event on the host and use the shortest round trip."""
        def probe():
            start = perf_counter()
            self.anchor.record()
            self.anchor.synchronize()
            end = perf_counter()
            return (end - start, (start + end) / 2, self.origin.elapsed_time(self.anchor))

        return min(self.allocator.run_on_compute_stream(probe) for _ in range(9))

    def collect(self, order, samples):
        for slot in order:
            start, end = self.starts[slot], self.ends[slot]
            samples.append((self.submitted[slot], self.origin.elapsed_time(start),
                            start.elapsed_time(end), self.checked[slot], self.completed[slot]))

    @staticmethod
    def stages(samples, before, after):
        _, host_before, gpu_before = before
        _, host_after, gpu_after = after
        host_seconds_per_gpu_ms = (host_after - host_before) / (gpu_after - gpu_before)
        stages = {name: [] for name in (*ProjectionTiming.names, *ProjectionTiming.tail_names)}
        for submit, gpu_start, gpu_ms, checked, complete in samples:
            host_start = host_before + (gpu_start - gpu_before) * host_seconds_per_gpu_ms
            host_end = host_start + gpu_ms / 1000
            stages["queue_wait"].append((host_start - submit) * 1000)
            stages["gpu_projection"].append(gpu_ms)
            stages["host_completion_tail"].append((complete - host_end) * 1000)
            stages["end_to_host_completion_check"].append(max(0.0, checked - host_end) * 1000)
            stages["completion_after_check_or_end"].append((complete - max(checked, host_end)) * 1000)
        return stages


class Workload:
    rows, width = 4096, 8192

    def __init__(self, allocator, worker, rings, profile, max_in_flight, stage_timing, completion_mode,
                 intent_cache, novel_intents, native_dispatch=True):
        if self.rows * self.width * 2 != allocator.page_bytes:
            raise ValueError("The projection must fill one FP16 page")
        self.allocator, self.worker, self.rings = allocator, worker, rings
        self.in_flight_limit = min(max_in_flight or rings, rings)
        self.completion_mode = completion_mode
        self.polled_completions = 0
        self.peak_in_flight = 0
        matcher = IntentMatcher() if intent_cache else IntentMatcher(cache_size=0)
        self.plane = SlabBackedGAIAControlPlane(ObsidianRingGraph(num_rings=3), slab_allocator=allocator,
                                               intent_matcher=matcher)
        self.lock_times = {"intent_matcher": [], "slab_registry": [], "native_callback_entry": []} if profile else None
        if self.lock_times is not None:
            matcher, registry = self.plane.intent_matcher, self.plane._slab_registry
            matcher._lock = TimedLock(matcher._lock, self.lock_times["intent_matcher"])
            registry._lock = TimedLock(registry._lock, self.lock_times["slab_registry"])
        self.schedule = AsymmetricDecaySchedule(rings, fast_decay=0.85, slow_decay=0.99)
        self.plane.begin_request()
        self.novel_intents = novel_intents
        self.intent_rng = Random(2026)
        self.intents = None if novel_intents else torch.eye(rings * 2).tolist()
        self.next_intent = rings
        self.slots = list(range(rings))
        self.spare = list(range(rings, rings * 2))
        self.victim = 0
        self.evictions = self.shifts = 0
        self.addresses = {}
        self.native_dispatch = native_dispatch
        self.entries = [self.admit(intent) for intent in self.slots]
        self.producer = torch.cuda.Stream()
        self.x = torch.ones(self.width, device="cuda", dtype=torch.float16)
        self.outputs = torch.empty(rings, self.rows, device="cuda", dtype=torch.float16)
        self.output_rows = list(self.outputs.unbind(0))
        self.native_events = native_dispatch and hasattr(allocator, "event")
        event_factory = allocator.event if self.native_events else torch.cuda.Event
        self.timing = ProjectionTiming(allocator, rings, event_factory) if stage_timing else None
        self.completions = self.timing.ends if self.timing else [event_factory() for _ in self.slots]
        self.base = torch.zeros((2, self.width), dtype=torch.float32, device="cuda")
        self.base[0, 0] = 1
        self.a = self.x.float() / self.width
        self.labels = [torch.tensor([i], device="cuda") for i in (0, 1)]
        self.expected = [0] * rings
        self.patch_metrics = []
        self.pending = None
        self.starts = [0.0] * rings
        torch.cuda.synchronize()

    def novel_embedding(self):
        return self.intent_rng.choices((-1.0, 1.0), k=64)

    def admit(self, intent):
        embedding = self.novel_embedding() if self.novel_intents else self.intents[intent]
        ring, _, is_new = self.plane.route_intent(embedding)
        if self.novel_intents and not is_new:
            raise RuntimeError("A novel-intent probe matched a prior prototype")
        if self.plane.slab_entry(ring) is None:
            self.plane.acquire_ring_slab(ring)
        entry = self.plane.slab_entry(ring)
        page = entry.tensor_view
        if self.addresses.setdefault(entry.page_id, page.data_ptr()) != page.data_ptr():
            raise RuntimeError("A physical page moved")

        def initialize():
            page[0] = 1
            page[2 * self.width] = intent % 1024 + 1

        if self.native_dispatch and hasattr(self.allocator, "write_scalar"):
            self.allocator.write_scalar(entry.page_id, 0, 1, expected_ring_id=ring)
            self.allocator.write_scalar(entry.page_id, 2 * self.width, intent % 1024 + 1, expected_ring_id=ring)
        else:
            self.allocator.run_on_compute_stream(initialize)
        return ring, entry

    def start_patch(self, slot):
        future = Future()
        ring_id, entry = self.entries[slot]
        target = 1 - self.expected[slot]

        def fit_and_publish():
            try:
                start = perf_counter()
                with torch.cuda.stream(self.producer), torch.enable_grad():
                    b = torch.zeros(2, device=self.base.device, requires_grad=True)
                    base_logits = self.base.sum(dim=1)
                    loss = F.cross_entropy((base_logits + b).unsqueeze(0), self.labels[target])
                    grad, = torch.autograd.grad(loss, b)
                    with torch.no_grad():
                        weight = (self.base + (-2.0 * grad[:, None]) * self.a).to(torch.float16)
                        patched_logits = (weight.float() @ self.x.float()).unsqueeze(0)
                        reduced_loss = F.cross_entropy(patched_logits, self.labels[target]).item()
                        initial_loss = loss.item()
                        if patched_logits.argmax().item() != target or reduced_loss >= initial_loss:
                            raise RuntimeError("Rank-one update failed to learn the target")
                        self.allocator.atomic_hot_patch_slab(entry.page_id, weight,
                                                            expected_ring_id=ring_id)
                        future.set_result(dict(target=target, before_ce=initial_loss, after_ce=reduced_loss,
                                               patch_bytes=weight.nbytes, fit_and_submit_ms=(perf_counter() - start) * 1000))
            except Exception as error:
                future.set_exception(error)

        self.pending = slot, future
        self.worker.submit(fit_and_publish, label=f"ring_{self.entries[slot][0]}")

    def maybe_rotate(self, active):
        novelty = [0.0] * self.rings
        novelty[self.victim] = 1.0
        weights = self.schedule.step(active, novelty)
        if weights[self.victim] > self.plane.eviction_threshold or (
                self.pending is not None and self.pending[0] == self.victim):
            return
        retired = self.slots[self.victim]
        incoming = self.spare.pop(0)
        self.spare.append(retired)
        self.replace(self.victim, incoming)
        self.schedule.reset()
        self.victim = (self.victim + 1) % self.rings

    def replace(self, slot, incoming):
        old, old_entry = self.entries[slot]
        address = old_entry.tensor_view.data_ptr()
        if not self.plane.evict_ring_slab(old):
            raise RuntimeError("The replacement victim did not hold a live lease")
        new, entry = self.admit(incoming)
        if new == old or entry.page_id != old_entry.page_id or entry.tensor_view.data_ptr() != address:
            raise RuntimeError("Expected the recycled page to back a different Dynamic Ring")
        self.slots[slot], self.entries[slot] = incoming, (new, entry)
        self.expected[slot] = 0
        self.evictions += 1

    def wave(self, order, samples, stage_samples=None):
        # Sample the worker's submission before enqueuing this wave. The native
        # compute stream already waits for the corresponding CUDA copy event.
        ready = self.pending is not None and self.pending[1].done()
        if ready:
            slot, future = self.pending
            patch = future.result()
            self.expected[slot] = patch["target"]
        active = next(slot for slot in order if slot != self.victim)
        wave_started = perf_counter()
        if not self.novel_intents:
            self.maybe_rotate(active)

        def submit(slot):
            if self.lock_times is not None:
                self.lock_times["native_callback_entry"].append((perf_counter() - callback_requested) * 1000)
            page = self.entries[slot][1].tensor_view
            if self.timing is not None:
                self.timing.starts[slot].record()
            if self.native_dispatch and hasattr(self.allocator, "matvec"):
                ring, entry = self.entries[slot]
                self.allocator.matvec(entry.page_id, self.x, self.output_rows[slot], expected_ring_id=ring)
            else:
                torch.mv(page.view(self.rows, self.width), self.x, out=self.outputs[slot])
            self.completions[slot].record()

        def complete(slot, *, poll=False):
            checked = perf_counter() if stage_samples is not None else None
            if poll:
                if not self.completions[slot].query():
                    return False
            else:
                self.completions[slot].synchronize()
            if samples is not None:
                observed = perf_counter()
                samples.append((observed - self.starts[slot]) * 1000)
                if self.timing is not None:
                    self.timing.checked[slot] = checked
                    self.timing.completed[slot] = observed
            self.polled_completions += poll
            return True

        pending = deque()
        for index, slot in enumerate(order):
            if len(pending) == self.in_flight_limit:
                complete(pending.popleft())
            self.starts[slot] = wave_started if index == 0 else perf_counter()
            if self.novel_intents:
                self.replace(slot, self.next_intent)
                self.next_intent += 1
            else:
                ring, _, is_new = self.plane.route_intent(self.intents[self.slots[slot]])
                if is_new or ring != self.entries[slot][0]:
                    raise RuntimeError("Intent routed away from its live ring")
            callback_requested = perf_counter() if self.lock_times is not None or self.timing is not None else None
            if self.timing is not None:
                self.timing.submitted[slot] = callback_requested
            self.allocator.run_on_compute_stream(lambda: submit(slot))
            pending.append(slot)
            self.peak_in_flight = max(self.peak_in_flight, len(pending))
            # Events share one compute stream. If the oldest is pending, all
            # later events are pending too. Poll between submissions and block
            # only when the cap or the final drain requires it.
            if self.completion_mode == "poll":
                while pending and complete(pending[0], poll=True):
                    pending.popleft()

        while pending:
            complete(pending.popleft())
        if stage_samples is not None:
            self.timing.collect(order, stage_samples)
        logits = self.allocator.run_on_compute_stream(lambda: self.outputs[:, :3].tolist())
        for slot, (first, second, marker) in enumerate(logits):
            if marker != self.slots[slot] % 1024 + 1:
                raise RuntimeError("A request read another ring's slab")
            observed = int(second > first)
            if (self.pending is None or ready or self.pending[0] != slot) and observed != self.expected[slot]:
                raise RuntimeError("A ring projection returned the wrong teacher class")
        if ready:
            self.patch_metrics.append(patch)
            self.pending = None
        self.shifts += self.rings


def run_case(allocator, worker, rings, windows, window_seconds, telemetry=None, *,
             max_in_flight=None, stage_timing=False, completion_mode="poll", intent_cache=True, novel_intents=False,
             native_dispatch=True):
    with torch.no_grad():
        session = Workload(allocator, worker, rings, profile=telemetry is not None,
                           max_in_flight=max_in_flight, stage_timing=stage_timing,
                           completion_mode=completion_mode, intent_cache=intent_cache, novel_intents=novel_intents,
                           native_dispatch=native_dispatch)
        patch_cursor = count()
        wave = 0
        patch_deadline = 0.0

        def run_window(seconds, samples, stage_samples=None):
            nonlocal wave, patch_deadline
            deadline = perf_counter() + seconds
            while perf_counter() < deadline:
                head = wave % rings
                order = list(range(head, rings)) + list(range(head))
                if worker is not None and session.pending is None and perf_counter() >= patch_deadline:
                    slot = next(patch_cursor) % rings
                    session.start_patch(slot)
                    patch_deadline = perf_counter() + 0.20
                session.wave(order, samples, stage_samples)
                wave += 1

        run_window(6, None)
        if session.pending is not None:
            session.pending[1].result(timeout=20)
            session.wave(list(range(rings)), None)
        torch.cuda.synchronize()
        start_memory = memory()
        start_evictions, start_shifts = session.evictions, session.shifts
        start_patches = len(session.patch_metrics)
        start_polled = session.polled_completions
        matcher = session.plane.intent_matcher
        start_prototypes = matcher.prototype_count()
        start_hits, start_misses, _ = matcher.cache_stats()
        all_samples, observations = [], []
        all_stages = {name: [] for name in (*ProjectionTiming.names, *ProjectionTiming.tail_names)}
        session.peak_in_flight = 0
        for index in range(windows):
            samples = []
            stage_samples = [] if stage_timing else None
            if stage_timing:
                before_clock = session.timing.calibrate()
            if telemetry is not None:
                for values in session.lock_times.values():
                    values.clear()
            start = perf_counter()
            run_window(window_seconds, samples, stage_samples)
            end = perf_counter()
            if stage_timing:
                after_clock = session.timing.calibrate()
            all_samples.extend(samples)
            observations.append(dict(window=index + 1, seconds=end - start,
                                     requests=len(samples), latency_ms=latency(samples), memory_bytes=memory(),
                                     addf_evictions=0 if novel_intents else session.evictions - start_evictions,
                                     capacity_evictions=session.evictions - start_evictions if novel_intents else 0,
                                     verified_patches=len(session.patch_metrics) - start_patches))
            row = observations[-1]
            row["intent_prototypes"] = matcher.prototype_count()
            row["polled_completions"] = session.polled_completions - start_polled
            diagnostics = ""
            if stage_timing:
                if len(stage_samples) != len(samples):
                    raise RuntimeError("Missing request stage measurements")
                stages = session.timing.stages(stage_samples, before_clock, after_clock)
                row["stage_timing_ms"] = {name: latency(values) for name, values in stages.items()}
                row["clock_anchor_half_width_ms"] = 500 * max(before_clock[0], after_clock[0])
                for name, values in stages.items():
                    all_stages[name].extend(values)
                stage_p99 = "/".join(f"{row['stage_timing_ms'][name]['p99']:.2f}" for name in ProjectionTiming.names)
                diagnostics = f", stage p99 {stage_p99} ms"
            if telemetry is not None:
                row["gpu_samples"] = telemetry.window(start, end)
                row["lock_timing_ms"] = {name: latency(values) for name, values in session.lock_times.items()}
                clocks = row["gpu_samples"]
                locks = row["lock_timing_ms"]
                diagnostics += (f", SM {median(s['sm_mhz'] for s in clocks):.0f} MHz, "
                               f"memory {median(s['memory_mhz'] for s in clocks):.0f} MHz, "
                               f"lock p99 {locks['intent_matcher']['p99'] * 1000:.2f}/"
                               f"{locks['slab_registry']['p99'] * 1000:.2f} us, "
                               f"callback p99 {locks['native_callback_entry']['p99'] * 1000:.2f} us")
            print(f"{rings} rings cap {max_in_flight or 'none'} window {index + 1}: {len(samples)} jobs, "
                  f"p99 {row['latency_ms']['p99']:.2f} ms, "
                  f"{row['addf_evictions'] + row['capacity_evictions']} evictions, "
                  f"{row['verified_patches']} patches{diagnostics}", flush=True)

        end_evictions, end_shifts = session.evictions, session.shifts
        end_polled = session.polled_completions
        end_prototypes = matcher.prototype_count()
        end_hits, end_misses, retained = matcher.cache_stats()
        patches = session.patch_metrics[start_patches:]
        if session.pending is not None:
            session.pending[1].result(timeout=20)
            session.wave(list(range(rings)), None)
        torch.cuda.synchronize()
        session.plane.end_request()
        if any(session.plane.slab_entry(ring) is not None for ring, _ in session.entries):
            raise RuntimeError("Request teardown retained a live Dynamic Ring")
        session.entries.clear()
        torch.cuda.synchronize()
        end_memory = memory()
        if end_evictions == start_evictions or len(session.addresses) != rings or bool(patches) != (worker is not None):
            raise RuntimeError("Stress run did not exercise the configured eviction, reuse, and patch paths")

        p99s = [row["latency_ms"]["p99"] for row in observations]
        mem_samples = [start_memory, *(row["memory_bytes"] for row in observations), end_memory]
        drift = {key: end_memory[key] - start_memory[key] for key in start_memory}
        spread = {key: max(row[key] for row in mem_samples) - min(row[key] for row in mem_samples)
                  for key in start_memory}
        elapsed = sum(row["seconds"] for row in observations)
        if any(size != rings for size in (start_prototypes, end_prototypes,
                                          *(row["intent_prototypes"] for row in observations))):
            raise RuntimeError("The routing catalog must contain only live rings")
        if novel_intents and end_evictions - start_evictions != end_shifts - start_shifts:
            raise RuntimeError("Every measured novel intent must replace one live ring")
        result = dict(rings=rings, native_events=session.native_events,
                    native_scalar_writes=session.native_dispatch and hasattr(allocator, "write_scalar"),
                    native_projection_dispatch=session.native_dispatch and hasattr(allocator, "matvec"),
                    max_in_flight=max_in_flight, peak_in_flight=session.peak_in_flight,
                    completion_mode=completion_mode, polled_completions=end_polled - start_polled,
                    intent_cache_enabled=intent_cache, novel_intents=novel_intents,
                    start_intent_prototypes=start_prototypes, end_intent_prototypes=end_prototypes,
                    requests=end_shifts - start_shifts, seconds=elapsed,
                    requests_per_second=(end_shifts - start_shifts) / elapsed, windows=observations,
                    latency_ms=latency(all_samples), addf_evictions=0 if novel_intents else end_evictions - start_evictions,
                    capacity_evictions=end_evictions - start_evictions if novel_intents else 0,
                    physical_pages_touched=len(session.addresses), verified_patches=len(patches),
                    patch_bytes=patches[0]["patch_bytes"] if patches else 0, patch_metrics=patches,
                    start_memory_bytes=start_memory, end_memory_bytes=end_memory, drift_bytes=drift,
                    memory_range_bytes=spread, stable_p99=max(p99s) <= 1.5 * median(p99s)
                    and p99s[-1] <= 1.25 * p99s[0], zero_end_drift=all(value == 0 for value in drift.values()))
        result["cleanup_scope"] = "After all ring leases are released; allocator pool and common workload buffers stay resident"
        result["intent_match_cache"] = dict(hits=end_hits - start_hits, misses=end_misses - start_misses,
                                            retained=retained)
        if stage_timing:
            result["stage_timing_ms"] = {
                name: dict(**latency(values), worst_window_p99=max(row["stage_timing_ms"][name]["p99"]
                           for row in observations), negative_samples=sum(value < 0 for value in values))
                for name, values in all_stages.items()
            }
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=int, default=12)
    parser.add_argument("--window-seconds", type=float, default=5)
    parser.add_argument("--rings", type=int, choices=(8, 16), nargs="+", default=(8, 16))
    parser.add_argument("--no-nrem", action="store_true", help="Disable the NREM worker and patch submissions")
    parser.add_argument("--no-intent-cache", action="store_true", help="Score all prototypes on every intent lookup")
    parser.add_argument("--novel-intents", action="store_true", help="Admit a new intent on every request with a fixed resident count")
    parser.add_argument("--telemetry", action="store_true", help="Sample GPU clocks and host lock acquisition times")
    parser.add_argument("--stage-timing", action="store_true", help="Measure calibrated queue, projection and completion intervals")
    parser.add_argument("--python-dispatch", action="store_true", help="Compare Python event/stream lookup and scalar initialization with native dispatch")
    parser.add_argument("--max-in-flight", type=int, help="Limit submitted requests awaiting completion per wave")
    parser.add_argument("--completion-mode", choices=("poll", "fifo"), default="poll",
                        help="Poll completed events between submissions, or use the original FIFO drain")
    parser.add_argument("--compare-uncapped", action="store_true", help="Also run uncapped cases where the cap changes dispatch")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/sustained_dynamic_rings.json"))
    args = parser.parse_args()
    if args.windows < 2 or args.window_seconds < 1:
        parser.error("Use at least two windows of at least one second each")
    if args.max_in_flight is not None and args.max_in_flight < 1:
        parser.error("--max-in-flight must be positive")
    if args.compare_uncapped and args.max_in_flight is None:
        parser.error("--compare-uncapped requires --max-in-flight")
    if args.novel_intents and not args.no_nrem:
        parser.error("--novel-intents requires --no-nrem because each request replaces a live lease")
    configs = [(rings, None) for rings in args.rings] if args.compare_uncapped else []
    configs += [(rings, args.max_in_flight) for rings in args.rings
                if not args.compare_uncapped or args.max_in_flight < rings]
    allocator_type = load_native().StaticSlabAllocator
    allocator = allocator_type(page_bytes=DEFAULT_SLAB_PAGE_BYTES)
    worker_context = nullcontext() if args.no_nrem else NREMKnowledgeSeedingWorker(name="sustained_rings")
    with worker_context as worker, (GPUClocks() if args.telemetry else nullcontext()) as telemetry:
        cases = [run_case(allocator, worker, rings, args.windows, args.window_seconds, telemetry,
                          max_in_flight=cap, stage_timing=args.stage_timing,
                          completion_mode=args.completion_mode, intent_cache=not args.no_intent_cache,
                          novel_intents=args.novel_intents, native_dispatch=not args.python_dispatch) for rings, cap in configs]
    # Exhaust the pool after teardown to prove every lease was returned.
    leases = [allocator.acquire_slab(ring) for ring in range(allocator.page_count)]
    for page, _ in leases:
        allocator.release_slab(page)
    result = dict(gpu=torch.cuda.get_device_name(),
                  cuda_device_max_connections=os.getenv("CUDA_DEVICE_MAX_CONNECTIONS"),
                  pool_bytes=allocator.pool_bytes,
                  page_bytes=allocator.page_bytes, pool_pages=allocator.page_count,
                  all_pages_reacquired_after_teardown=len({page for page, _ in leases}) == allocator.page_count,
                  nrem_enabled=not args.no_nrem, patch_interval_seconds=None if args.no_nrem else 0.2,
                  window_seconds=args.window_seconds, stage_timing=args.stage_timing,
                  criteria=dict(worst_window_to_median_p99_limit=1.5, last_to_first_p99_limit=1.25), cases=cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for case in cases:
        print(f"{case['rings']} rings: p99 {case['latency_ms']['p99']:.2f} ms; "
              f"drift {case['drift_bytes']}; stable p99 {case['stable_p99']}", flush=True)


if __name__ == "__main__":
    main()
