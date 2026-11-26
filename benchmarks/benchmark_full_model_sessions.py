"""Interleaved real-model HTTP sessions, live rank-r bundles, and strict post-close VRAM checks."""

import argparse
from concurrent.futures import Future
from datetime import datetime, timezone
from http.client import HTTPConnection
import json
from pathlib import Path
from statistics import median
import sys
import tempfile
from threading import Thread
from time import perf_counter, sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks.benchmark_adapter_bundles import factors
from benchmarks.benchmark_streaming_sessions import memory, drift
from benchmarks.run_local_rtx2060 import latency
from examples.serve_council import load_model_and_tokenizer
from moe2council import CouncilEngine, CouncilEngineConfig
from moe2council.http_server import CouncilHTTPServer
from moe2council.native_slab import load_native


def json_request(address, method, path, body=None):
    connection = HTTPConnection(*address, timeout=60)
    try:
        if body is not None and not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False).encode()
        connection.request(method, path, body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        data = json.loads(response.read())
        if response.status not in (200, 202):
            raise AssertionError(f"HTTP {response.status}: {data}")
        return data
    finally:
        connection.close()


def publish(server, base, version):
    # Factor JSON is encoded before measurement; only the integer marker changes.
    body = base[:-1] + b',"version":' + str(version).encode() + b"}"
    job = json_request(server.server_address, "POST", "/v1/council/hot-patch", body)
    deadline = perf_counter() + 30
    while perf_counter() < deadline:
        status = json_request(server.server_address, "GET", "/v1/council/status")
        row = next(row for row in status["recent_hot_patches"] if row["id"] == job["id"])
        if row["status"] == "failed":
            raise AssertionError(row["error"])
        if row["status"] == "published":
            return dict(id=job["id"], observed_published_at=perf_counter(), vram_bytes=status["vram_bytes"])
        sleep(.005)
    raise TimeoutError("HTTP bundle publication did not finish")


def streaming_turn(server, model_id, messages, session, label, count, patch_body, version):
    connection = HTTPConnection(*server.server_address, timeout=120)
    controller, job = None, Future()
    chunks, arrivals, usage, finished = [], [], None, False
    body = json.dumps(dict(model=model_id, messages=messages, max_tokens=count, stream=True,
                           stream_options=dict(include_usage=True)), allow_nan=False).encode()
    try:
        started = perf_counter()
        connection.request("POST", "/v1/chat/completions", body,
                           {"Content-Type": "application/json", "X-Council-Session": session, "X-Council-Intent": label})
        response = connection.getresponse()
        if response.status != 200:
            raise AssertionError(response.read().decode())
        while True:
            line = response.readline()
            if not line:
                break
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                finished = True
                break
            frame = json.loads(line[6:])
            if "error" in frame:
                raise AssertionError(frame["error"])
            if "usage" in frame:
                usage = frame["usage"]
            for choice in frame["choices"]:
                content = choice["delta"].get("content", "")
                if content:
                    arrivals.append(perf_counter() - started)
                    chunks.append(content)
                    if controller is None:
                        def patch():
                            try:
                                job.set_result(publish(server, patch_body, version))
                            except BaseException as error:
                                job.set_exception(error)
                        controller = Thread(target=patch, daemon=True)
                        controller.start()
        elapsed = perf_counter() - started
    finally:
        connection.close()
        if controller is not None:
            controller.join(65)
            if controller.is_alive():
                raise TimeoutError("HTTP patch client did not stop")
    if not finished or usage is None or len(arrivals) < 3 or controller is None:
        raise AssertionError("Incomplete SSE completion, usage, or live patch")
    publication = job.result()
    intervals = [(b - a) * 1000 for a, b in zip(arrivals, arrivals[1:])]
    return dict(content="".join(chunks), usage=usage, ttft_ms=arrivals[0] * 1000,
                elapsed_seconds=elapsed, tokens_per_second=usage["completion_tokens"] / elapsed,
                client_chunk_latency_ms=latency(intervals), client_chunk_intervals_ms=intervals,
                publication=publication)


@torch.inference_mode()
def snapshot(engine, session):
    with engine.compute_stream_context():
        kernel = engine._sessions[session]["kernel"]
        length = kernel.cache.get_seq_length()
        return dict(kernel_id=id(kernel), graph_id=id(kernel._intent_decode_graph[0]),
                    pointers=kernel.pointers(), length=length, intent_ring=kernel.intent_ring,
                    prefix=[bank.storage()[:, :length].cpu() for bank in (*kernel.cache.keys, *kernel.cache.values)],
                    context=kernel.context.storage()[:, :length].cpu(),
                    markers=[float(page[-1].item()) for page in kernel._intent_decode_pages],
                    logits=kernel.last_decode_logits.cpu())


@torch.inference_mode()
def probe(engine, session, ring):
    with engine.compute_stream_context():
        kernel = engine._sessions[session]["kernel"]
        for adapter, target in zip(kernel.adapters, kernel._intent_decode_pages):
            target.copy_(engine._ring_pages[ring][adapter.offset:adapter.offset + adapter.numel_required])
        kernel._intent_decode_graph[0].replay()
        return kernel._intent_decode_logits.cpu()


def trial(server, traces, encoded, variants, count):
    engine = server.engine
    if 1 not in engine._ring_pages:
        engine.acquire_ring(1)
    for label, ring, embedding in (("first", 0, [1., 0.]), ("second", 1, [0., 1.])):
        engine.register_intent(label, ring, embedding)
        event = engine.patch_bundle(ring, variants[0], version=1, wait=True)
        if event is not None:
            event.synchronize()
    del event
    before = memory()
    torch.cuda.reset_peak_memory_stats(engine.device)
    histories = {name: [dict(role="user", content=f"Count from {start} to {start + 200}, writing each integer on a new line. Continue without summarizing.")]
                 for name, start in (("session-a", 1), ("session-b", 201))}
    previous, states, rows = {}, {0: (0, 1), 1: (0, 1)}, []
    peak = before["device_used"]
    try:
        for turn in range(3):
            for index, session in enumerate(histories):
                ring = (turn + index + 1) % 2
                label = "first" if ring == 0 else "second"
                variant, version = states[ring]
                variant, version = 1 - variant, version + 1
                row = streaming_turn(server, server.model_id, histories[session], session, label, count,
                                     encoded[ring][variant], version)
                trace = traces[session]
                if len(trace) != row["usage"]["completion_tokens"] or len(trace) < 8:
                    raise AssertionError("Missing server tokens or too short a live-patch window")
                current = server.inference_worker.submit(snapshot, engine, session).result(timeout=30)
                if current["intent_ring"] != ring or current["markers"] != [version] * len(engine._adapter_layouts):
                    raise AssertionError("The timed graph did not consume a complete selected-intent bundle")
                if current["logits"].argmax(-1).item() != trace[-1][1]:
                    raise AssertionError("The final streamed token differs from its actual graph logits")
                if session in previous:
                    old = previous[session]
                    if any(current[key] != old[key] for key in ("kernel_id", "graph_id", "pointers")):
                        raise AssertionError("A later turn recaptured graphs or replaced its KV storage")
                    if row["usage"]["prompt_tokens_details"]["cached_tokens"] != old["length"]:
                        raise AssertionError("HTTP transcript prefix was not reused")
                    for now, prefix in zip(current["prefix"], old["prefix"]):
                        torch.testing.assert_close(now[:, :old["length"]], prefix, rtol=0, atol=0)
                if len(engine.session_cache.slots) != 1:
                    raise AssertionError('Full-model stress must use one GPU KV slot')
                for name, old in previous.items():
                    if name == session:
                        continue
                    saved = engine.session_cache.offloaded.get(name)
                    if saved is None or saved.length != old['length']:
                        raise AssertionError('Inactive session lost its independent host state')
                    host_kv = engine.session_cache.pool.views[saved.slot][0]
                    for index, prefix in enumerate(old['prefix']):
                        kind, layer = (0, index) if index < len(engine.model.model.layers) else (1, index - len(engine.model.model.layers))
                        torch.testing.assert_close(host_kv[layer, kind, :, :saved.length], prefix, rtol=0, atol=0)
                    _, host_context, host_logits = engine.session_cache.pool.views[saved.slot]
                    torch.testing.assert_close(host_context[:, :saved.length], old['context'], rtol=0, atol=0)
                    torch.testing.assert_close(host_logits, old['logits'], rtol=0, atol=0)
                    if saved.intent_ring != old['intent_ring']:
                        raise AssertionError('Inactive session lost its selected adapter ring')

                actual = current["logits"]
                repeated = server.inference_worker.submit(probe, engine, session, ring).result(timeout=30)
                torch.testing.assert_close(actual, repeated, rtol=0, atol=0)
                publish(server, encoded[ring][1 - variant], version + 1)
                opposite = server.inference_worker.submit(probe, engine, session, ring).result(timeout=30)
                separation = (actual.float() - opposite.float()).norm().item()
                if not torch.isfinite(opposite).all() or separation <= 0:
                    raise AssertionError("The selected adapter must change fixed-input graph logits")
                publish(server, encoded[ring][variant], version + 2)
                restored = server.inference_worker.submit(probe, engine, session, ring).result(timeout=30)
                torch.testing.assert_close(actual, restored, rtol=0, atol=0)
                states[ring] = variant, version + 2
                token_intervals = [(b[0] - a[0]) * 1000 for a, b in zip(trace, trace[1:])]
                peak = max(peak, memory()["device_used"], row["publication"]["vram_bytes"]["device_used"])
                rows.append(dict(session=session, turn=turn + 1, ring_id=ring,
                                 returned_tokens=len(trace), ttft_ms=row["ttft_ms"], tokens_per_second=row["tokens_per_second"],
                                 server_token_latency_ms=latency(token_intervals), server_token_intervals_ms=token_intervals,
                                 client_chunk_latency_ms=row["client_chunk_latency_ms"],
                                 client_chunk_intervals_ms=row["client_chunk_intervals_ms"],
                                 cached_tokens=row["usage"]["prompt_tokens_details"]["cached_tokens"],
                                 kv_length=current["length"], published_version=version, consumed_markers=current["markers"],
                                 same_kernel_graph_and_storage=True, prefix_preserved=True,
                                 independent_host_state=True,
                                 final_logits_repeat_exact=True, alternative_logits_delta_l2=separation))
                previous[session] = current
                histories[session].extend([dict(role="assistant", content=row["content"]),
                                          dict(role="user", content="Continue the sequence for another one hundred integers, one per line. Do not summarize.")])
    finally:
        for session in histories:
            server.inference_worker.submit(server.close_session, session).result(timeout=30)
    after = memory()
    raw = drift(before, after)
    total = torch.cuda.get_device_properties(engine.device).total_memory
    peak_reserved = torch.cuda.max_memory_reserved(engine.device)
    owned_peak = peak_reserved + engine.allocator.pool_bytes
    return dict(turns=rows, memory_before=before, memory_after_close=after, drift_after_close=raw,
                strict_zero_drift=all(value == 0 for value in raw.values()), gpu_slots=len(engine.session_cache.slots), sampled_peak_device_used_bytes=peak,
                peak_torch_reserved_bytes=peak_reserved, tracked_owned_peak_bytes=owned_peak,
                device_used_saturated=peak == total,
                device_capacity_bytes=total, under_device_ceiling=peak <= total and owned_peak <= total)


def summarize(trials):
    rows = [row for trial in trials for row in trial["turns"]]
    passed = bool(trials) and all(
        case["strict_zero_drift"] and set(case["drift_after_close"]) == {"allocated", "reserved", "device_used"}
        and all(value == 0 for value in case["drift_after_close"].values())
        and case["under_device_ceiling"] and case["tracked_owned_peak_bytes"] <= case["device_capacity_bytes"]
        and len(case["turns"]) == 6 and case['gpu_slots'] == 1
        and all(row["same_kernel_graph_and_storage"] and row["prefix_preserved"] and row["final_logits_repeat_exact"]
                and row["alternative_logits_delta_l2"] > 0 and row['independent_host_state']
                and row["consumed_markers"] == [row["published_version"]] * 2
                and (row["turn"] == 1 or row["cached_tokens"] > 0) for row in case["turns"])
        for case in trials)
    return dict(passed=passed, median_client_ttft_ms=median(row["ttft_ms"] for row in rows),
                fresh_session_ttft_ms=median(row["ttft_ms"] for row in rows if row["turn"] == 1),
                reused_session_ttft_ms=median(row["ttft_ms"] for row in rows if row["turn"] > 1),
                median_turn_tokens_per_second=median(row["tokens_per_second"] for row in rows),
                server_token_latency_ms=latency([value for row in rows for value in row["server_token_intervals_ms"]]),
                client_chunk_latency_ms=latency([value for row in rows for value in row["client_chunk_intervals_ms"]]))


def markdown(report):
    lines = ["# Full-model HTTP multi-session qualification", "", f"Status: **{report['status']}**; model: `{report['model']}`.",
             "Two retained sessions alternate three turns each; GPU generation is serialized. Each turn publishes a live two-layer bundle.", "",
             "| Rank | Fresh/reused client TTFT ms | Server token p50/p99 ms | Client chunk p99 ms | Median turn tok/s |",
             "| --- | ---: | ---: | ---: | ---: |"]
    details = []
    for rank, data in report["ranks"].items():
        row = data["summary"]
        timing = row["server_token_latency_ms"]
        lines.append(f"| {rank} | {row['fresh_session_ttft_ms']:.2f} / {row['reused_session_ttft_ms']:.2f} | "
                     f"{timing['p50']:.3f} / {timing['p99']:.3f} | {row['client_chunk_latency_ms']['p99']:.3f} | {row['median_turn_tokens_per_second']:.2f} |")
        for number, trial in enumerate(data["trials"], 1):
            details.append(f"Rank {rank}, trial {number}: post-close drift {trial['drift_after_close']}; "
                           f"tracked owned peak {trial['tracked_owned_peak_bytes']} / {trial['device_capacity_bytes']} bytes; "
                           f"device-used saturated: {trial['device_used_saturated']}.")
    lines.extend(("", *details))
    lines.extend(("", "Client TTFT includes HTTP, prefix preparation and FP16 host swaps through one warmed GPU KV slot. Token ITL is measured at server generation yields; SSE chunks can contain multiple tokens.",
                  "Fixed-input logit probes and prefix comparisons run after timing; the original factors and current KV slot are restored before the next turn.",
                  "Memory baseline retains the loaded model, allocator and warmed server worker; no empty_cache or post-measurement GC substitution.", ""))
    lines.append("The owned budget is peak Torch reserved bytes plus the native pool. A saturated WDDM device-used counter cannot establish spare residency headroom or exclude driver paging.\n")
    return "\n".join(lines)


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--ranks", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.tokens < 16 or args.trials < 1 or any(rank not in (4, 8) for rank in args.ranks):
        parser.error("Use >=16 tokens, >=1 trial, and ranks 4/8")
    if not torch.cuda.is_available() or "RTX 2060" not in torch.cuda.get_device_name():
        raise RuntimeError("This qualification requires the local RTX 2060")
    torch.set_num_threads(1)
    model, tokenizer, _ = load_model_and_tokenizer(argparse.Namespace(mock=args.tiny, model=args.model, device="cuda"))
    allocator = load_native().StaticSlabAllocator(page_bytes=64 * 1024 * 1024)
    output = args.output_dir or Path(tempfile.mkdtemp(prefix="full_model_sessions_", dir=ROOT / "benchmarks"))
    output.mkdir(parents=True, exist_ok=True)
    eos = getattr(model.generation_config, "eos_token_id", None)
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), model="random tiny Qwen" if args.tiny else args.model,
                  gpu=torch.cuda.get_device_name(), ranks={}, scope="Two interleaved HTTP/SSE sessions, three turns, two final MLP layers; one warmed GPU KV slot with independent FP16 host states; timing includes swaps and concurrent JSON hot-patch handling.")
    for rank in args.ranks:
        engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(
            capacity=max(384, 3 * args.tokens + 192), regions=1, device="cuda", backend="native",
            max_active_sessions=1,
            target_layers=(-2, -1), rank=rank, trigger_mode="always",
            eos_token_ids=() if eos is None else tuple(eos) if isinstance(eos, list) else (eos,)), allocator=allocator)
        if engine.backend != "native":
            raise AssertionError("Native backend unexpectedly fell back")
        traces = {}
        original = engine.generate_stream

        def traced(request):
            traces[request.session_id] = []
            iterator = original(request)
            try:
                for token in iterator:
                    traces[request.session_id].append((perf_counter(), token))
                    yield token
            finally:
                iterator.close()

        engine.generate_stream = traced
        server = CouncilHTTPServer(("127.0.0.1", 0), engine, model_id=report["model"])
        thread = Thread(target=server.serve_forever, kwargs=dict(poll_interval=.01), daemon=True)
        thread.start()
        variants = [factors(model, rank, variant) for variant in (False, True)]
        encoded = {ring: [json.dumps(dict(ring_id=ring, adapters=[dict(patch, a=patch["a"].tolist(), b=patch["b"].tolist())
                                                               for patch in variant]), allow_nan=False).encode() for variant in variants]
                   for ring in (0, 1)}
        try:
            trial(server, traces, encoded, variants, args.tokens)
            cases = []
            for number in range(args.trials):
                case = trial(server, traces, encoded, variants, args.tokens)
                cases.append(case)
                print(f"rank={rank} trial={number + 1}: drift={case['drift_after_close']}; "
                      f"peak={case['sampled_peak_device_used_bytes']} bytes", flush=True)
            report["ranks"][str(rank)] = dict(trials=cases, summary=summarize(cases))
        finally:
            server.shutdown()
            thread.join(30)
            server.server_close()
            del engine.generate_stream
            for ring in tuple(engine._ring_pages):
                engine.evict_ring(ring)
    report["status"] = "PASS" if all(data["summary"]["passed"] for data in report["ranks"].values()) else "FAIL"
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (output / "summary.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report), flush=True)
    print(f"Evidence: {output}", flush=True)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
