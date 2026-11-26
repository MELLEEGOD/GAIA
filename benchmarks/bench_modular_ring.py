"""Offline RTX 2060 modular-ring qualification; activate .buildtools first.

Reports end-to-end publication time including descriptor checks, steady streamed
decode, warmed session close, and post-GC allocator teardown separately. Public
test splits are never opened. Dev data must be a held-out slice of train.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks.benchmark_streaming_sessions import memory, drift
from benchmarks.run_local_rtx2060 import latency
from moe2council.expert_sheet import ExpertSheet, SheetSpec, SheetSlicePlan
from moe2council.modular_ring import ActiveRing
from moe2council.generation_kernel import LiveAdaptedQwenKernel, greedy_generate_stream


def collect(*, release_workspaces=False):
    torch.cuda.synchronize()
    gc.collect()
    if release_workspaces:
        # Only at full teardown: captured graphs must no longer use these pointers.
        torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()


def dma_benchmark(sheet):
    rows = []
    for layout in ('expert_major', 'layer_major'):
        other = ExpertSheet(SheetSpec(**(vars(sheet.spec) | dict(layout=layout))))
        for expert in range(sheet.spec.experts):
            for layer in range(sheet.spec.layers):
                for name, value in other.cell(expert, layer).items():
                    value.copy_(sheet.cell(expert, layer)[name])
        ring = ActiveRing(other, device='cuda')
        for mode in ('column', 'stitched'):
            samples, hits, bytes_sent, copies = [], [], [], []
            for i in range(20):
                plan = (SheetSlicePlan.column(other.spec, i % other.spec.experts) if mode == 'column' else
                        SheetSlicePlan.stitched(other.spec, [(i + l) % other.spec.experts for l in range(other.spec.layers)]))
                start = perf_counter()
                result = ring.materialize_ring(plan)
                torch.cuda.synchronize()
                samples.append((perf_counter() - start) * 1000)
                bytes_sent.append(result['dma_bytes'])
                copies.append(result['dma_copies'])
                start = perf_counter()
                hit = ring.materialize_ring(plan)
                torch.cuda.synchronize()
                hits.append((perf_counter() - start) * 1000)
                assert hit['cache_hit'] and hit['dma_bytes'] == 0
            rows.append(dict(layout=layout, mode=mode, swaps=20, latency_ms=latency(samples),
                             cache_hit_ms=latency(hits), dma_bytes=bytes_sent, dma_copies=copies,
                             effective_gbps=sum(bytes_sent) / (sum(samples) / 1000) / 1e9))
        ring.close()
        del ring, other
        collect()
    return rows


def turn(model, kernel, ids, count, *, swap=None, eos=()):
    times, tokens = [], []
    start = perf_counter()
    for index, token in enumerate(greedy_generate_stream(model, ids, kernel, max_new_tokens=count, eos_token_ids=eos)):
        times.append(perf_counter() - start)
        tokens.append(token)
        if swap is not None and index == count // 2:
            swap()
    return dict(tokens=tokens, ttft_ms=times[0] * 1000,
                tok_s=(len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0,
                itl_ms=[(b - a) * 1000 for a, b in zip(times, times[1:])])


def decode_pass(args, sheet, *, warm=False):
    model = AutoModelForCausalLM.from_pretrained(args.base_model, local_files_only=True,
        torch_dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    prompt = tokenizer.apply_chat_template([dict(role='user', content='Count from one to ten.')],
        tokenize=True, add_generation_prompt=True, return_tensors='pt').cuda()
    rows, parity_tokens, parity_logits = [], None, None
    for mode, selection in (('gaia_base', None), ('column_k1', [1]), ('column_k2', [1, 2]),
                            ('stitched_k1', [1]), ('stitched_k2', [1, 2])):
        ring = ActiveRing(sheet, device='cuda') if selection is not None else None
        kernel = LiveAdaptedQwenKernel(model, capacity=512, regions=1, backend='native')
        kernel.allow_reentry = True
        if ring is not None:
            kernel.attach_modular_ring(ring)
            plans = [(SheetSlicePlan.stitched(sheet.spec, [(e + l) % 5 + 1 for l in range(sheet.spec.layers)])
                      if mode.startswith('stitched') else SheetSlicePlan.column(sheet.spec, e)) for e in selection]
            ring.materialize_ring(plans)
        with kernel:
            kernel.prepare_decode_graphs()
            # Warm the exact shapes and reset before recording raw session drift.
            turn(model, kernel, prompt, args.tokens)
            kernel.reset_session_state()
            before = memory()
            torch.cuda.reset_peak_memory_stats()
            measured = []
            for _ in range(1 if warm else args.trials):
                result = turn(model, kernel, prompt, args.tokens)
                if parity_tokens is None:
                    parity_tokens = result['tokens']
                assert result['tokens'] == parity_tokens, 'Zero-init output lost exact token parity'
                actual_logits = kernel.last_decode_logits.cpu()
                if parity_logits is None:
                    parity_logits = actual_logits
                assert torch.equal(actual_logits, parity_logits), 'Zero-init output lost exact logit parity'
                measured.append(result)
                kernel.reset_session_state()
            after = memory()
            row = dict(mode=mode, tok_s=median(r['tok_s'] for r in measured),
                       ttft_ms=median(r['ttft_ms'] for r in measured),
                       itl_ms=latency([x for r in measured for x in r['itl_ms']]),
                       owned_peak_bytes=torch.cuda.max_memory_reserved(),
                       observed_device_used_bytes=after['device_used'],
                       close_drift=drift(before, after), exact_token_parity=True, exact_logit_parity=True)
            if ring is not None:
                # Profile device-only graph replay: token delivery readbacks belong
                # to the public streaming API, outside this pass-through proof.
                from torch.profiler import profile, ProfilerActivity
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
                    current = prompt[:, -1:]
                    for _ in range(4):
                        current = kernel.replay_decode(current).view(1, 1)
                    torch.cuda.synchronize()
                trace = ROOT / 'local_outputs' / f'{mode}_trace.json'
                profiler.export_chrome_trace(str(trace))
                events = json.loads(trace.read_text(encoding='utf-8'))['traceEvents']
                row['profiled_cuda_kernels'] = sum(e.get('cat') == 'kernel' for e in events)
                assert row['profiled_cuda_kernels'] > 0, 'CUDA profiler did not observe replay kernels'
                transfers = [e.get('name') for e in events if 'memcpy' in e.get('cat', '').lower()
                             and any(x in e.get('name', '').lower() for x in ('htod', 'dtoh', 'host'))]
                row['device_only_decode_pcie_transfers'] = transfers
                assert not transfers, transfers
                kernel.reset_session_state()
            rows.append(row)
        if ring is not None:
            ring.close()
        del kernel, ring
        collect()
        print(f"{mode}: {row['tok_s']:.2f} tok/s; close {row['close_drift']}", flush=True)
    sanity = None if warm else dev_sanity(args, model, tokenizer, sheet)
    del model, tokenizer, prompt
    collect()
    return rows, sanity


def dev_sanity(args, model, tokenizer, sheet):
    path = args.dev_data.resolve()
    if 'dev' not in path.parts or re.search(r'(^|[_.-])(test|eval)([_.-]|$)', path.name):
        raise ValueError('Use the explicit held-out dev directory, never public test data')
    with path.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()][:args.dev_limit]
    with (ROOT / 'local_datasets/train/gsm8k.jsonl').open(encoding='utf-8') as stream:
        train_ids = {json.loads(line)['id'] for line in stream if line.strip()}
    assert rows and all(r['source']['split'] == 'train' and r['id'] not in train_ids for r in rows)
    outputs, fluency = {}, {}
    for name, expert in (('base', None), ('zero', 1), ('trained', 0)):
        ring = ActiveRing(sheet, device='cuda') if expert is not None else None
        kernel = LiveAdaptedQwenKernel(model, capacity=512, regions=1, backend='native')
        if ring is not None:
            kernel.attach_modular_ring(ring)
            ring.materialize_ring(SheetSlicePlan.column(sheet.spec, expert))
        records = []
        with kernel:
            kernel.prepare_decode_graphs()
            for row in rows:
                ids = tokenizer.apply_chat_template([dict(role='user', content=row['prompt'])],
                    tokenize=True, add_generation_prompt=True, return_tensors='pt').cuda()
                result = turn(model, kernel, ids, args.dev_tokens, eos=(tokenizer.eos_token_id,))
                text = tokenizer.decode(result['tokens'], skip_special_tokens=True)
                expected = re.search(r'####\s*([-\d.,]+)', row['answer'])
                actual = re.search(r'####\s*([-\d.,]+)', text)
                records.append(dict(id=row['id'], tokens=result['tokens'], text=text,
                    correct=bool(expected and actual and expected[1].replace(',', '') == actual[1].replace(',', '')),
                    final_marker=actual is not None, nonempty=bool(text.strip())))
                kernel.reset_session_state()
            fluency[name] = []
            for prompt in ('Reply with a brief greeting.', 'Explain in one sentence why people drink water.'):
                ids = tokenizer.apply_chat_template([dict(role='user', content=prompt)], tokenize=True,
                    add_generation_prompt=True, return_tensors='pt').cuda()
                result = turn(model, kernel, ids, 64, eos=(tokenizer.eos_token_id,))
                fluency[name].append(dict(prompt=prompt, text=tokenizer.decode(result['tokens'], skip_special_tokens=True)))
                kernel.reset_session_state()
            if name == 'trained':
                ids = torch.tensor([[1, 2]], device='cuda')
                turn(model, kernel, ids, 16)
                kernel.reset_session_state()
                before = memory()
                address = ring.storage.data_ptr()
                turn(model, kernel, ids, 16, swap=lambda: ring.materialize_ring(
                    SheetSlicePlan.stitched(sheet.spec, [l % 6 for l in range(sheet.spec.layers)])))
                kernel.reset_session_state()
                swap_drift = drift(before, memory())
                assert address == ring.storage.data_ptr()
        outputs[name] = records
        if ring is not None:
            ring.close()
        del kernel, ring, ids
        collect()
    assert [r['tokens'] for r in outputs['base']] == [r['tokens'] for r in outputs['zero']]
    return dict(examples=len(rows), public_test_accessed=False, disjoint_from_train=True,
                fluency_probes=fluency,
                zero_init_exact_dev_parity=True, mid_session_swap_drift=swap_drift,
                results={name: dict(correct=sum(r['correct'] for r in values),
                    final_marker=sum(r['final_marker'] for r in values), nonempty=sum(r['nonempty'] for r in values),
                    outputs=values) for name, values in outputs.items()})


def engine_probe(args, sheet):
    """Qualify the public engine too, including its retained 2 GB LoRA pool."""
    from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest
    model = AutoModelForCausalLM.from_pretrained(args.base_model, local_files_only=True,
        torch_dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
    engine = CouncilEngine(model, config=CouncilEngineConfig(device='cuda', backend='native',
        regions=1, capacity=512, max_active_sessions=1, max_offloaded_sessions=0))
    if engine.backend != 'native':
        raise AssertionError('Combined engine unexpectedly fell back from native')
    ring = engine.enable_modular_ring(sheet, slots=2)
    engine.materialize_ring([SheetSlicePlan.column(sheet.spec, e) for e in (1, 2)])
    ids = torch.tensor([[1, 2, 3]], device='cuda')

    def generate():
        result = engine.generate(GenerationRequest(input_ids=ids, max_new_tokens=8, session_id='probe'))
        engine.close_session('probe')
        assert len(result.tokens) == 8
        return result.tokens

    generate()
    before = memory()
    torch.cuda.reset_peak_memory_stats()
    first = generate()
    engine.materialize_ring([SheetSlicePlan.stitched(sheet.spec, [(l + e) % 5 + 1 for l in range(28)]) for e in (1, 2)])
    second = generate()
    after = memory()
    owned_peak = torch.cuda.max_memory_reserved() + engine.allocator.pool_bytes
    result = dict(native_legacy_pool_bytes=engine.allocator.pool_bytes, owned_peak_bytes=owned_peak,
                  observed_device_used_bytes=after['device_used'], close_and_swap_drift=drift(before, after),
                  zero_init_column_stitched_parity=first == second, active_slots=2,
                  gpu_kv_slots=len(engine.session_cache.slots))
    assert owned_peak <= 5_650_000_000, result
    assert first == second and all(v == 0 for v in result['close_and_swap_drift'].values()), result
    with engine.compute_stream_context():
        ring.close()
    for expert in tuple(engine._ring_pages):
        engine.evict_ring(expert)
    del engine, ring, model, ids
    collect()
    return result


def markdown(report):
    lines = ['# GAIA modular ring RTX 2060 report', '', f"Status: {report['status']}", '',
             '| Layout | Ring | Publish ms (p50) | Copies | Effective GB/s | Cache hit ms |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for row in report['dma']:
        lines.append(f"| {row['layout']} | {row['mode']} | {row['latency_ms']['p50']:.3f} | {row['dma_copies'][0]} | {row['effective_gbps']:.3f} | {row['cache_hit_ms']['p50']:.3f} |")
    lines += ['', '| Decode | tok/s | TTFT ms | p99 ITL ms | Owned peak bytes | Close drift |',
              '| --- | ---: | ---: | ---: | ---: | --- |']
    for row in report['decode']:
        lines.append(f"| {row['mode']} | {row['tok_s']:.2f} | {row['ttft_ms']:.2f} | {row['itl_ms']['p99']:.2f} | {row['owned_peak_bytes']} | {list(row['close_drift'].values())} |")
    lines += ['', f"Full teardown drift: {report['teardown_drift']}",
              f"Combined CouncilEngine (legacy pool included): {report['engine']}",
              f"Dev: {json.dumps({k: {f: v[f] for f in ('correct', 'final_marker', 'nonempty')} for k, v in report['dev']['results'].items()})}", '',
              'Publication timings include descriptor validation and synchronization; file SHA-256 validation happens once on load. Effective GB/s is end-to-end, not isolated PCIe bandwidth.',
              'Decode-table owned peaks use PyTorch reserved bytes with the native KV kernel directly. The separate combined-engine probe adds the 2 GB native legacy pool to its owned peak.',
              'WDDM device_used includes other processes. Only owned peaks establish the 5.65 GB process bound.',
              'Device-only replay profiles exclude host token delivery. The streaming API performs a D2H scalar readback per returned token.',
              'Teardown baseline follows an identical full-model warm-up. Full teardown collects closed graphs, clears the per-stream cuBLAS workspace cache, then releases allocator caches; session-close checks do none of these.', '']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-model', type=Path, required=True)
    parser.add_argument('--sheet', type=Path, default=ROOT / 'local_checkpoints/gaia_v7_6expert.sheet')
    parser.add_argument('--dev-data', type=Path, default=ROOT / 'local_datasets/dev/gsm8k.jsonl')
    parser.add_argument('--dev-limit', type=int, default=4)
    parser.add_argument('--dev-tokens', type=int, default=128)
    parser.add_argument('--tokens', type=int, default=32)
    parser.add_argument('--trials', type=int, default=2)
    parser.add_argument('--training-report', type=Path, default=ROOT / 'local_outputs/modular_train.json')
    args = parser.parse_args(argv)
    if args.tokens < 4 or args.trials < 2 or args.dev_limit < 1:
        parser.error('Use >=4 tokens, >=2 trials and >=1 dev example')
    if not torch.cuda.is_available() or 'RTX 2060' not in torch.cuda.get_device_name():
        parser.error('Requires the RTX 2060')
    torch.set_num_threads(1)
    (ROOT / 'local_outputs').mkdir(exist_ok=True)
    sheet = ExpertSheet.load(args.sheet)
    assert sheet.spec.experts == 6 and sheet.spec.layers == 28
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), torch.inference_mode():
        # CUDA runtime, model kernels, graph pools and profiler all have cold costs.
        dma = dma_benchmark(sheet)
        decode_pass(args, sheet, warm=True)
        engine_probe(args, sheet)
        collect(release_workspaces=True)
        before = memory()
        torch.cuda.reset_peak_memory_stats()
        decode, dev = decode_pass(args, sheet)
        engine = engine_probe(args, sheet)
        # Release locals from the returned decode pass (including graph outputs).
        collect(release_workspaces=True)
        after = memory()
    report = dict(gpu=torch.cuda.get_device_name(), model=str(args.base_model),
                  sheet_sha256=hashlib.sha256(args.sheet.read_bytes()).hexdigest(),
                  settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  dma=dma, decode=decode, dev=dev, engine=engine, teardown_drift=drift(before, after))
    report['local_training'] = json.loads(args.training_report.read_text(encoding='utf-8'))
    report['teardown_cleanup'] = ['synchronize', 'collect_closed_graphs', 'clear_cublas_workspaces', 'empty_cache']
    report['status'] = ('PASS' if all(v == 0 for v in report['teardown_drift'].values())
        and all(all(v == 0 for v in r['close_drift'].values()) and r['owned_peak_bytes'] <= 5_650_000_000 for r in decode)
        and all(v == 0 for v in dev['mid_session_swap_drift'].values()) else 'FAIL')
    (ROOT / 'benchmarks/modular_ring_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    output = markdown(report)
    (ROOT / 'benchmarks/modular_ring_report.md').write_text(output, encoding='utf-8')
    print(output)
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
