"""Measure v4 host codecs, JSON masking, lookup verification and feedback rollback."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import tempfile
from time import perf_counter, sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks.benchmark_full_model_sessions import probe
from benchmarks.benchmark_streaming_sessions import memory, drift
from benchmarks.benchmark_v3_runtime import ordered, close_sessions
from examples.serve_council import MockByteTokenizer
from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest
from moe2council.session_cache import HostStatePool


FORMAT = dict(type='json_schema', json_schema=dict(name='result', strict=True, schema=dict(type='object',
    properties=dict(status=dict(type='string', enum=['ok']), count=dict(type='integer', enum=[3])),
    required=['status', 'count'], additionalProperties=False)))


def zero(values):
    return set(values) == {'allocated', 'reserved', 'device_used'} and all(v == 0 for v in values.values())


def measure(engine, ids, count, **options):
    request = GenerationRequest(input_ids=ids, max_new_tokens=count, session_id='measurement', **options)
    arrivals, tokens = [], []
    started = perf_counter()
    try:
        with closing(engine.generate_stream(request)) as stream:
            for token in stream:
                tokens.append(token)
                arrivals.append(perf_counter() - started)
        elapsed = perf_counter() - started
        kernel = engine._sessions['measurement']['kernel']
        logits = ordered(engine, lambda: kernel.last_decode_logits.cpu().clone())
        identity = ordered(engine, lambda: (kernel.pointers(), id(kernel._intent_decode_graph[0])))
        return dict(tokens=tokens, text=engine.tokenizer.decode(tokens, skip_special_tokens=True,
            clean_up_tokenization_spaces=False), seconds=elapsed, tokens_per_second=len(tokens) / elapsed,
            decode_tokens_per_second=(len(tokens) - 1) / (arrivals[-1] - arrivals[0]) if len(tokens) > 1 else 0,
            ttft_ms=arrivals[0] * 1000, arrivals_seconds=arrivals), logits, identity
    finally:
        engine.close_session('measurement')


def offload(engine, ids):
    engine.generate(GenerationRequest(input_ids=ids, max_new_tokens=4, session_id='codec'))
    kernel = engine._sessions['codec']['kernel']
    int8 = engine.session_cache.pool
    fp16 = ordered(engine, lambda: HostStatePool(kernel, engine.config.max_host_bytes, 2))
    original = ordered(engine, lambda: fp16.snapshot(kernel))
    expected = probe(engine, 'codec', 0)
    compressed = None
    try:
        ordered(engine, lambda: fp16.restore(kernel, original))
        exact = torch.equal(expected, probe(engine, 'codec', 0))
        compressed = ordered(engine, lambda: int8.snapshot(kernel))
        ordered(engine, lambda: int8.restore(kernel, compressed))
        length = kernel.cache.get_seq_length()
        actual_kv = ordered(engine, lambda: kernel.cache._native.kv_storage().cpu())[:, :, :, :length].float().flatten(2)
        expected_kv = fp16.views[original.slot][0][:, :, :, :length].float().flatten(2)
        kv_cosine = float(torch.nn.functional.cosine_similarity(actual_kv, expected_kv, dim=2).min())
        kv_error = float((actual_kv - expected_kv).abs().max())
        actual = probe(engine, 'codec', 0)
        cosine = float(torch.nn.functional.cosine_similarity(expected.float(), actual.float()))
        error = float((expected.float() - actual.float()).abs().max())
        rows = []
        for _ in range(2):
            for name, pool in (('fp16', fp16), ('int8', int8)):
                def swap():
                    fp16.restore(kernel, original)
                    start = perf_counter()
                    state = pool.snapshot(kernel)
                    pool.restore(kernel, state)
                    elapsed = (perf_counter() - start) * 1000
                    pool.release(state.slot)
                    return elapsed
                rows.append(dict(dtype=name, swap_ms=ordered(engine, swap)))
        return dict(rows=rows, frame_bytes=dict(fp16=fp16.frame_bytes, int8=int8.frame_bytes),
            arena_bytes=dict(fp16=fp16.reserved_bytes, int8=int8.reserved_bytes),
            frame_ratio=fp16.frame_bytes / int8.frame_bytes, arena_ratio=fp16.reserved_bytes / int8.reserved_bytes,
            logit_cosine=cosine, max_logit_error=error, kv_cosine=kv_cosine, max_kv_error=kv_error, fp16_exact=exact)
    finally:
        ordered(engine, lambda: fp16.release(original.slot))
        if compressed is not None:
            ordered(engine, lambda: int8.release(compressed.slot))
        ordered(engine, int8.clear_scratch)
        engine.close_session('codec')


def structured(engine, ids, count, reverse):
    rows = []
    for mode in (('schema', 'raw') if reverse else ('raw', 'schema')):
        row, _, _ = measure(engine, ids, count, **(dict(response_format=FORMAT) if mode == 'schema' else {}))
        row['mode'] = mode
        if mode == 'schema':
            row['valid'] = json.loads(row['text']) == dict(status='ok', count=3)
        rows.append(row)
    return dict(rows=rows)


def lookup(engine, inputs, count, reverse, tiny):
    rows = []
    for index, ids in enumerate(inputs):
        pair = []
        for enabled in ((True, False) if reverse else (False, True)):
            before = dict(engine.speculative_stats)
            row, _, identity = measure(engine, ids, count, speculative_lookup=enabled,
                **(dict(logit_bias={65: 100}) if tiny else {}))
            row.update(prompt=index, speculative=enabled,
                counters={key: engine.speculative_stats[key] - before[key] for key in before})
            pair.append((row, identity))
        parity = pair[0][0]['tokens'] == pair[1][0]['tokens']
        same_graph = pair[0][1] == pair[1][1]
        rows.extend(dict(row, exact_tokens=parity, same_graph_and_storage=same_graph) for row, _ in pair)
    return dict(rows=rows)


def wait_job(engine, receipt):
    start = perf_counter()
    while perf_counter() - start < 30:
        job = next(row for row in engine.nrem_status()['jobs'] if row['id'] == receipt['id'])
        if job['status'] == 'failed':
            raise RuntimeError(job['error'])
        if job['status'] == 'published':
            return dict(job, observed_wall_ms=(perf_counter() - start) * 1000)
        sleep(.001)
    raise TimeoutError('Feedback publication did not complete')


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def feedback(engine, ids):
    baseline = engine.adapter_history.get(0)['id']
    original, before, identity = measure(engine, ids, 4)
    update = wait_job(engine, engine.submit_feedback('The sky is blue', 'A bright blue sky', 0))
    changed, after, next_identity = measure(engine, ids, 4)
    rollback = wait_job(engine, engine.submit_rollback(0, baseline))
    restored, final, restored_identity = measure(engine, ids, 4)
    return dict(update=update, rollback=rollback, logits_delta_l2=float((after.float() - before.float()).norm()),
        restored_logits_exact=torch.equal(before, final), restored_tokens_exact=original['tokens'] == restored['tokens'],
        same_graph_and_storage=identity == next_identity == restored_identity,
        logits_sha256=dict(before=digest(before), changed=digest(after), restored=digest(final)),
        tokens=dict(before=original['tokens'], changed=changed['tokens'], restored=restored['tokens']))


def trial(engine, inputs, count, reverse, tiny):
    result = {}
    for name, operation in (
        ('offload', lambda: offload(engine, inputs['offload'])),
        ('structured', lambda: structured(engine, inputs['structured'], count, reverse)),
        ('lookup', lambda: lookup(engine, inputs['lookup'], count, reverse, tiny)),
        ('feedback', lambda: feedback(engine, inputs['feedback']))):
        before = memory()
        result[name] = operation()
        result[name]['drift_after_close'] = drift(before, memory())
    return result


def summarize(cases):
    codecs = [case['offload'] for case in cases]
    structured_rows = [row for case in cases for row in case['structured']['rows']]
    lookup_rows = [row for case in cases for row in case['lookup']['rows']]
    rates = {mode: median(row['tokens_per_second'] for row in structured_rows if row['mode'] == mode) for mode in ('raw', 'schema')}
    lookup_rates = {mode: median(row['tokens_per_second'] for row in lookup_rows if row['speculative'] == enabled)
                    for mode, enabled in (('standard', False), ('lookup', True))}
    counters = {name: sum(row['counters'][name] for row in lookup_rows) for name in ('drafted', 'accepted', 'target_steps', 'generated')}
    return dict(swap_ms={name: median(row['swap_ms'] for case in codecs for row in case['rows'] if row['dtype'] == name)
                        for name in ('fp16', 'int8')}, frame_ratio=min(case['frame_ratio'] for case in codecs),
        arena_ratio=min(case['arena_ratio'] for case in codecs), structured_tok_s=rates,
        structured_overhead_pct=(1 - rates['schema'] / rates['raw']) * 100,
        schema_validity=sum(bool(row['valid']) for row in structured_rows if row['mode'] == 'schema') / len(cases),
        lookup_tok_s=lookup_rates, lookup_speedup=lookup_rates['lookup'] / lookup_rates['standard'],
        acceptance_rate=counters['accepted'] / max(1, counters['drafted']),
        tokens_per_step=counters['generated'] / max(1, counters['target_steps']),
        feedback_ms=median(case['feedback']['update']['elapsed_ms'] for case in cases),
        rollback_ms=median(case['feedback']['rollback']['elapsed_ms'] for case in cases))


def passes(report):
    cases, summary = report['trials'], report['summary']
    return (summary == summarize(cases) and len(cases) >= 2 and report['gpu_slots'] == 1
        and report['tracked_owned_peak_bytes'] <= report['device_capacity_bytes']
        and zero(report['drift_after_teardown']) and summary['schema_validity'] == 1
        and summary['acceptance_rate'] > 0 and summary['tokens_per_step'] > 1
        and (report['profile'] == 'tiny_smoke' or summary['lookup_speedup'] > 1.05)
        and summary['swap_ms']['int8'] <= summary['swap_ms']['fp16'] * 1.3
        and all(all(zero(section['drift_after_close']) for section in case.values())
            and case['offload']['frame_ratio'] >= 1.7 and case['offload']['arena_ratio'] >= 1.7
            and case['offload']['fp16_exact'] and case['offload']['logit_cosine'] >= .999
            and case['offload']['kv_cosine'] >= .999
            and case['offload']['max_logit_error'] <= .25
            and len(case['structured']['rows']) == 2 and {r['mode'] for r in case['structured']['rows']} == {'raw', 'schema'}
            and all(row['valid'] and json.loads(row['text']) == dict(status='ok', count=3)
                    for row in case['structured']['rows'] if row['mode'] == 'schema')
            and len(case['lookup']['rows']) == 4
            and all(len([r for r in case['lookup']['rows'] if r['prompt'] == index]) == 2
                and {r['speculative'] for r in case['lookup']['rows'] if r['prompt'] == index} == {True, False}
                and len({tuple(r['tokens']) for r in case['lookup']['rows'] if r['prompt'] == index}) == 1 for index in (0, 1))
            and all(row['exact_tokens'] and row['same_graph_and_storage'] for row in case['lookup']['rows'])
            and case['feedback']['restored_logits_exact'] and case['feedback']['restored_tokens_exact']
            and case['feedback']['same_graph_and_storage'] and case['feedback']['logits_delta_l2'] > 0
            and 0 < case['feedback']['update']['effective_delta_norm'] <= .05 for case in cases))


def markdown(report):
    return '\n'.join(('# v4 engine qualification', '', f"Status: **{report['status']}**; profile: **{report['profile']}**.", '',
        '```json', json.dumps(report['summary'], indent=2), '```', '',
        f"Owned peak: {report['tracked_owned_peak_bytes']} / {report['device_capacity_bytes']} bytes; GPU KV slots: {report['gpu_slots']}.",
        f"Raw teardown drift: {report['drift_after_teardown']}.", '',
        'Timings include public-generator CPU work and token delivery, excluding warmed graph setup/model loading. '
        'Structured lengths may differ; rates and steady decode rates are retained per trial. '
        'Lookup prompts deliberately contain repeated text/source; these rates are not a general-generation speedup. '
        'Feedback uses bounded CPU embedding regression, not language-model backpropagation or a quality guarantee. '
        'The model, allocator, graph, one KV slot and bounded host arena remain the common resident workspace. '
        'No empty_cache or post-GC correction is used. Full logits are checked in memory; compact SHA-256 proofs avoid embedding megabytes of vectors.', ''))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tiny', action='store_true')
    parser.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct')
    parser.add_argument('--tokens', type=int, default=96)
    parser.add_argument('--trials', type=int, default=4)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    if not 32 <= args.tokens <= 128 or args.trials < 2 or args.trials % 2:
        parser.error('Use 32..128 tokens and an even trial count >=2')
    if not torch.cuda.is_available():
        raise RuntimeError('Native CUDA is required')
    torch.set_num_threads(1)
    if args.tiny:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(42)
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=256, hidden_size=256, intermediate_size=512,
            num_hidden_layers=4, num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=512,
            eos_token_id=None, pad_token_id=0, attention_dropout=0., use_sliding_window=False,
            attn_implementation='sdpa')).to(device='cuda', dtype=torch.float16).eval()
        tokenizer = MockByteTokenizer()
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model, cache_dir=ROOT / '.model-cache/hub', local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(args.model, cache_dir=ROOT / '.model-cache/hub', local_files_only=True,
            torch_dtype=torch.float16, device_map='cuda', attn_implementation='sdpa').eval()
    engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(device='cuda', backend='native', capacity=512,
        regions=1, rank=4, target_layers=(-2, -1), trigger_mode='always', kv_offload_dtype='int8', max_offloaded_sessions=2))
    output = args.output_dir or Path(tempfile.mkdtemp(prefix='hardware_signoff_v4_', dir=ROOT / 'benchmarks'))
    output.mkdir(parents=True, exist_ok=True)
    def chat(text):
        return tokenizer.apply_chat_template([dict(role='user', content=text)], add_generation_prompt=True, return_tensors='pt')
    inputs = dict(offload=(torch.tensor([[1, 4] * 96]) if args.tiny else tokenizer.apply_chat_template([
        dict(role='system', content='You are a precise assistant.'), dict(role='user', content='Read this passage and summarize it: ' +
        'The council stores session state in bounded memory and restores context before decoding. ' * 12)],
        add_generation_prompt=True, return_tensors='pt')),
        structured=chat('Return JSON with status ok and count 3.'), feedback=tokenizer.encode('The sky is', return_tensors='pt'),
        lookup=([torch.tensor([[65] * 16])] * 2 if args.tiny else [chat('Copy the following text exactly, without adding anything:\n' +
            'alpha beta gamma delta epsilon zeta eta theta\n' * 20),
            chat('Copy this Python source verbatim. Preserve every repeated line. Do not shorten, explain, or add markdown:\n' +
                 "print('hello world')\n" * 40)]))
    try:
        for _ in range(2):
            trial(engine, inputs, args.tokens, False, args.tiny)
        before = memory()
        torch.cuda.reset_peak_memory_stats()
        cases = []
        for index in range(args.trials):
            cases.append(trial(engine, inputs, args.tokens, bool(index % 2), args.tiny))
            print('v4 trial', index + 1, json.dumps(summarize([cases[-1]])), flush=True)
        close_sessions(engine)
        engine.close_nrem_updates()
        engine.evict_ring(0)
        profile = 'tiny_smoke' if args.tiny else 'sustained' if args.tokens >= 96 and args.trials >= 4 else 'short_real_smoke'
        report = dict(created_utc=datetime.now(timezone.utc).isoformat(), profile=profile,
            model='random tiny Qwen' if args.tiny else args.model, gpu=torch.cuda.get_device_name(),
            trials=cases, summary=summarize(cases), gpu_slots=len(engine.session_cache.slots),
            settings=dict(tokens=args.tokens, trials=args.trials, speculative_k=4, offload_dtype='int8', rank=4, target_layers=[-2, -1]),
            tracked_owned_peak_bytes=torch.cuda.max_memory_reserved() + engine.allocator.pool_bytes,
            device_capacity_bytes=torch.cuda.get_device_properties('cuda').total_memory,
            memory_before=before, memory_after_teardown=memory(), drift_after_teardown=drift(before, memory()))
        report['status'] = 'PASS' if passes(report) else 'FAIL'
        (output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        (output / 'summary.md').write_text(markdown(report), encoding='utf-8')
        print(markdown(report), flush=True)
        return 0 if report['status'] == 'PASS' else 1
    finally:
        close_sessions(engine)
        engine.close_nrem_updates()
        for ring in tuple(engine._ring_pages):
            engine.evict_ring(ring)


if __name__ == '__main__':
    sys.exit(main())
