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

from benchmarks.eval_formal_suite import evaluate_python, score_case
from benchmarks.formal_inference import release_cuda_caches
from benchmarks.benchmark_streaming_sessions import drift, memory
from core.atomic_io import atomic_write
from moe2council.council_router import PromptCouncilRouter
from moe2council.expert_sheet import ExpertSheet
from moe2council.generation_kernel import LiveAdaptedQwenKernel, greedy_generate_stream
from moe2council.ring_cache import DecayedRingCache
from scripts.evaluate_fresh_disjoint import canonical_completion


BUDGET = int(4.5 * 1024**3)


def score(suite, case, text):
    if suite == 'humaneval':
        return evaluate_python(canonical_completion(text, case), case)
    if suite == 'mbpp':
        fenced = re.search(r'\x60{3}(?:python)?\s*\n(.*?)\x60{3}', text, re.S)
        code = case['setup'] + '\n' + (fenced[1] if fenced else text) + '\ndef _mbpp_unused(): pass\n'
        return evaluate_python(code, case)
    return score_case(suite, text, case)


def run(model, tok, sheet, cap, prepared, router, name, mode):
    records = []
    cache = DecayedRingCache(sheet)
    kernel = LiveAdaptedQwenKernel(model, capacity=cap, regions=1, backend='native')
    try:
        with kernel:
            for n, (suite, case, ids) in enumerate(prepared, 1):
                started = perf_counter()
                selection = router.select(case['prompt']) if mode == 'prompt' else None
                plan = selection.plan_spec if selection else ('columns', (0, 1))
                cache.attach_for_prompt(kernel, plan)
                kernel.prepare_decode_graphs()
                tokens, times = [], []
                stopped = False
                for token in greedy_generate_stream(model, ids, kernel,
                        max_new_tokens=256, eos_token_ids=(tok.eos_token_id,)):
                    tokens.append(token)
                    times.append(perf_counter() - started)
                    if suite == 'gsm8k' and re.search(r'(?m)^####\s*[-+]?\d[\d,.]*(?:\s*\r?\n)',
                                                      tok.decode(tokens, skip_special_tokens=True)):
                        stopped = True
                        break
                kernel.reset_session_state()
                text = tok.decode(tokens, skip_special_tokens=True)
                records.append(dict(
                    suite=suite, id=case['id'], scores=score(suite, case, text), response=text, tokens=len(tokens),
                    stopped_on_answer_line=stopped, experts=plan[1],
                    routed_domain=selection.domains[0] if selection else None,
                    first_token_ms=times[0] * 1000 if times else None,
                    tokens_per_second=(len(tokens) - 1) / (times[-1] - times[0]) if len(times) > 1 else None,
                ))
                if n % 10 == 0:
                    print(f'{name}/{mode} {n}/{len(prepared)} {cache.stats}', flush=True)
        return records, cache.snapshot_counters()
    finally:
        cache.close_all()


@torch.inference_mode()
def main():
    source = ROOT / 'local_outputs/fresh_disjoint_eval.json'
    cohort = json.loads(source.read_text(encoding='utf-8'))
    suites = cohort['datasets']
    out = ROOT / 'local_outputs/gaia_v7_v2_v3_disjoint_eval.json'
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(.75)
    model_id = 'Qwen/Qwen2.5-1.5B-Instruct'
    options = dict(cache_dir=ROOT / '.model-cache/hub', local_files_only=True)
    tok = AutoTokenizer.from_pretrained(model_id, **options)
    prepared = [(suite, case, tok.apply_chat_template([dict(role='user', content=case['prompt'])],
                  add_generation_prompt=True, return_tensors='pt'))
                for suite, rows in suites.items() for case in rows]
    digest = hashlib.sha256(json.dumps([ids.tolist() for _, _, ids in prepared]).encode()).hexdigest()
    if len(prepared) != 200 or digest != cohort['prompt_sha256']:
        raise ValueError('Prompt count or token digest differs from the saved disjoint cohort')
    cap = ((max(ids.shape[1] for _, _, ids in prepared) + 256 + 15) // 16) * 16
    report = dict(seed=cohort['seed'], prompt_sha256=digest, gpu=torch.cuda.get_device_name(),
                  owned_vram_budget_bytes=BUDGET, configurations={})
    stream = torch.cuda.Stream()

    # Measure full owned teardown, including model, KV, graphs and ring weights.
    for name in ('gaia_v7_v2_ext', 'gaia_v7_v3_hardneg'):
        sheet = ExpertSheet.load(ROOT / f'local_checkpoints/{name}.sheet', pin_memory=True)
        for mode in ('prompt', 'static'):
            release_cuda_caches()
            before = memory()
            torch.cuda.reset_peak_memory_stats()
            model = AutoModelForCausalLM.from_pretrained(
                model_id, **options, torch_dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
            router = PromptCouncilRouter(model, tok, {'math': 0, 'coding': 1}) if mode == 'prompt' else None
            with torch.cuda.stream(stream):
                gpu_cases = [(suite, case, ids.cuda()) for suite, case, ids in prepared]
                records, counters = run(model, tok, sheet, cap, gpu_cases, router, name, mode)
            peak = torch.cuda.max_memory_reserved()
            allocated_peak = torch.cuda.max_memory_allocated()
            del model, router, gpu_cases
            release_cuda_caches()
            after = memory()
            deltas = drift(before, after)
            summary = {}
            for suite in suites:
                rows = [row for row in records if row['suite'] == suite]
                passed = sum(row['scores']['passed'] for row in rows)
                speeds = [row['tokens_per_second'] for row in rows if row['tokens_per_second'] is not None]
                summary[suite] = dict(passed=passed, total=len(rows), pass_at_1=passed / len(rows),
                                      median_tokens_per_second=median(speeds) if speeds else None)
            passed = sum(row['scores']['passed'] for row in records)
            accuracy = sum(row['routed_domain'] == ('math' if row['suite'] == 'gsm8k' else 'coding')
                           for row in records) / len(records) if mode == 'prompt' else None
            report['configurations'].setdefault(name, {})[mode] = dict(
                total_passed=passed, total=len(records), overall_pass_at_1=passed / len(records),
                suites=summary, records=records, routing_accuracy=accuracy, ring_cache_stats=counters,
                peak_vram_bytes=peak, peak_allocated_bytes=allocated_peak, post_teardown_vram_bytes=after,
                teardown_drift=deltas, drift_bytes=deltas['reserved'], device_drift_bytes=deltas['device_used'],
                under_vram_budget=peak <= BUDGET)
            atomic_write(out, (json.dumps(report, indent=2) + '\n').encode())
            print(f'{name}/{mode}: {passed}/{len(records)}, peak={peak}, teardown drift={deltas}', flush=True)

    print(f'Saved {out}', flush=True)
    return int(any(not row['under_vram_budget'] or row['drift_bytes']
                   for modes in report['configurations'].values() for row in modes.values()))


if __name__ == '__main__':
    raise SystemExit(main())
