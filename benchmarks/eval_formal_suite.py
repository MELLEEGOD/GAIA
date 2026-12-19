"""Offline evaluators and sequential HF FP16 / GAIA base / GAIA council comparison."""

import argparse
from decimal import Decimal, InvalidOperation
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import signal
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.formal_fixtures import CASES, DOMAIN_SEEDS
from core.atomic_io import atomic_write
from moe2council.expert_sheet import ExpertSheet, is_expert_sheet
from moe2council.structured_output import Schema, conforms, same_json
from moe2council.tool_calls import ToolPlan, strict_json

CONFIGURATIONS = ('vanilla_hf', 'gaia_base', 'gaia_council')
NUMBER = re.compile(r'[-+]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?')


def numeric_answer(text):
    matches = NUMBER.findall(text.rsplit('####', 1)[-1])
    if not matches:
        return None
    try:
        value = Decimal(matches[-1].replace(',', ''))
        return value if value.is_finite() else None
    except InvalidOperation:
        return None


def python_completion(text, case):
    fenced = re.search(r'```(?:python)?\s*\n(.*?)```', text, re.DOTALL)
    code = fenced[1] if fenced else text
    if re.search(r'\bdef\s+' + re.escape(case['entry_point']) + r'\s*\(', code) is None:
        code = case.get('code_prompt', case['prompt']) + code
    return code


def windows_process_job(child):
    """A private job owns this candidate, bounds memory and prevents descendants."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [('process_time', ctypes.c_int64), ('job_time', ctypes.c_int64),
            ('flags', wintypes.DWORD), ('min_working', ctypes.c_size_t), ('max_working', ctypes.c_size_t),
            ('processes', wintypes.DWORD), ('affinity', ctypes.c_size_t),
            ('priority', wintypes.DWORD), ('scheduling', wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [('basic', Basic), ('io', ctypes.c_uint64 * 6), ('process_memory', ctypes.c_size_t),
                    ('job_memory', ctypes.c_size_t), ('peak_process', ctypes.c_size_t), ('peak_job', ctypes.c_size_t)]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateJobObjectW(None, None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    limits = Extended()
    limits.basic.flags = 0x2000 | 0x100 | 0x8  # kill on close, process memory, active process count
    limits.basic.processes, limits.process_memory = 1, 512 * 1024 * 1024
    if (not kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            or not kernel.AssignProcessToJobObject(handle, int(child._handle))):
        error = ctypes.get_last_error()
        kernel.CloseHandle(handle)
        raise ctypes.WinError(error)
    return lambda: kernel.CloseHandle(handle)


def evaluate_python(text, case, timeout=2.):
    """Process/cwd isolation and a process-tree timeout, not an adversarial sandbox."""
    if not 0 < timeout <= 60:
        raise ValueError('Use a code timeout in (0, 60] seconds')
    code = python_completion(text, case) + '\n' + case['test'] + '\ncheck(' + case['entry_point'] + ')\n'
    limits = ("import os\nif os.name != 'nt':\n import resource\n"
              " resource.setrlimit(resource.RLIMIT_AS, (536870912, 536870912))\n"
              " resource.setrlimit(resource.RLIMIT_FSIZE, (1048576, 1048576))\n"
              " resource.setrlimit(resource.RLIMIT_CPU, (60, 60))\n")
    env = {key: os.environ[key] for key in ('SystemRoot', 'WINDIR', 'PATH', 'TEMP', 'TMP') if key in os.environ}
    with tempfile.TemporaryDirectory(prefix='gaia_eval_') as directory:
        path = Path(directory) / 'candidate.py'
        completion = Path(directory) / 'completed'
        # The candidate cannot start before the parent installs its Windows job.
        trailer = "\nimport builtins as _gaia_builtins\nwith _gaia_builtins.open('completed', 'w') as _gaia_result:\n _gaia_result.write('passed')\n"
        path.write_text('import sys\nsys.stdin.readline()\n' + limits + code + trailer, encoding='utf-8')
        child = subprocess.Popen([getattr(sys, '_base_executable', sys.executable), '-I', '-S', str(path)], cwd=directory, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=os.name != 'nt',
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0))
        close_job = None
        try:
            if os.name == 'nt':
                close_job = windows_process_job(child)
            child.stdin.write(b'go\n')
            child.stdin.close()
            exited = child.wait(timeout=timeout) == 0
            return dict(passed=exited and completion.is_file() and completion.read_text() == 'passed', timed_out=False)
        except subprocess.TimeoutExpired:
            if os.name == 'nt':
                child.kill()
            else:
                os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=10)
            return dict(passed=False, timed_out=True)
        finally:
            if child.stdin and not child.stdin.closed:
                child.stdin.close()
            if close_job:
                close_job()
            if child.poll() is None:
                child.kill()
                child.wait(timeout=10)


def verify_instruction(text, rule):
    kind = rule['type']
    if kind in ('json', 'schema', 'json_equals'):
        try:
            value = strict_json(text)
            return kind == 'json' or (same_json(value, rule['value']) if kind == 'json_equals' else conforms(value, rule['schema']))
        except (ValueError, TypeError, json.JSONDecodeError):
            return False
    if kind in ('words', 'sentences', 'bullets'):
        if kind == 'words':
            count = len(re.findall(r"\b[\w]+(?:['’-][\w]+)*\b", text))
        elif kind == 'sentences':
            count = len(re.findall(r'[^.!?\n]+[.!?](?:\s|$)', text))
        else:
            lines = [line for line in text.splitlines() if line.strip()]
            if any(re.match(r'^\s*[-*+]\s+\S', line) is None for line in lines):
                return False
            count = len(lines)
        return (count == rule['exact'] if 'exact' in rule else rule.get('min', 0) <= count <= rule.get('max', float('inf')))
    if kind in ('keywords', 'forbidden'):
        present = [re.search(r'(?<!\w)' + re.escape(word) + r'(?!\w)', text, re.IGNORECASE) is not None for word in rule['values']]
        return all(present) if kind == 'keywords' else not any(present)
    if kind == 'sections':
        headings = [re.sub(r'^\s*#{1,6}\s*|:\s*$', '', line).strip().casefold() for line in text.splitlines()]
        positions = [headings.index(title.casefold()) if title.casefold() in headings else -1 for title in rule['values']]
        return all(index >= 0 for index in positions) and positions == sorted(set(positions))
    raise ValueError('Unsupported instruction verifier: ' + kind)


def score_case(suite, text, case, timeout=2.):
    if suite == 'gsm8k':
        expected, actual = numeric_answer(str(case['answer'])), numeric_answer(text)
        return dict(passed=actual is not None and expected is not None and actual == expected)
    if suite == 'humaneval':
        return evaluate_python(text, case, timeout)
    if suite == 'ifeval':
        if 'instruction_id_list' in case:
            from benchmarks.public_ifeval import strict_checks
            checks = strict_checks(text, case)
        else:
            checks = [verify_instruction(text, rule) for rule in case['constraints']]
        result = dict(passed=bool(checks) and all(checks), instruction_passes=sum(checks), instructions=len(checks))
        json_rules = [rule for rule in case.get('constraints', []) if rule['type'] in ('schema', 'json')]
        if json_rules:
            result['schema_valid'] = all(verify_instruction(text, rule) for rule in json_rules)
        return result
    if suite != 'tools':
        raise ValueError('Unknown evaluation suite')
    if 'tools' not in case:
        try:
            value = strict_json(text)
            valid = conforms(value, case['schema'])
            return dict(passed=valid and same_json(value, case['expected']), schema_valid=valid,
                        argument_values_correct=0, argument_values_total=0)
        except (ValueError, TypeError, json.JSONDecodeError):
            return dict(passed=False, schema_valid=False, argument_values_correct=0, argument_values_total=0)
    expected = case['expected']
    if expected is None:
        content = text.strip()
        try:
            value = strict_json(content)
        except (ValueError, TypeError, json.JSONDecodeError):
            value = None
        called = ('<tool_call>' in content or '</tool_call>' in content or
                  isinstance(value, dict) and any(key in value for key in ('name', 'tool_calls', 'arguments')))
        abstained = bool(content) and not called
        return dict(passed=abstained and content == case['expected_content'], function_correct=abstained,
                    abstention_correct=abstained, argument_values_correct=0, argument_values_total=0)
    try:
        content = text.strip()
        if content.startswith('<tool_call>') and content.endswith('</tool_call>'):
            content = content[len('<tool_call>'):-len('</tool_call>')].strip()
        value = strict_json(content)
        plan = ToolPlan(case['tools'], case.get('tool_choice', 'required'))
        valid = conforms(value, plan.response_format()['json_schema']['schema'])
        name = isinstance(value, dict) and value.get('name') == expected['name']
        arguments = isinstance(value, dict) and same_json(value.get('arguments'), expected['arguments'])
        fields = expected['arguments']
        actual = value.get('arguments', {}) if isinstance(value, dict) else {}
        arguments_correct = sum(isinstance(actual, dict) and key in actual and same_json(actual[key], item) for key, item in fields.items())
        return dict(passed=valid and name and arguments, schema_valid=valid, function_correct=name,
                    arguments_correct=arguments, argument_values_correct=arguments_correct, argument_values_total=len(fields))
    except (ValueError, TypeError, json.JSONDecodeError):
        return dict(passed=False, schema_valid=False, function_correct=False, arguments_correct=False,
                    argument_values_correct=0, argument_values_total=len(case['expected']['arguments']))


def load_cases(suites, dataset_dir=None, limit=None):
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('limit must be positive')
    result = {}
    for suite in suites:
        if suite not in CASES:
            raise ValueError('Unknown suite: ' + suite)
        if dataset_dir is None:
            rows = [dict(row) for row in CASES[suite]]
        else:
            path = Path(dataset_dir) / (suite + '.jsonl')
            rows = []
            with path.open(encoding='utf-8') as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    if len(line) > 1024 * 1024:
                        raise ValueError('Dataset rows must be at most 1 MiB')
                    row = json.loads(line)
                    if suite == 'gsm8k' and 'question' in row and 'prompt' not in row:
                        row['prompt'] = row['question'] + '\nEnd your answer with #### and the final number.'
                    if suite == 'humaneval' and 'code_prompt' not in row:
                        row['code_prompt'] = row['prompt']
                        row['prompt'] = 'Complete this Python function. Output only Python code.\n' + row['prompt']
                    rows.append(row)
                    if limit and len(rows) >= limit:
                        break
        rows = rows[:limit] if limit else rows
        if not rows:
            raise ValueError('Evaluation suites cannot be empty')
        required = {'gsm8k': ('answer',), 'humaneval': ('test', 'entry_point'), 'ifeval': (), 'tools': ('expected',)}[suite]
        for number, row in enumerate(rows):
            if not isinstance(row.get('prompt'), str) or not row['prompt'].strip() or any(key not in row for key in required):
                raise ValueError('Invalid ' + suite + ' case')
            if suite == 'ifeval':
                if 'instruction_id_list' in row:
                    if not row['instruction_id_list'] or len(row['instruction_id_list']) != len(row.get('kwargs', [])):
                        raise ValueError('Invalid IFEval instruction ids/kwargs')
                elif not row.get('constraints'):
                    raise ValueError('IFEval cases require verifiable instructions')
                for rule in row.get('constraints', []):
                    if rule['type'] == 'schema':
                        Schema(rule['schema'])
            if suite == 'tools':
                if 'tools' in row:
                    plan = ToolPlan(row['tools'], row.get('tool_choice', 'required'))
                    if row['expected'] is None and (plan.forced or not isinstance(row.get('expected_content'), str)):
                        raise ValueError('Abstention requires auto/none choice and expected_content')
                else:
                    Schema(row['schema'])
            row.setdefault('id', row.get('task_id', f'{suite}/{number}'))
            row.setdefault('ring', {'gsm8k': 1, 'humaneval': 2, 'ifeval': 0, 'tools': 3}[suite])
        result[suite] = rows
    return result


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = int(position)
    return values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (position - lower)


def timing_summary(rows):
    result = {}
    for key in ('steady_tokens_per_second', 'fresh_ttft_ms', 'prefix_ttft_ms'):
        values = [row[key] for row in rows if row[key] is not None]
        result[key] = median(values) if values else None
    result['p99_itl_ms'] = percentile([value for row in rows for value in row['inter_token_ms']], .99)
    return result


def routing_summary(rows):
    routes = [row for row in rows if row['routed_ring'] is not None]
    abstentions = [row['routing_abstained'] for row in routes if row.get('routing_abstained') is not None]
    confusion = {}
    for row in routes:
        actual, expected = str(row['routed_ring']), str(row['expected_ring'])
        confusion.setdefault(expected, {}).setdefault(actual, 0)
        confusion[expected][actual] += 1
    return dict(routing_accuracy=sum(row['routed_ring'] == row['expected_ring'] for row in routes) / len(routes) if routes else None,
                base_ring_rate=sum(row['routed_ring'] == 0 for row in routes) / len(routes) if routes else None,
                abstention_rate=sum(abstentions) / len(abstentions) if abstentions else None, routing_confusion=confusion)


def summarize(rows):
    result = dict(total=len(rows), passed=sum(row['scores']['passed'] for row in rows))
    result['pass_at_1'] = result['passed'] / result['total'] if rows else 0.
    result['suites'] = {}
    for suite in dict.fromkeys(row['suite'] for row in rows):
        selected = [row for row in rows if row['suite'] == suite]
        scores = [row['scores'] for row in selected]
        metrics = dict(total=len(selected), pass_at_1=sum(score['passed'] for score in scores) / len(scores))
        if suite == 'gsm8k':
            metrics['exact_match_rate'] = metrics['pass_at_1']
        if suite == 'ifeval':
            metrics['strict_prompt_accuracy'] = metrics['pass_at_1']
            metrics['strict_instruction_accuracy'] = sum(score['instruction_passes'] for score in scores) / sum(score['instructions'] for score in scores)
        for key in ('schema_valid', 'function_correct', 'arguments_correct', 'abstention_correct'):
            available = [score[key] for score in scores if key in score]
            if available:
                metrics[key + '_rate'] = sum(available) / len(available)
        if suite == 'tools':
            total = sum(score['argument_values_total'] for score in scores)
            metrics['argument_value_accuracy'] = sum(score['argument_values_correct'] for score in scores) / total if total else None
        metrics.update(timing_summary(selected))
        metrics.update(routing_summary(selected))
        result['suites'][suite] = metrics
    result.update(routing_summary(rows))
    result.update(timing_summary(rows))
    return result


def row_result(suite, case, text, *, arrivals=(), prefix_ttft=None, routed=None, abstained=None, timeout=2.):
    itl = [(right - left) * 1000 for left, right in zip(arrivals, arrivals[1:])]
    steady = (len(arrivals) - 1) / (arrivals[-1] - arrivals[0]) if len(arrivals) > 1 and arrivals[-1] > arrivals[0] else None
    return dict(suite=suite, id=case['id'], scores=score_case(suite, text, case, timeout),
        response=text[:2000], returned_tokens=len(arrivals) if arrivals else None, routed_ring=routed,
        routing_abstained=abstained, expected_ring=case['ring'],
        fresh_ttft_ms=arrivals[0] * 1000 if arrivals else None, prefix_ttft_ms=prefix_ttft,
        steady_tokens_per_second=steady, inter_token_ms=itl)


def mock_run(cases, timeout, sheet_path=None):
    rows = [row_result(suite, case, case.get('mock_response', ''), timeout=timeout) for suite, entries in cases.items() for case in entries]
    result = dict(summary=summarize(rows), cases=rows, measurement_scope='Scripted fixture scoring only; no model inference or hardware measurements',
        peak_vram_bytes=None, post_close_drift_bytes=None, teardown_drift_bytes=None,
        speculative_acceptance_rate=None, ring_cache_stats=None)
    if sheet_path is not None:
        sheet = ExpertSheet.load(sheet_path, pin_memory=False)
        result['adapter_provenance'] = dict(kind='expert_sheet', spec=vars(sheet.spec))
    return result


def markdown(report):
    lines = ['# Formal comparison', '', report['scope'], '',
             '| Configuration | Pass@1 | Tool schema validity | Steady tok/s | Fresh TTFT ms | Prefix TTFT ms | p99 ITL ms | Peak owned VRAM bytes | Post-close drift bytes |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    def display(value):
        return 'n/a' if value is None else f'{value:.3f}' if isinstance(value, float) else str(value)
    for name, result in report['configurations'].items():
        summary = result['summary']
        schema = summary['suites'].get('tools', {}).get('schema_valid_rate')
        values = [name, summary['pass_at_1'], schema, summary['steady_tokens_per_second'], summary['fresh_ttft_ms'],
                  summary['prefix_ttft_ms'], summary['p99_itl_ms'], result['peak_vram_bytes'], result['post_close_drift_bytes']]
        lines.append('| ' + ' | '.join(display(value) for value in values) + ' |')
    lines += ['', 'Greedy decoding uses identical rendered prompt tokens and token limits. Council alone enables schema/tool constraints; that difference is explicit.',
              'Built-in fixtures are synthetic mini-slices, not published benchmark scores. HumanEval candidates run in a temporary subprocess with a process-tree timeout; this is not a security sandbox.',
              'Steady throughput excludes the first token. Peak owned VRAM includes native slabs. Raw device-wide counters can reflect external desktop activity.',
              '', '## Per-suite accuracy', '', '| Configuration | Suite | Cases | Pass@1 | Schema validity | Function accuracy | Argument value accuracy |', '|---|---|---:|---:|---:|---:|---:|']
    for name, result in report['configurations'].items():
        for suite, metrics in result['summary']['suites'].items():
            lines.append(f"| {name} | {suite} | {metrics['total']} | {metrics['pass_at_1']:.3f} | "
                         + ' | '.join(display(metrics.get(key)) for key in ('schema_valid_rate', 'function_correct_rate', 'argument_value_accuracy')) + ' |')
    lines += ['', '## Routing and memory limits', '']
    for name, result in report['configurations'].items():
        lines.append(f"{name}: routing accuracy {display(result['summary']['routing_accuracy'])}; "
                     f"lookup acceptance {display(result['speculative_acceptance_rate'])}; "
                     f"teardown drift {result['teardown_drift_bytes']}; "
                     f"device-used saturated: {result.get('device_used_saturated', 'n/a')}.")
        counters = result.get('ring_cache_stats')
        if counters is not None:
            lines.append(f"{name} ring cache: " + ', '.join(f'{key}={value}' for key, value in counters.items()) + '.')
        lines.append(result['measurement_scope'])
    lines += ['', 'WDDM device-used saturation cannot exclude paging. The owned-memory gate remains strictly below physical capacity. ',
              'Post-close drift is sampled raw. Full teardown separately releases models/graphs/slabs, collects garbage, synchronizes CUDA, clears cuBLAS workspaces when available, and empties the allocator cache.']
    for attempt in report.get('invalidated_attempts', []):
        lines += ['', attempt['reason']]
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mock', action='store_true')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--suites', default='gsm8k,humaneval,ifeval,tools')
    parser.add_argument('--dataset-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'benchmarks')
    parser.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--max-tokens', type=int, default=128)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--code-timeout', type=float, default=2.)
    parser.add_argument('--dev-only', action='store_true', help='Train/dev data only: skip repeated prefix timing probes')
    parser.add_argument('--worker', choices=CONFIGURATIONS, help=argparse.SUPPRESS)
    parser.add_argument('--worker-output', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not 1 <= args.max_tokens <= 1024 or not 0 < args.code_timeout <= 60 or not 0 <= args.seed < 2**63:
        parser.error('Use 1..1024 tokens, a positive code timeout <=60s, and a nonnegative seed <2**63')
    suites = args.suites.split(',')
    cases = load_cases(suites, args.dataset_dir, args.limit)
    if args.dev_only:
        for entries in cases.values():
            for case in entries:
                source = case.get('source', {})
                if source.get('split') not in ('train', 'dev') or source.get('dataset') in ('google/IFEval', 'openai/openai_humaneval'):
                    parser.error('--dev-only requires explicit non-evaluation train/dev provenance')
    if args.dataset_dir:
        dataset_root = args.dataset_dir.parent if args.dataset_dir.name == 'dev' else args.dataset_dir
        os.environ['GAIA_IFEVAL_RUNTIME'] = str(dataset_root.resolve() / 'ifeval_runtime')
    if args.worker:
        from benchmarks.formal_inference import real_run
        result = real_run(args.worker, cases, args)
        atomic_write(args.worker_output, json.dumps(result, allow_nan=False).encode())
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    if args.mock:
        sheet_path = args.checkpoint if is_expert_sheet(args.checkpoint) else None
        results = {name: mock_run(cases, args.code_timeout, sheet_path if name == 'gaia_council' else None)
                   for name in CONFIGURATIONS}
    else:
        run_directory = Path(tempfile.mkdtemp(prefix='hardware_signoff_formal_', dir=ROOT / 'benchmarks'))
        for name in CONFIGURATIONS:
            destination = run_directory / (name + '.json')
            command = [sys.executable, str(Path(__file__).resolve()), '--worker', name, '--worker-output', str(destination),
                       '--suites', args.suites, '--model', args.model, '--max-tokens', str(args.max_tokens),
                       '--seed', str(args.seed), '--code-timeout', str(args.code_timeout)]
            for option, value in (('--limit', args.limit), ('--dataset-dir', args.dataset_dir), ('--checkpoint', args.checkpoint)):
                if value is not None:
                    command.extend([option, str(value)])
            if args.dev_only:
                command.append('--dev-only')
            with (run_directory / (name + '.log')).open('w', encoding='utf-8') as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if result.returncode:
                raise RuntimeError(f'{name} failed; inspect {run_directory / (name + ".log")}')
            results[name] = json.loads(destination.read_text(encoding='utf-8'))
            print(f'{name}: {results[name]["summary"]}', flush=True)
        if len({result['prompt_token_sha256'] for result in results.values()}) != 1:
            raise RuntimeError('Configurations received different rendered prompt tokens')
        if len({tuple(result['eos_token_ids']) for result in results.values()}) != 1:
            raise RuntimeError('Configurations received different EOS stop criteria')
    report = dict(scope=('Scripted CPU scoring smoke; all performance fields are unavailable.' if args.mock else
        'RTX comparison on local weights. Built-in synthetic fixtures unless dataset_dir is supplied. Synthetic rank-16 council adapters unless a checkpoint is supplied; no specialist accuracy claim.'),
        mock=args.mock, model=args.model, seed=args.seed, temperature=0., max_new_tokens=args.max_tokens,
        dataset_dir=str(args.dataset_dir) if args.dataset_dir else None,
        dataset_sha256=hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
        suite_sizes={suite: len(entries) for suite, entries in cases.items()}, configurations=results)
    import torch
    import transformers
    report['environment'] = dict(torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda)
    report['generation'] = dict(greedy=True, repetition_penalty=1., top_p=1., top_k=0)
    report['generation']['prefix_probe_max_new_tokens'] = 1
    report['dev_only'] = args.dev_only
    if args.dataset_dir and (args.dataset_dir / 'manifest.json').is_file():
        manifest_path = args.dataset_dir / 'manifest.json'
        report['dataset_manifest_sha256'] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        report['dataset_manifest'] = json.loads(manifest_path.read_text(encoding='utf-8'))
    report['status'] = 'MOCK' if args.mock else 'PASS' if all(result['zero_drift'] and result['under_device_ceiling'] for result in results.values()) else 'FAIL'
    atomic_write(args.output_dir / 'formal_comparison_report.json', (json.dumps(report, indent=2, allow_nan=False) + '\n').encode())
    atomic_write(args.output_dir / 'formal_comparison_report.md', markdown(report).encode())
    print(f"{report['status']}: {args.output_dir / 'formal_comparison_report.md'}", flush=True)
    return 0 if report['status'] in ('PASS', 'MOCK') else 1


if __name__ == '__main__':
    raise SystemExit(main())
