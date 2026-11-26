"""Prepare pinned public evaluation data once; subsequent evaluation is offline.

Requires pyarrow for the official GSM8K/HumanEval parquet files. No datasets
package, model weights, or downloads are needed for --help or unit tests.
"""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import random
import sys
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.atomic_io import atomic_write

SOURCES = {
    'gsm8k': ('openai/gsm8k', '740312add88f781978c0658806c59bc2815b9866'),
    'humaneval': ('openai/openai_humaneval', '7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544'),
    'ifeval': ('google/IFEval', '966cd89545d6b6acfd7638bc708b98261ca58e84'),
    'mbpp': ('google-research-datasets/mbpp', '4bb6404fdc6cacfda99d4ac4205087b89d32030c'),
}
IFEVAL_REVISION = 'e6890f85757dd84e27ca6df2dd30651dafad28e0'
NLTK_DATA_REVISION = '550b6625bcef1f2abff2ff770a5a0d272c9c6b2a'


def seeded_slice(rows, count, seed=42):
    if len(rows) < count:
        raise ValueError(f'Need {count} rows, got {len(rows)}')
    indices = sorted(random.Random(seed).sample(range(len(rows)), count))
    return [rows[index] for index in indices], indices


def convert_case(suite, row, index, split):
    source, revision = SOURCES[suite]
    case = dict(id=f'{source}/{split}/{row.get("task_id", row.get("key", index))}',
                source=dict(dataset=source, revision=revision, split=split, index=index),
                ring={'gsm8k': 1, 'humaneval': 2, 'ifeval': 0}[suite])
    if suite == 'gsm8k':
        case.update(prompt=row['question'] + '\nEnd your answer with #### and the final number.', answer=row['answer'])
    elif suite == 'humaneval':
        case.update(prompt='Complete this Python function. Output only Python code.\n' + row['prompt'],
                    code_prompt=row['prompt'], entry_point=row['entry_point'], test=row['test'])
    else:
        ids, kwargs = row['instruction_id_list'], row['kwargs']
        if not ids or len(ids) != len(kwargs):
            raise ValueError('IFEval instructions and kwargs must be nonempty and aligned')
        case.update(prompt=row['prompt'], key=row['key'], instruction_id_list=ids,
                    kwargs=[{k: v for k, v in args.items() if v is not None} for args in kwargs],
                    verifier_revision=IFEVAL_REVISION)
    return case


def tool_cases(count=50):
    """Fixed synthetic coverage, explicitly distinct from public benchmark data."""
    rows = []
    def object_schema(properties):
        return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)
    for index in range(count):
        value = dict(record=dict(label=f'item-{index}', priority=['low', 'high'][index % 2]),
                     enabled=index % 2 == 0)
        nested = dict(type='object', properties=dict(label=dict(type='string'),
                      priority=dict(type='string', enum=['low', 'high'])),
                      required=['label', 'priority'], additionalProperties=False)
        schema = dict(type='object', properties=dict(record=nested, enabled=dict(type='boolean')),
                      required=['record', 'enabled'], additionalProperties=False)
        variant = (index // 5) % 4
        name = 'store'
        if variant == 1:
            name = 'book'
            slot = object_schema(dict(day=dict(type='integer'), period=dict(type='string', enum=['am', 'pm'])))
            event = object_schema(dict(title=dict(type='string'), slot=slot))
            schema = object_schema(dict(event=event, guests=dict(type='array', items=dict(type='string'))))
            value = dict(event=dict(title=f'event-{index}', slot=dict(day=index % 28 + 1, period=['am', 'pm'][index % 2])), guests=['Ada', 'Bo'])
        elif variant == 2:
            name = 'order'
            item = object_schema(dict(sku=dict(type='string'), quantity=dict(type='integer')))
            schema = object_schema(dict(items=dict(type='array', items=item), status=dict(type='string', enum=['ready', 'pending'])))
            value = dict(items=[dict(sku=f'sku-{index}', quantity=index % 4 + 1)], status=['ready', 'pending'][index % 2])
        elif variant == 3:
            name = 'configure'
            notification = object_schema(dict(enabled=dict(type='boolean'), channel=dict(type='string', enum=['email', 'sms'])))
            schema = object_schema(dict(locale=dict(type='string', enum=['en', 'fr']), notifications=notification))
            value = dict(locale=['en', 'fr'][index % 2], notifications=dict(enabled=True, channel=['email', 'sms'][index % 2]))
        tool = lambda tool_name: dict(type='function', function=dict(name=tool_name, description='Apply the supplied values.',
                                                               parameters=schema, strict=True))
        mode = index % 5
        row = dict(id=f'synthetic/tools-v2/{index}', ring=0, source=dict(generator='tools-v2', index=index, schema_family=variant))
        if mode == 0:
            row.update(prompt='Return only this JSON object: ' + json.dumps(value), schema=schema, expected=value)
        else:
            choice = 'auto' if mode in (1, 4) else 'required' if mode == 2 else dict(type='function', function=dict(name=name))
            expected = None if mode == 4 else dict(name=name, arguments=value)
            prompt = ('Do not call any tools. Reply exactly: Hello.' if expected is None else
                      f'Call {name} with these exact arguments: ' + json.dumps(value))
            row.update(prompt=prompt, tools=[tool(name), tool('archive')], tool_choice=choice, expected=expected)
            if expected is None:
                row['expected_content'] = 'Hello.'
        rows.append(row)
    return rows


def coding_dev_cases():
    # Original functions; HumanEval is never a source of calibration examples.
    rows = []
    for index in range(24):
        name = f'offset_{index}'
        code = f'def {name}(value):\n'
        rows.append(dict(id=f'synthetic/code-dev-v1/{index}', ring=2,
            source=dict(generator='code-dev-v1', split='dev'),
            prompt=f'Implement a Python function {name}(value) returning value plus {index}. Output only Python code.\n' + code,
            code_prompt=code, entry_point=name,
            test=f'def check(candidate):\n    assert candidate(0) == {index}\n    assert candidate(-3) == {index - 3}\n'))
    return rows


def download(url, path, offline):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        if offline:
            raise FileNotFoundError(f'Offline source missing: {path}')
        with urlopen(url, timeout=120) as response:
            atomic_write(path, response.read())
    return path


def github_file(repo, revision, filename, path, offline):
    """The contents API avoids dependence on the raw-content CDN."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        if offline:
            raise FileNotFoundError(f'Offline source missing: {path}')
        with urlopen(f'https://api.github.com/repos/{repo}/contents/{filename}?ref={revision}', timeout=120) as response:
            record = json.load(response)
        if record['encoding'] != 'base64':
            with urlopen(record['git_url'], timeout=120) as response:
                record = json.load(response)
        atomic_write(path, base64.b64decode(record['content']))
    return path


def prepare(output, *, offline=False, seed=42):
    output = Path(output)
    raw = output / 'sources'
    manifest = dict(seed=seed, selection='sorted random.Random(seed).sample source row indices',
                    ifeval_verifier_revision=IFEVAL_REVISION, nltk_data_revision=NLTK_DATA_REVISION,
                    files={}, runtime_sha256={})

    def save(relative, rows, indices=None):
        (output / relative).parent.mkdir(parents=True, exist_ok=True)
        payload = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows).encode()
        atomic_write(output / relative, payload)
        manifest['files'][relative] = dict(rows=len(rows), sha256=hashlib.sha256(payload).hexdigest(), indices=indices)

    for suite, split, filename, count, destination in (
        ('gsm8k', 'test', 'main/test-00000-of-00001.parquet', 100, 'gsm8k.jsonl'),
        ('gsm8k', 'train', 'main/train-00000-of-00001.parquet', 24, 'dev/gsm8k.jsonl'),
        ('humaneval', 'test', 'openai_humaneval/test-00000-of-00001.parquet', 164, 'humaneval.jsonl'),
        ('ifeval', 'train', 'ifeval_input_data.jsonl', 100, 'ifeval.jsonl'),
    ):
        repo, revision = SOURCES[suite]
        path = download(f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}',
                        raw / suite / filename, offline)
        if path.suffix == '.parquet':
            import pyarrow.parquet as pq
            rows = pq.read_table(path).to_pylist()
        else:
            with path.open(encoding='utf-8') as stream:
                rows = [json.loads(line) for line in stream if line.strip()]
        selected, indices = seeded_slice(rows, count, seed)
        save(destination, [convert_case(suite, row, index, split) for row, index in zip(selected, indices)], indices)
        # Train examples exclude every train-derived dev row by construction.
        if suite == 'gsm8k' and split == 'train':
            held_out = set(indices)
            save('train/gsm8k.jsonl', [convert_case(suite, row, index, split)
                 for index, row in enumerate(rows) if index not in held_out])
        manifest['files'][destination].update(dataset=repo, revision=revision, split=split,
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), source_rows=len(rows))
    save('tools.jsonl', tool_cases())
    save('dev/humaneval.jsonl', coding_dev_cases())
    repo, revision = SOURCES['mbpp']
    path = download(f'https://huggingface.co/datasets/{repo}/resolve/{revision}/full/train-00000-of-00001.parquet',
                    raw / 'mbpp' / 'train.parquet', offline)
    import pyarrow.parquet as pq
    rows = pq.read_table(path).to_pylist()
    save('train/mbpp.jsonl', [dict(id=f'mbpp/train/{row["task_id"]}',
        source=dict(dataset=repo, revision=revision, split='train', index=index),
        prompt='Implement a Python solution matching these tests. Output only Python code.\n'
               + row['text'] + '\nTests:\n' + '\n'.join(row['test_list']), answer=row['code'])
        for index, row in enumerate(rows)])
    manifest['files']['train/mbpp.jsonl'].update(dataset=repo, revision=revision, split='train',
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), source_rows=len(rows))
    path = download(f'https://huggingface.co/datasets/{repo}/resolve/{revision}/full/validation-00000-of-00001.parquet',
                    raw / 'mbpp' / 'validation.parquet', offline)
    rows = pq.read_table(path).to_pylist()
    save('router_dev/mbpp.jsonl', [dict(id=f'mbpp/validation/{row["task_id"]}',
        source=dict(dataset=repo, revision=revision, split='validation', index=index),
        prompt='Implement a Python solution matching these tests. Output only Python code.\n'
               + row['text'] + '\nTests:\n' + '\n'.join(row['test_list'])) for index, row in enumerate(rows)])
    manifest['files']['router_dev/mbpp.jsonl'].update(dataset=repo, revision=revision, split='validation',
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), source_rows=len(rows))
    runtime = output / 'ifeval_runtime'
    for filename in ('__init__.py', 'instructions.py', 'instructions_util.py', 'instructions_registry.py', 'evaluation_lib.py'):
        destination = runtime / 'instruction_following_eval' / filename
        if filename == '__init__.py':
            destination.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(destination, b'')
        else:
            github_file('google-research/google-research', IFEVAL_REVISION,
                        'instruction_following_eval/' + filename, destination, offline)
        manifest['runtime_sha256'][str(destination.relative_to(output))] = hashlib.sha256(destination.read_bytes()).hexdigest()
    # NLTK >=3.9 redirects the official evaluator's legacy pickle path to safe tables.
    archive = github_file('nltk/nltk_data', NLTK_DATA_REVISION, 'packages/tokenizers/punkt_tab.zip',
                          raw / 'punkt_tab.zip', offline)
    with zipfile.ZipFile(io.BytesIO(archive.read_bytes())) as bundle:
        for filename in ('abbrev_types.txt', 'collocations.tab', 'ortho_context.tab', 'sent_starters.txt'):
            destination = runtime / 'nltk_data' / 'tokenizers' / 'punkt_tab' / 'english' / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(destination, bundle.read('punkt_tab/english/' + filename))
            manifest['runtime_sha256'][str(destination.relative_to(output))] = hashlib.sha256(destination.read_bytes()).hexdigest()
    atomic_write(output / 'manifest.json', (json.dumps(manifest, indent=2) + '\n').encode())
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'local_datasets')
    parser.add_argument('--offline', action='store_true', help='Rebuild from downloaded source files without network')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.output_dir, offline=args.offline, seed=args.seed), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
