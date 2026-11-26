"""Calibrate CPU-only routing on train/dev data, then evaluate held-out dev once."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoTokenizer
from benchmarks.formal_fixtures import DOMAIN_SEEDS
from moe2council.adapter_forge import engine_for_layout, read_tensor, tensor_map, training_rows
from moe2council.checkpoints import read_checkpoint
from moe2council.text_intents import evaluate_router_confusion


GENERAL_CALIBRATION = [
    'Write a short greeting using exactly four words.',
    'Give a bulleted list of three ways to relax.',
    'Use only uppercase letters in your answer.',
    'Keep your response friendly and brief.',
    'Describe a sunset in two sentences.',
    'Finish every paragraph with the phrase thank you.',
    'Reply in English with no quotation marks.',
    'Tell a peaceful story about a little bird.',
]
GENERAL_HELD_OUT = [
    'Use exactly six words to greet a guest.',
    'Write two bullet points about staying calm.',
    'Answer in lowercase without punctuation.',
    'Make the reply polite and concise.',
    'Describe a rainy walk in a paragraph.',
    'Repeat the closing phrase at the end of each section.',
    'Say whether you understand, in one short sentence.',
    'Tell me a gentle bedtime story about a fox.',
]
JSON_CALIBRATION = [
    'Return only a JSON object containing a title and a boolean flag.',
    'Call the weather tool with the city argument London.',
    'Serialize these values as a JSON array of strings.',
    'Invoke the search tool with the query argument libraries.',
    'Produce structured output matching the required schema.',
    'Use the calculator tool to evaluate the supplied expression.',
    'Return a nested JSON object with required keys.',
    'Select an API tool function and supply its arguments.',
]
JSON_HELD_OUT = [
    'Emit a JSON dictionary with a name and a boolean status.',
    'Invoke the weather API using the city parameter Madrid.',
    'Output a valid JSON list with three string elements.',
    'Call the search function with the query parameter museums.',
    'Validate the required fields of this JSON schema.',
    'Pass the expression to the calculator tool as an argument.',
    'Give only a JSON object with a nested address field.',
    'Choose the appropriate tool call and serialize the arguments.',
]
FORMAT_SEEDS = [
    'instruction following response formatting word count sentence paragraph section bullet list keywords',
    'uppercase lowercase letters punctuation quotation marks English language text response',
    'polite friendly concise brief greeting guest hello understand reply',
    'story bedtime peaceful calm relaxing sunset rainy walk wildlife bird fox',
]
CODE_SEEDS = [
    'Complete this Python function. Output only Python code.\ndef normalize(values):',
    'Implement a Python function increment(value) returning value plus 101. Output only Python code.\ndef increment(value):',
    'Implement a Python function twice(number) returning number times 103. Output only Python code.\ndef twice(number):',
    'Complete this Python function. Output only Python code.\nfrom typing import List\ndef unique(items: List[int]) -> List[int]:',
]
GENERAL_TRAIN = [template.format(topic=topic)
    for topic in ('plants and wildlife', 'preparing meals', 'visiting new places', 'listening to music',
                  'reading novels', 'community festivals', 'learning a hobby', 'spending time outdoors',
                  'caring for friends', 'traditional crafts', 'healthy routines', 'museum exhibits',
                  'sharing stories', 'family celebrations', 'quiet evenings', 'seasons of the year')
    for template in ('Write exactly two sentences about {topic}.', 'Give three short bullet points about {topic}.',
                     'Respond in lowercase letters about {topic}.', 'Answer politely and concisely about {topic}.',
                     'Use no quotation marks when discussing {topic}.', 'Tell a brief story about {topic}.',
                     'Describe {topic} using exactly five words.', 'Repeat the closing phrase after each paragraph about {topic}.')]

# Frozen before the fresh held-out pass; earlier diagnostic prompts are calibration.
FRESH_GENERAL = [f'{instruction} Topic: {topic}.'
    for topic in ('a dinner recipe', 'a forest walk', 'peaceful music', 'a vacation',
                  'friendship', 'rainy weather', 'a painting', 'a bedtime story')
    for instruction in ('Write a brief response in two sentences.', 'Reply in lowercase and use no quotation marks.')]
FRESH_JSON = [text for city in ('Oslo', 'Athens', 'Lima', 'Seoul', 'Nairobi', 'Vienna', 'Dublin', 'Prague')
    for text in (f'Return a JSON object with required city field {city} and a boolean active field.',
                 f'Invoke the weather tool with the city argument {city}.')]
FINAL_GENERAL = [f'{instruction} Topic: {topic}.'
    for topic in ('kindness', 'warm tea', 'good manners', 'forest birds', 'an old poem',
                  'peaceful gardening', 'a relaxing melody', 'a sunset view')
    for instruction in ('Give a short answer in three sentences.', 'Use lowercase letters and avoid quotation marks.')]
FINAL_JSON = [text for city in ('Bern', 'Accra', 'Riga', 'Kyoto', 'Quito', 'Suva', 'Brno', 'Pune')
    for text in (f'Output only a JSON record containing the city {city} and an active boolean.',
                 f'Call the weather function using the city parameter {city}.')]
NEW_GENERAL = [f'{instruction} Topic: {topic}.'
    for topic in ('ocean waves', 'a family meal', 'a friendly conversation', 'a little garden',
                  'a quiet library', 'a nature documentary', 'a ceramic vase', 'a folk song')
    for instruction in ('Give a short answer in three sentences.', 'Use lowercase letters and avoid quotation marks.')]
NEW_JSON = [text for city in ('Baku', 'Tunis', 'Leeds', 'Porto', 'Busan', 'Basel', 'Ulm', 'Nice')
    for text in (f'Output only a JSON record containing the city {city} and an active boolean.',
                 f'Call the weather function using the city parameter {city}.')]


def router_data(dataset_dir, seed=42):
    dataset_dir = Path(dataset_dir)
    math = training_rows(dataset_dir / 'train/gsm8k.jsonl')
    code = training_rows(dataset_dir / 'train/mbpp.jsonl')
    def read(name):
        with (dataset_dir / 'dev' / name).open(encoding='utf-8') as stream:
            return [json.loads(line) for line in stream if line.strip()]
    math_dev, code_dev = read('gsm8k.jsonl'), read('humaneval.jsonl')
    if len(math_dev) != 24 or len(code_dev) != 24:
        raise ValueError('Router calibration expects the fixed 24-row dev slices')
    train_ids = {row['id'] for row in math + code}
    if train_ids.intersection(row['id'] for row in math_dev + code_dev):
        raise ValueError('Router train and dev ids overlap')
    for row in math_dev + code_dev:
        source = row.get('source', {})
        if source.get('split') not in ('train', 'dev') or source.get('dataset') in ('google/IFEval', 'openai/openai_humaneval'):
            raise ValueError('Router development data cannot use evaluation splits')
    rng = random.Random(seed)
    seeds = {
        0: DOMAIN_SEEDS[0] + DOMAIN_SEEDS[3] + FORMAT_SEEDS + GENERAL_TRAIN,
        1: DOMAIN_SEEDS[1] + [row['prompt'] for row in rng.sample(math, 128)],
        2: DOMAIN_SEEDS[2] + CODE_SEEDS + [row['prompt'] for row in rng.sample(code, 128)],
    }
    calibration = [(row['prompt'], 1) for row in math_dev] + [(row['prompt'], 2) for row in code_dev]
    calibration += [(text, 0) for text in GENERAL_CALIBRATION + GENERAL_HELD_OUT + JSON_CALIBRATION + JSON_HELD_OUT]
    with (dataset_dir / 'router_dev/mbpp.jsonl').open(encoding='utf-8') as stream:
        code_validation = [json.loads(line) for line in stream if line.strip()]
    if any(row.get('source', {}).get('split') != 'validation' or
           row.get('source', {}).get('dataset') != 'google-research-datasets/mbpp' for row in code_validation):
        raise ValueError('Fresh coding holdout requires official MBPP validation provenance')
    def select_dev_batch(batch_seed, general_json):
        used = {text for text, _ in calibration} | {text for texts in seeds.values() for text in texts}
        rng = random.Random(batch_seed)
        selected = [(row['prompt'], 1) for row in rng.sample([row for row in math if row['prompt'] not in used], 32)]
        selected += [(row['prompt'], 2) for row in rng.sample([row for row in code_validation if row['prompt'] not in used], 24)]
        return selected + [(text, 0) for text in general_json]

    # All previously observed diagnostic batches are calibration data.
    for batch_seed, general_json in ((84, FRESH_GENERAL + FRESH_JSON), (126, FINAL_GENERAL + FINAL_JSON)):
        calibration += select_dev_batch(batch_seed, general_json)
    held_out = select_dev_batch(168, NEW_GENERAL + NEW_JSON)
    groups = [{text for texts in seeds.values() for text in texts},
              {text for text, _ in calibration}, {text for text, _ in held_out}]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError('Router prototypes, calibration and held-out prompts overlap')
    return seeds, calibration, held_out


def calibrate(engine, seeds, calibration, held_out):
    labels = {0: 'base_general_json_tools', 1: 'math', 2: 'code'}
    engine.register_intents([dict(label=labels[ring], ring_id=ring, seed_texts=texts) for ring, texts in seeds.items()])
    candidates = []
    for similarity in (.1, .3, .5, .7):
        for margin in (.01, .03, .05, .1):
            engine.config.min_similarity, engine.config.min_margin = similarity, margin
            result = evaluate_router_confusion(engine, calibration)
            candidates.append(dict(min_similarity=similarity, min_margin=margin, accuracy=result['accuracy']))
    # First maximum in this declared grid; held-out results never select parameters.
    selected = max(candidates, key=lambda row: row['accuracy'])
    engine.config.min_similarity = selected['min_similarity']
    engine.config.min_margin = selected['min_margin']
    result = evaluate_router_confusion(engine, held_out)
    result['confusion'] = {str(expected): {str(actual): result['confusion'].get(str(expected), {}).get(str(actual), 0)
                                         for actual in (0, 1, 2)} for expected in (0, 1, 2)}
    result['base_ring_rate'] = sum(row['predicted'] == 0 for row in result['cases']) / len(result['cases'])
    base_rows = [row for row in result['cases'] if row['expected'] == 0]
    result['general_json_base_accuracy'] = sum(row['predicted'] == 0 for row in base_rows) / len(base_rows)
    return dict(grid=candidates, selected=selected, held_out=result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-model', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--dataset-dir', type=Path, default=ROOT / 'local_datasets')
    parser.add_argument('--report', type=Path, default=ROOT / 'benchmarks/public_router_report.json')
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    document = read_checkpoint(args.checkpoint)
    engine = engine_for_layout(document['state']['layout'])
    engine.load_checkpoint(args.checkpoint)
    root, mapping = tensor_map(args.base_model)
    weight = read_tensor(root, mapping, 'model.embed_tokens.weight')
    engine.model.set_input_embeddings(torch.nn.Embedding.from_pretrained(weight, freeze=True))
    engine.tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    seeds, calibration, held_out = router_data(args.dataset_dir)
    report = calibrate(engine, seeds, calibration, held_out)
    report.update(seed=42, prototype_counts={ring: len(texts) for ring, texts in seeds.items()},
        prototype_sha256=hashlib.sha256(json.dumps(seeds, sort_keys=True).encode()).hexdigest(),
        input_checkpoint_sha256=document['sha256'], calibration_size=len(calibration),
        routing_policy=dict(math=1, code=2, general=0, json_tools=0),
        memory_scope='Only CPU embedding rows and CPU slab pages; no CUDA model or tensors are constructed.',
        held_out_seed=168,
        limitations=['Calibration coding dev contains synthetic offset functions; no HumanEval prompts were used.',
                    'Fresh held-out dev is 32 GSM8K train rows excluding prototypes, 24 MBPP validation rows, 16 general and 16 JSON/tool prompts.',
                    'Earlier diagnostic dev prompts were promoted into calibration before freezing the fresh seed-168 holdout.',
                    'Router holdout is separate from router prototypes and calibration; some GSM8K train rows may have been seen by the specialist adapter.'])
    report['dataset_manifest_sha256'] = hashlib.sha256((args.dataset_dir / 'manifest.json').read_bytes()).hexdigest()
    for row in report['held_out']['cases']:
        row['prompt_sha256'] = hashlib.sha256(row.pop('text').encode()).hexdigest()
    report['status'] = 'PASS' if report['held_out']['accuracy'] >= .95 and report['held_out']['general_json_base_accuracy'] == 1 else 'FAIL'
    if report['status'] == 'PASS':
        report['output_checkpoint_sha256'] = engine.save_checkpoint(args.checkpoint)['sha256']
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(report['status'], report['selected'], report['held_out']['confusion'], flush=True)
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
