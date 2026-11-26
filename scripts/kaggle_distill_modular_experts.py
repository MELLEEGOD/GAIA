"""Two-stage offline multi-teacher assimilation for a Kaggle 2x T4 notebook.

Install this repository (`pip install -e .`), attach a local Qwen2.5-1.5B-Instruct
snapshot and validated JSONL teacher traces, then run:

 python scripts/kaggle_distill_modular_experts.py --base-model /kaggle/input/qwen \
   --traces /kaggle/input/traces/math.jsonl /kaggle/input/traces/code.jsonl \
   --mixed-train /kaggle/input/traces/mixed_train.jsonl --output-dir /kaggle/working/gaia

Each trace requires prompt, answer, source.dataset, source.split='train',
source.teacher, source.validated=true. Validate teacher outputs upstream using
domain-specific checks; this script never calls teachers or accepts eval splits.
Stage 1 trains up to six independent anchor residuals on both GPUs in separate
processes. Stage 2 freezes all expert matrices and jointly calibrates every
per-layer token gate on mixed-domain training batches, exporting one .sheet.
All weights are non-standalone; the frozen common model is required for inference.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-model', type=Path, required=True)
    parser.add_argument('--traces', type=Path, nargs='+', required=True)
    parser.add_argument('--mixed-train', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--intermediate-size', type=int, default=256)
    parser.add_argument('--stage1-steps', type=int, default=512)
    parser.add_argument('--stage2-steps', type=int, default=128)
    parser.add_argument('--max-seconds', type=float, default=3600)
    args = parser.parse_args(argv)
    if not 1 <= len(args.traces) <= 6:
        parser.error('Provide one to six teacher trace files')
    import torch
    from moe2council.adapter_forge import modular_training_rows, pack_sheet
    for path in [*args.traces, args.mixed_train]:
        rows = modular_training_rows(path)
        if any(not r['source'].get('teacher') or r['source'].get('validated') is not True for r in rows):
            parser.error('Every teacher trace must be validated and name its teacher')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    gpu_count = min(2, torch.cuda.device_count())
    if not gpu_count:
        parser.error('Kaggle GPU accelerator must be enabled')

    def train(data, output, gpu, steps, extra=()):
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        command = [sys.executable, '-m', 'moe2council.adapter_forge', 'train-modular-expert',
                   '--base-model', str(args.base_model), '--data', str(data), '--output', str(output),
                   '--intermediate-size', str(args.intermediate_size), '--max-steps', str(steps),
                   '--max-seconds', str(args.max_seconds), *extra]
        subprocess.run(command, env=environment, check=True, timeout=args.max_seconds + 30)

    def lane(gpu):
        for index in range(gpu, len(args.traces), gpu_count):
            train(args.traces[index], args.output_dir / f'expert_{index}.sheet', gpu, args.stage1_steps)

    with ThreadPoolExecutor(max_workers=gpu_count) as pool:
        list(pool.map(lane, range(gpu_count)))
    packed = args.output_dir / 'stage1.sheet'
    pack_sheet([args.output_dir / f'expert_{i}.sheet' for i in range(len(args.traces))], packed)
    final = args.output_dir / 'gaia_modular_experts.sheet'
    train(args.mixed_train, final, 0, args.stage2_steps, ('--initial-sheet', str(packed), '--gate-only'))
    print(json.dumps(dict(output=str(final), experts=len(args.traces), stages=2)))


if __name__ == '__main__':
    main()
