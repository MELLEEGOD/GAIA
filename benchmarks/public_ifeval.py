"""Use Google's pinned strict IFEval evaluator; never approximate unknown rules."""

import importlib
import os
from pathlib import Path
import sys

from benchmarks.prepare_public_datasets import IFEVAL_REVISION


def strict_checks(text, case):
    if case.get('verifier_revision', IFEVAL_REVISION) != IFEVAL_REVISION:
        raise ValueError('IFEval verifier revision does not match the prepared data')
    root = Path(os.environ.get('GAIA_IFEVAL_RUNTIME',
                Path(__file__).resolve().parents[1] / 'local_datasets' / 'ifeval_runtime')).resolve()
    if not (root / 'instruction_following_eval' / 'evaluation_lib.py').is_file():
        raise RuntimeError('Prepare the official IFEval runtime before scoring public IFEval data')
    sys.path.insert(0, str(root)) if str(root) not in sys.path else None
    try:
        import nltk
        from langdetect import DetectorFactory
        DetectorFactory.seed = 0
        nltk_dir = str(root / 'nltk_data')
        if nltk_dir not in nltk.data.path:
            nltk.data.path.insert(0, nltk_dir)
        lib = importlib.import_module('instruction_following_eval.evaluation_lib')
    except ImportError as error:
        raise RuntimeError('Install the optional public-eval dependencies before scoring IFEval') from error
    ids, args = case['instruction_id_list'], case['kwargs']
    if not ids or len(ids) != len(args):
        raise ValueError('IFEval instruction ids and kwargs must be nonempty and aligned')
    example = lib.InputExample(key=case.get('key', 0), prompt=case['prompt'],
        instruction_id_list=ids, kwargs=[{k: v for k, v in row.items() if v is not None} for row in args])
    return lib.test_instruction_following_strict(example, {case['prompt']: text}).follow_instruction_list
