"""Router split isolation and calibration protocol; no model download or CUDA."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks.calibrate_public_router import calibrate, router_data


class PublicRouterTest(unittest.TestCase):
    def test_held_out_results_do_not_choose_parameters(self):
        engine = SimpleNamespace(config=SimpleNamespace(), register_intents=Mock())
        calibration, held_out = [('calibration', 1)], [('held out', 1)]
        def evaluate(engine, examples):
            if examples is calibration:
                good = engine.config.min_similarity == .3 and engine.config.min_margin == .03
                return dict(accuracy=1. if good else .8)
            return dict(total=2, correct=1, accuracy=.5, confusion={'1': {'0': 1}, '0': {'0': 1}},
                cases=[dict(text='held out', expected=1, predicted=0), dict(text='general', expected=0, predicted=0)])
        with patch('benchmarks.calibrate_public_router.evaluate_router_confusion', side_effect=evaluate):
            report = calibrate(engine, {0: ['general'], 1: ['math'], 2: ['code']}, calibration, held_out)
        self.assertEqual(report['selected'], dict(min_similarity=.3, min_margin=.03, accuracy=1.))
        self.assertEqual(report['held_out']['accuracy'], .5)
        self.assertEqual(report['held_out']['confusion']['1'], {'0': 1, '1': 0, '2': 0})
        self.assertEqual(report['held_out']['general_json_base_accuracy'], 1.)

    def test_train_calibration_and_held_out_prompts_are_disjoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            def write(name, rows):
                path = root / name
                path.parent.mkdir(exist_ok=True)
                path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
            train = [dict(id=f'train/{i}', prompt=f'train prompt {i}', answer='answer',
                          source=dict(dataset='openai/gsm8k', split='train')) for i in range(280)]
            math_dev = [dict(id=f'dev/{i}', prompt=f'math dev {i}', source=dict(dataset='openai/gsm8k', split='train')) for i in range(24)]
            code_dev = [dict(id=f'code/{i}', prompt=f'code dev {i}', source=dict(generator='synthetic', split='dev')) for i in range(24)]
            write('train/gsm8k.jsonl', train)
            write('train/mbpp.jsonl', [dict(id=f'mbpp/train/{i}', prompt=f'Python train {i}', answer='pass',
                                         source=dict(dataset='google-research-datasets/mbpp', split='train')) for i in range(128)])
            write('dev/gsm8k.jsonl', math_dev)
            write('dev/humaneval.jsonl', code_dev)
            write('router_dev/mbpp.jsonl', [dict(id=f'mbpp/validation/{i}', prompt=f'Python validation {i}',
                source=dict(dataset='google-research-datasets/mbpp', split='validation')) for i in range(90)])
            seeds, calibration, held_out = router_data(root)
            self.assertEqual(len(seeds[1]), 132)
            self.assertEqual(len(calibration), 256)
            self.assertEqual(len(held_out), 88)
            self.assertFalse({text for text, _ in calibration} & {text for text, _ in held_out})
            math_dev[0]['id'] = train[0]['id']
            write('dev/gsm8k.jsonl', math_dev)
            with self.assertRaisesRegex(ValueError, 'ids overlap'):
                router_data(root)


if __name__ == '__main__':
    unittest.main()
