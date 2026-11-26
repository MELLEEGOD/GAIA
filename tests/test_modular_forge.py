"""Offline forge CLI, residual training, joint gate calibration and leakage guards."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import subprocess

import torch

from moe2council import adapter_forge as forge
from moe2council.expert_sheet import ExpertSheet
from tests.test_live_lora_and_nrem import tiny_qwen


class ModularForgeTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.model = tiny_qwen().float()
        self.base = self.root / 'base'
        self.model.config.save_pretrained(self.base)
        self.data = self.root / 'train.jsonl'
        self.data.write_text(json.dumps(dict(prompt='Add', answer='Two', source=dict(dataset='openai/gsm8k', split='train'))))
        self.tokenizer = SimpleNamespace(eos_token_id=1, apply_chat_template=lambda *a, **k: [1, 3], encode=lambda *a, **k: [4, 5])

    def tearDown(self):
        self.temp.cleanup()

    def test_cli_init_pack_and_parity(self):
        first, packed = self.root / 'first.sheet', self.root / 'packed.sheet'
        forge.main(['init-sheet', '--base-model', str(self.base), '--output', str(first), '--experts', '2', '--intermediate-size', '8'])
        forge.main(['pack-sheet', '--sources', str(first), str(first), '--output', str(packed), '--layout', 'layer_major'])
        sheet = ExpertSheet.load(packed, pin_memory=False)
        self.assertEqual(sheet.spec.experts, 4)
        self.assertEqual(sheet.spec.layout, 'layer_major')
        module = forge.TrainableModularFFN(self.model.model.layers[0].mlp, 16, 8)
        x = torch.randn(1, 2, 16)
        self.assertTrue(torch.equal(module(x), module.anchor(x)))

    def test_cli_process_deadline_includes_loading(self):
        with patch.object(forge.subprocess, 'run', side_effect=subprocess.TimeoutExpired('train', .1)) as run:
            with self.assertRaises(SystemExit) as error:
                forge.main(['train-modular-expert', '--base-model', str(self.base), '--data', str(self.data),
                            '--output', str(self.root / 'deadline.sheet'), '--max-seconds', '.1'])
        self.assertEqual(error.exception.code, 1)
        self.assertEqual(run.call_args.kwargs['timeout'], .1)
        self.assertIn('--_worker', run.call_args.args[0])

    def train(self, output, **kwargs):
        model = deepcopy(self.model)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        with patch.object(forge.AutoModelForCausalLM, 'from_pretrained', return_value=model), \
             patch.object(forge.AutoTokenizer, 'from_pretrained', return_value=self.tokenizer):
            result = forge.train_modular_expert(self.base, self.data, output, intermediate_size=8,
                device='cpu', max_steps=2, max_seconds=60, **kwargs)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)
        return result

    def test_training_freezes_common_and_joint_calibration_freezes_experts(self):
        trained = self.root / 'trained.sheet'
        result = self.train(trained)
        self.assertEqual(result['training']['steps'], 2)
        sheet = ExpertSheet.load(trained, pin_memory=False)
        self.assertGreater(float(sheet.cell(0, 0)['down_proj'].abs().sum()), 0)
        packed, final = self.root / 'packed.sheet', self.root / 'final.sheet'
        forge.pack_sheet([trained, trained], packed)
        result = self.train(final, initial_sheet=packed, gate_only=True)
        self.assertEqual(result['training']['method'], 'gates_only')
        calibrated = ExpertSheet.load(final, pin_memory=False)
        for e in range(2):
            for l in range(2):
                for name in ('gate_proj', 'up_proj', 'down_proj'):
                    self.assertTrue(torch.equal(sheet.cell(0, l)[name], calibrated.cell(e, l)[name]))

    def test_leak_guard_rejects_paths_and_provenance_before_loading(self):
        self.data.write_text(json.dumps(dict(prompt='Math\u2028question', answer='Two',
            source=dict(dataset='openai/gsm8k', split='train')), ensure_ascii=False), encoding='utf-8')
        self.assertEqual(len(forge.modular_training_rows(self.data)), 1)
        for name in ('public_test.jsonl', 'eval.jsonl', 'dev.jsonl'):
            bad = self.root / name
            bad.write_bytes(self.data.read_bytes())
            with self.assertRaises(ValueError):
                forge.modular_training_rows(bad)
        for source in (dict(dataset='gsm8k', split='test'), dict(dataset='teacher', split='train', teacher='x', validated=False)):
            self.data.write_text(json.dumps(dict(prompt='x', answer='y', source=source)))
            with patch.object(forge.AutoModelForCausalLM, 'from_pretrained', side_effect=AssertionError('No load')):
                with self.assertRaises(ValueError):
                    forge.train_modular_expert(self.base, self.data, self.root / 'bad.sheet', device='cpu')


if __name__ == '__main__':
    unittest.main()
