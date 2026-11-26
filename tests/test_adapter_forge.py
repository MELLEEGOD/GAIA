"""Offline PEFT/SVD conversion, corrupt input rejection and checkpoint decode parity."""

import gc
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file

from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest
from moe2council import adapter_forge as forge, checkpoints
from tests.test_live_lora_and_nrem import tiny_qwen


class ForgeTest(unittest.TestCase):
    device, backend = "cpu", "torch"

    def setUp(self):
        torch.set_num_threads(1)
        self.temp = TemporaryDirectory(dir=Path(__file__).parent, prefix="tmp_forge_")
        self.root = Path(self.temp.name)
        self.base = self.root / "base"
        self.model = tiny_qwen()
        self.model.save_pretrained(self.base)
        self.engines = []

    def tearDown(self):
        for engine in self.engines:
            for sid in tuple(engine._sessions):
                engine.close_session(sid)
            for ring in tuple(engine._ring_pages):
                engine.evict_ring(ring)
        self.engines.clear()
        self.temp.cleanup()
        gc.collect()

    def peft(self, source_rank=4, binary=False):
        source = self.root / "peft"
        source.mkdir(exist_ok=True)
        (source / "adapter_config.json").write_text(json.dumps(dict(
            peft_type="LORA", r=source_rank, lora_alpha=2 * source_rank, target_modules=["down_proj"])))
        tensors = {}
        for layer in range(len(self.model.model.layers)):
            key = f"base_model.model.model.layers.{layer}.mlp.down_proj"
            tensors[key + ".lora_A.weight"] = torch.arange(source_rank * 32).float().view(source_rank, 32) / 512
            tensors[key + ".lora_B.weight"] = torch.arange(source_rank * 16).float().view(16, source_rank) / 512
        if binary:
            torch.save(tensors, source / "adapter_model.bin")
        else:
            save_file(tensors, source / "adapter_model.safetensors")
        return source, tensors

    def engine(self, rank=4):
        engine = CouncilEngine(deepcopy(self.model).to(self.device), config=CouncilEngineConfig(device=self.device,
            backend=self.backend, rank=rank, regions=1, capacity=32,
            target_layers=tuple(range(len(self.model.model.layers))), trigger_mode="always"))
        self.engines.append(engine)
        return engine

    def test_peft_scaling_and_bin_are_equivalent(self):
        for binary in (False, True):
            source, tensors = self.peft(binary=binary)
            if binary:
                (source / "adapter_model.safetensors").unlink()
            output = self.root / "bundle.json"
            forge.import_peft(source, self.base, output, rank=4)
            engine = forge.engine_for_layout(checkpoints.read_checkpoint(output)["state"]["layout"])
            engine.load_checkpoint(output)
            from moe2council.nrem_updates import factors
            for layer, row in enumerate(factors(engine._ring_pages[0], engine._adapter_layouts, 4)):
                key = f"base_model.model.model.layers.{layer}.mlp.down_proj"
                expected = tensors[key + ".lora_B.weight"] * 2 @ tensors[key + ".lora_A.weight"]
                torch.testing.assert_close(row['b'].float() @ row['a'].float(), expected, rtol=0, atol=0)

    def test_projection_up_and_down_matches_optimal_svd_bound(self):
        torch.manual_seed(17)
        a, b = torch.randn(8, 32), torch.randn(16, 8)
        dense = b @ a * .25
        singular = torch.linalg.svdvals(dense)
        for rank in forge.RANKS:
            actual_a, actual_b = forge.project_factors(a, b, rank, .25)
            error = (actual_b.float() @ actual_a.float() - dense).norm()
            optimum = singular[rank:].square().sum().sqrt()
            self.assertLessEqual(float(error), float(optimum) + float(dense.norm()) * .001)
            second = forge.project_factors(a, b, rank, .25)
            self.assertTrue(torch.equal(actual_a, second[0]))
            self.assertTrue(torch.equal(actual_b, second[1]))

    def test_extract_layer_streaming_reconstruction_and_architecture_rejection(self):
        specialist = self.root / "specialist"
        model = tiny_qwen()
        with torch.no_grad():
            for layer in model.model.layers:
                layer.mlp.down_proj.weight.add_(torch.outer(torch.arange(16), torch.arange(32)) / 8192)
        model.save_pretrained(specialist)
        output = self.root / "svd.json"
        result = forge.extract_svd(self.base, specialist, output, rank=4)
        self.assertEqual([row['layer'] for row in result['reconstruction']], [0, 1])
        self.assertLess(max(row['relative_frobenius_error'] for row in result['reconstruction']), .002)
        config = json.loads((specialist / "config.json").read_text())
        config['hidden_size'] = 32
        (specialist / "config.json").write_text(json.dumps(config))
        before = output.read_bytes()
        with self.assertRaisesRegex(ValueError, "architectures"):
            forge.extract_svd(self.base, specialist, output)
        self.assertEqual(output.read_bytes(), before)

    def test_pack_load_decode_exact_and_no_gpu_drift(self):
        for rank in (4, 16):
            with self.subTest(rank=rank):
                self.check_pack_decode(rank)

    def test_full_depth_rank_sixteen_pack_decode(self):
        from tests.test_adapter_bundles import full_depth_qwen
        self.model = full_depth_qwen()
        self.model.save_pretrained(self.base)
        self.check_pack_decode(16)

    def check_pack_decode(self, rank):
        source, _ = self.peft()
        bundle, council = self.root / "adapter.json", self.root / "council.json"
        forge.import_peft(source, self.base, bundle, rank=rank)
        forge.pack_council({1: bundle}, council, intents=[dict(label="domain", ring_id=1, embedding=[1., 0.])])
        engine = self.engine(rank)
        # Load the single bundle into ring 0 for a mathematically independent reference.
        engine.load_checkpoint(bundle)
        engine.register_intent("domain", 0, [1., 0.])

        def decode(engine):
            result = engine.generate(GenerationRequest(input_ids=torch.tensor([[1, 3]]), max_new_tokens=3,
                                                       intent_label="domain", session_id="forge"))
            with engine.compute_stream_context():
                logits = engine._sessions['forge']['kernel'].last_decode_logits.cpu().clone()
            engine.close_session("forge")
            return result.tokens, logits

        expected = decode(engine)
        engine.load_checkpoint(council)
        actual = decode(engine)
        self.assertEqual(expected[0], actual[0])
        torch.testing.assert_close(expected[1], actual[1], rtol=0, atol=0)
        if self.device == "cuda":
            from benchmarks.benchmark_streaming_sessions import memory, drift
            for _ in range(2):
                engine.load_checkpoint(council)
                decode(engine)
            gc.collect()
            before = memory()
            engine.load_checkpoint(council)
            decode(engine)
            self.assertEqual(drift(before, memory()), dict(allocated=0, reserved=0, device_used=0))
        for ring in tuple(engine._ring_pages):
            engine.evict_ring(ring)
        self.engines.remove(engine)
        del engine
        gc.collect()

    def test_corruption_invalid_peft_and_incompatible_bundles_preserve_output(self):
        source, tensors = self.peft()
        output = self.root / "adapter.json"
        forge.import_peft(source, self.base, output, rank=4)
        before = output.read_bytes()
        tensors[next(iter(tensors))][0, 0] = float('nan')
        save_file(tensors, source / "adapter_model.safetensors")
        with self.assertRaises(ValueError):
            forge.import_peft(source, self.base, output)
        self.assertEqual(output.read_bytes(), before)
        corrupt = self.root / "corrupt.json"
        corrupt.write_bytes(before.replace(b'float16-le', b'float32-le'))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            forge.pack_council({1: corrupt}, output)
        self.assertEqual(output.read_bytes(), before)
        with self.assertRaises(ValueError):
            forge.pack_council({1: output}, self.root / "bad.json", intents=[dict(label='bad', ring_id=9, embedding=[1.])])

    def test_shards_path_validation_and_missing_tensor(self):
        root = self.root / 'sharded'
        root.mkdir()
        self.model.config.save_pretrained(root)
        tensors = {key: value for key, value in self.model.state_dict().items() if 'down_proj.weight' in key}
        mapping = {}
        for number, (key, value) in enumerate(tensors.items()):
            filename = f'part-{number}.safetensors'
            save_file({key: value}, root / filename)
            mapping[key] = filename
        index = root / 'model.safetensors.index.json'
        index.write_text(json.dumps(dict(weight_map=mapping)))
        result = forge.extract_svd(root, root, self.root / 'zero.json', rank=16)
        self.assertTrue(all(row['relative_frobenius_error'] == 0 for row in result['reconstruction']))
        mapping[next(iter(mapping))] = '../outside.safetensors'
        index.write_text(json.dumps(dict(weight_map=mapping)))
        with self.assertRaises(ValueError):
            forge.tensor_map(root)

    def test_aligned_training_freezes_base_and_exports_nonzero_all_layer_factors(self):
        data = self.root / 'train.jsonl'
        data.write_text(json.dumps(dict(prompt='Add', answer='Two',
            source=dict(dataset='openai/gsm8k', split='train'))), encoding='utf-8')
        model = deepcopy(self.model).float()
        original = {key: tensor.clone() for key, tensor in model.state_dict().items()}
        tokenizer = SimpleNamespace(eos_token_id=1,
            apply_chat_template=lambda *a, **k: [1, 3], encode=lambda *a, **k: [4, 5])
        output = self.root / 'aligned.ckpt'
        with patch.object(forge.AutoModelForCausalLM, 'from_pretrained', return_value=model), \
             patch.object(forge.AutoTokenizer, 'from_pretrained', return_value=tokenizer):
            result = forge.train_lora(self.base, data, output, rank=4, device='cpu', max_steps=2, max_seconds=60)
        self.assertEqual(result['training']['steps'], 2)
        self.assertEqual(result['training']['layers'], 2)
        self.assertIsNone(result['training']['memory'])
        for key, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(original[key], tensor), key)
        engine = forge.engine_for_layout(checkpoints.read_checkpoint(output)['state']['layout'])
        self.engines.append(engine)
        engine.load_checkpoint(output)
        from moe2council.nrem_updates import factors
        for row in factors(engine._ring_pages[0], engine._adapter_layouts, 4):
            self.assertGreater(float(row['b'].abs().sum()), 0.)

    def test_training_refuses_eval_sources_before_model_loading(self):
        data = self.root / 'rejected.jsonl'
        with patch.object(forge.AutoModelForCausalLM, 'from_pretrained', side_effect=AssertionError('No model load')):
            for dataset, split in [('openai/gsm8k', 'test'), ('google/IFEval', 'train'),
                                   ('openai/openai_humaneval', 'train'), ('openai/gsm8k', 'dev')]:
                data.write_text(json.dumps(dict(prompt='x', answer='y', source=dict(dataset=dataset, split=split))))
                with self.assertRaisesRegex(ValueError, 'train rows'):
                    forge.train_lora(self.base, data, self.root / 'bad.ckpt', device='cpu')

    def test_training_skips_overflow_instead_of_updating_parameters(self):
        data = self.root / 'train.jsonl'
        data.write_text(json.dumps(dict(prompt='Add', answer='Two',
            source=dict(dataset='openai/gsm8k', split='train'))), encoding='utf-8')
        tokenizer = SimpleNamespace(eos_token_id=1,
            apply_chat_template=lambda *a, **k: [1, 3], encode=lambda *a, **k: [4, 5])
        scaler = SimpleNamespace(scale=lambda loss: loss, unscale_=lambda optimizer: None,
            is_enabled=lambda: True, get_scale=lambda: 65536., update=Mock(),
            step=Mock(side_effect=lambda optimizer: optimizer.step()))
        with patch.object(forge.AutoModelForCausalLM, 'from_pretrained', return_value=deepcopy(self.model).float()), \
             patch.object(forge.AutoTokenizer, 'from_pretrained', return_value=tokenizer), \
             patch('torch.cuda.amp.GradScaler', return_value=scaler), \
             patch('torch.nn.utils.clip_grad_norm_', side_effect=[torch.tensor(float('inf')), torch.tensor(1.)]):
            result = forge.train_lora(self.base, data, self.root / 'overflow.ckpt', rank=4,
                                      device='cpu', max_steps=2, max_seconds=60)
        self.assertEqual(result['training']['attempted_steps'], 2)
        self.assertEqual(result['training']['overflow_skips'], 1)
        self.assertEqual(result['training']['steps'], 1)
        self.assertEqual(scaler.step.call_count, 1)
        self.assertEqual(scaler.update.call_count, 2)


@unittest.skipUnless(torch.cuda.is_available() and os.getenv('MOE2COUNCIL_TEST_NATIVE') == '1', 'Native CUDA opt-in')
class NativeForgeTest(ForgeTest):
    device, backend = "cuda", "native"


if __name__ == "__main__":
    unittest.main()
