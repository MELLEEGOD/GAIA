"""Sampling stays outside capture; text stops are withheld across arbitrary chunks."""

import gc
import os
import subprocess
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from examples.serve_council import MockTokenizer, make_tiny_qwen
from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest
from moe2council.generation_kernel import greedy_generate
from moe2council.sampling import SamplingConfig, StopBuffer, TokenSampler


class SamplingTest(unittest.TestCase):
    def test_mock_tokenization_is_stable_across_process_hash_seeds(self):
        command = [sys.executable, "-c", "from examples.serve_council import MockTokenizer; print(MockTokenizer().encode('same plain text across restarted mock servers').tolist())"]
        results = [subprocess.run(command, env=dict(os.environ, PYTHONHASHSEED=seed), check=True,
                                  capture_output=True, text=True, timeout=90).stdout for seed in ("1", "2")]
        self.assertEqual(results[0], results[1])

    def test_validation_rejects_nonfinite_types_and_ranges(self):
        for values in (dict(temperature=-1), dict(temperature=True), dict(top_p=0), dict(top_p=1.1),
                       dict(top_k=True), dict(top_k=-1), dict(seed=2**63), dict(seed=1.2),
                       dict(repetition_penalty=0), dict(temperature=float("nan"))):
            with self.subTest(values=values), self.assertRaises(ValueError):
                SamplingConfig(**values)

    def test_sampler_filters_penalty_seed_and_has_no_host_reads(self):
        logits = torch.tensor([[3., 2., -1., 0.]])
        ids = torch.tensor([[0]])
        sampler = TokenSampler(SamplingConfig(repetition_penalty=4), ids, 4)
        self.assertEqual(sampler(logits).item(), 1)
        for values in (dict(top_k=1), dict(top_p=.01), dict(temperature=1e-300)):
            sampler = TokenSampler(SamplingConfig(**dict(dict(temperature=.7, seed=12), **values)), ids, 4)
            self.assertEqual(sampler(logits).item(), 0)
        config = SamplingConfig(temperature=.7, top_p=.9, seed=123)
        first, second = (TokenSampler(config, ids, 4) for _ in range(2))
        with patch.object(torch.Tensor, "item", side_effect=AssertionError("host scalar read")), \
                patch.object(torch.Tensor, "tolist", side_effect=AssertionError("host tensor read")):
            left = torch.stack([first(logits) for _ in range(30)])
            right = torch.stack([second(logits) for _ in range(30)])
        torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_holdback_handles_every_split_overlapping_stops_and_unicode(self):
        text = "hello αβSTOP ignored"
        for left in range(len(text) + 1):
            for right in range(left, len(text) + 1):
                buffer = StopBuffer(("αβSTOP", "STOP"))
                emitted = ""
                for chunk in (text[:left], text[left:right], text[right:]):
                    emitted += buffer.feed(chunk)
                    self.assertTrue("hello ".startswith(emitted))
                self.assertEqual(emitted + buffer.finish(), "hello ")
                self.assertTrue(buffer.stopped)
        buffer = StopBuffer(("abc",))
        self.assertEqual(buffer.feed("plain ab"), "plain ")
        self.assertEqual(buffer.finish(), "ab")

    def test_bias_frequency_presence_and_logprobs_match_effective_scores(self):
        from moe2council.structured_output import TokenVocabulary
        from tests.test_structured_output import ByteTokenizer
        config = SamplingConfig(logit_bias={'1': 2.}, frequency_penalty=.5, presence_penalty=.25,
                                logprobs=True, top_logprobs=20)
        records = []
        sampler = TokenSampler(config, torch.tensor([[0, 0, 1]]), 4,
                               vocabulary=TokenVocabulary(ByteTokenizer(), 4), records=records)
        logits = torch.tensor([[3., 2., 1., 0.]])
        token = sampler(logits)
        self.assertEqual(token.item(), 1)
        sampler.finish_step(1)
        expected = torch.tensor([[1.75, 3.25, 1., 0.]]).log_softmax(-1)[0, 1].item()
        self.assertAlmostEqual(records[0]['logprob'], expected, places=6)
        self.assertEqual(records[0]['bytes'], [1])
        self.assertEqual(len(records[0]['top_logprobs']), 4)
        self.assertEqual(sampler.counts.tolist(), [[2., 2., 0., 0.]])
        for values in (dict(logit_bias={'1': 101}), dict(logit_bias={True: 1}),
                       dict(logit_bias={'1': 1, '01': 2}), dict(logit_bias={'-1': 0}),
                       dict(frequency_penalty=float('nan')), dict(presence_penalty=2.1),
                       dict(logprobs=1), dict(top_logprobs=21), dict(top_logprobs=1)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                SamplingConfig(**values)
        with self.assertRaisesRegex(ValueError, 'vocabulary'):
            TokenSampler(SamplingConfig(logit_bias={'4': 1}), torch.tensor([[0]]), 4)

    @torch.inference_mode()
    def test_cpu_batch_stream_seed_greedy_stop_and_eos_last_token(self):
        torch.set_num_threads(1)
        model, tokenizer = make_tiny_qwen("cpu"), MockTokenizer()
        engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(capacity=64, regions=1, device="cpu", backend="torch"))
        ids = torch.tensor([[2, 3]])
        try:
            expected = greedy_generate(model, ids, max_new_tokens=8)
            actual = engine.generate(GenerationRequest(input_ids=ids, max_new_tokens=8, session_id="greedy"))
            self.assertEqual(actual.tokens, expected)
            engine.close_session("greedy")
            params = dict(input_ids=ids, max_new_tokens=12, temperature=.7, top_p=.9, top_k=10, repetition_penalty=1.1, seed=123)
            result = engine.generate(GenerationRequest(**params, session_id="batch"))
            stream = list(engine.generate_stream(GenerationRequest(**params, session_id="stream")))
            self.assertEqual(result.tokens, stream)
            turn = engine.generate(GenerationRequest(input_ids=ids, max_new_tokens=4, session_id="history"))
            full = torch.tensor([[2, 3] + turn.tokens + [4]])
            second = engine.generate(GenerationRequest(input_ids=torch.tensor([[turn.tokens[-1], 4]]),
                max_new_tokens=3, repetition_penalty=100., session_id="history"))
            reference = engine.generate(GenerationRequest(input_ids=full, max_new_tokens=3,
                repetition_penalty=100., session_id="full-history"))
            self.assertEqual(second.tokens, reference.tokens)
            stop = tokenizer.decode(expected[:3])
            stopped = engine.generate(GenerationRequest(input_ids=ids, max_new_tokens=8, stop=[stop], session_id="stop"))
            self.assertEqual(stopped.finish_reason, "stop")
            self.assertEqual(stopped.text, "")
            self.assertLessEqual(len(stopped.tokens), 3)
            request = GenerationRequest(input_ids=ids, max_new_tokens=1, eos_token_ids=[expected[0]], session_id="eos")
            self.assertEqual(list(engine.generate_stream(request)), [expected[0]])
            self.assertEqual(request.finish_reason, "stop")
        finally:
            for session in tuple(engine._sessions):
                engine.close_session(session)
            for ring in tuple(engine._ring_pages):
                engine.evict_ring(ring)


@unittest.skipUnless(torch.cuda.is_available() and os.getenv("MOE2COUNCIL_TEST_NATIVE") == "1", "Native CUDA opt-in")
class NativeSamplingTest(unittest.TestCase):
    @torch.inference_mode()
    def check_model(self, model, tokenizer):
        from benchmarks.benchmark_streaming_sessions import memory, drift
        engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(capacity=128, regions=1, device="cuda", backend="native"))
        self.assertEqual(engine.backend, "native")
        ids = torch.tensor([[2, 3]], device="cuda")
        params = dict(input_ids=ids, max_new_tokens=16, temperature=.7, top_p=.9, top_k=40, repetition_penalty=1.1, seed=42)

        def cycle():
            try:
                reference = greedy_generate(model, ids, max_new_tokens=8)
                greedy = engine.generate(GenerationRequest(input_ids=ids, max_new_tokens=8, session_id="greedy-check"))
                self.assertEqual(greedy.tokens, reference)
                first = engine.generate(GenerationRequest(**params, session_id="seed-a"))
                second = list(engine.generate_stream(GenerationRequest(**params, session_id="seed-b")))
                self.assertEqual(first.tokens, second)
                kernel = engine._sessions["seed-b"]["kernel"]
                graphs = [id(graph) for graph, _ in kernel.decode_graphs]
                greedy = engine.generate(GenerationRequest(input_ids=ids, max_new_tokens=4, session_id="seed-a"))
                self.assertEqual(graphs, [id(graph) for graph, _ in kernel.decode_graphs])
                prefix = tokenizer.decode(first.tokens[:4], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                stopped = engine.generate(GenerationRequest(**params, stop=[prefix], session_id="stopped"))
                self.assertEqual(stopped.text, "")
                self.assertEqual(stopped.finish_reason, "stop")
                self.assertLessEqual(len(stopped.tokens), 4)
                return first.tokens
            finally:
                for name in tuple(engine._sessions):
                    engine.close_session(name)

        try:
            expected = cycle()
            # Warm both default-stream reference and compute-stream allocator reuse.
            self.assertEqual(cycle(), expected)
            torch.cuda.synchronize()
            before = memory()
            for _ in range(2):
                self.assertEqual(cycle(), expected)
                self.assertEqual(drift(before, memory()), dict(allocated=0, reserved=0, device_used=0))
        finally:
            for name in tuple(engine._sessions):
                engine.close_session(name)
            for ring in tuple(engine._ring_pages):
                engine.evict_ring(ring)
            del engine
            gc.collect()

    def test_tiny_sampling_graphs_and_zero_drift(self):
        self.check_model(make_tiny_qwen("cuda"), MockTokenizer())

    @unittest.skipUnless(os.getenv("MOE2COUNCIL_TEST_REAL_WEIGHTS") == "1", "Cached real-weight opt-in")
    def test_real_sampling_graphs_and_zero_drift(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        cache = Path(__file__).resolve().parents[1] / ".model-cache/hub"
        model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir=cache, local_files_only=True,
            torch_dtype=torch.float16, device_map="cuda", attn_implementation="sdpa").eval()
        self.check_model(model, tokenizer)


if __name__ == "__main__":
    unittest.main()
