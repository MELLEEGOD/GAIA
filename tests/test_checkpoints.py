"""Checkpoint corruption cannot change live state; atomic replacement preserves old files."""

import base64
import gc
import errno
from copy import deepcopy
import json
from http.client import HTTPConnection
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
import tempfile
from threading import Event, Thread
from urllib.parse import urlsplit
import unittest
from unittest.mock import patch

import torch

from core.wake_sleep import NREMKnowledgeSeedingWorker
from examples.serve_council import MockTokenizer, make_tiny_qwen
from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest
from moe2council import checkpoints


def make_engine(rank=4, regions=2, worker=None):
    return CouncilEngine(make_tiny_qwen("cpu"), MockTokenizer(), CouncilEngineConfig(
        capacity=64, regions=regions, device="cpu", backend="torch", rank=rank,
        target_layers=(-2, -1), scaling=.5, trigger_mode="always"), worker=worker)


def patches(engine, scale=1.):
    rank = engine.config.rank
    return [dict(target_layer=layer, target_proj=projection,
                 a=torch.linspace(-.1, .1, rank * row["in_features"]).view(rank, -1) * scale,
                 b=torch.linspace(-.1, .1, rank * row["out_features"]).view(-1, rank), scaling=1.5)
            for (layer, projection), row in engine._adapter_layouts.items()]


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix="tmp_checkpoint_")
        self.root = Path(self.temporary.name).resolve()
        self.engines = []

    def engine(self, *args, **kwargs):
        engine = make_engine(*args, **kwargs)
        self.engines.append(engine)
        return engine

    def tearDown(self):
        for engine in self.engines:
            for session in tuple(engine._sessions):
                engine.close_session(session)
            for ring in tuple(engine._ring_pages):
                engine.evict_ring(ring)
        self.temporary.cleanup()

    def state(self, engine):
        return checkpoints.canonical(checkpoints.snapshot_state(engine))

    def logits(self, engine):
        captured = []
        with engine.model.lm_head.register_forward_hook(lambda module, inputs, output: captured.append(output.detach().clone())):
            result = engine.generate(GenerationRequest(input_ids=torch.tensor([[2, 3]]), max_new_tokens=4, session_id="parity"))
        engine.close_session("parity")
        return result.tokens, captured[-1]

    def test_rank_four_eight_restart_preserves_payload_catalog_versions_and_logits(self):
        for rank in (4, 8, 16):
            with self.subTest(rank=rank):
                engine = self.engine(rank)
                engine.register_intent_text("known", ["tok_1", "tok_2"], ring_id=0)
                engine.patch_bundle(0, patches(engine), version=7, wait=True)
                engine.patch_bundle(1, patches(engine, -1), version=9, wait=True)
                expected = self.logits(engine)
                before = self.state(engine)
                saved = engine.save_checkpoint(f"rank-{rank}.json", directory=self.root)
                self.assertEqual(saved["path"], f"rank-{rank}.json")
                fresh = self.engine(rank)
                loaded = fresh.load_checkpoint(f"rank-{rank}.json", directory=self.root)
                self.assertEqual(loaded["sha256"], saved["sha256"])
                self.assertEqual(self.state(fresh), before)
                actual = self.logits(fresh)
                self.assertEqual(actual[0], expected[0])
                torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
                fresh.patch_bundle(0, patches(fresh), wait=True)
                self.assertEqual(fresh.get_marker(0, target_layer=-2), 8)

    def test_individual_bundle_preserves_neighbors_and_catalog(self):
        engine = self.engine()
        engine.register_intent_text("one", "tok_1", ring_id=0)
        engine.patch_bundle(1, patches(engine), version=7, wait=True)
        engine.save_checkpoint("one.json", ring_id=1, directory=self.root)
        engine.patch_bundle(0, patches(engine, 2), version=11, wait=True)
        neighbor, catalog = engine._ring_pages[0].clone(), engine.list_intents()
        engine.patch_bundle(1, patches(engine, -1), version=12, wait=True)
        engine.load_checkpoint("one.json", directory=self.root)
        self.assertEqual(engine.get_marker(1, target_layer=-1), 7)
        torch.testing.assert_close(engine._ring_pages[0], neighbor, rtol=0, atol=0)
        self.assertEqual(engine.list_intents(), catalog)

    def test_corrupted_files_are_rejected_before_any_live_mutation(self):
        engine = self.engine()
        engine.register_intent_text("known", "tok_1", ring_id=0)
        engine.patch_bundle(0, patches(engine), version=7, wait=True)
        engine.save_checkpoint("good.json", directory=self.root)
        original = checkpoints.read_checkpoint(self.root / "good.json")
        before, epoch = self.state(engine), engine._publication_epoch
        mutations = [lambda value: value["layout"].update(rank=8),
                     lambda value: value["layout"]["adapters"][0].update(layer=100),
                     lambda value: value["rings"][0].update(payload="AAAA"),
                     lambda value: value["rings"][0].update(ring_id=-1),
                     lambda value: value["rings"][0]["versions"].__setitem__(0, 3),
                     lambda value: value["rings"].append(deepcopy(value["rings"][0])),
                     lambda value: value["prototypes"][0].update(embedding=[1., 2.]),
                     lambda value: value["labels"][0].update(ring_id=10),
                     lambda value: value["routing"].update(next_ring_id=0)]

        def nan_payload(state):
            raw = bytearray(base64.b64decode(state["rings"][0]["payload"]))
            raw[:2] = b"\x00\x7c"  # FP16 infinity, with a newly valid checksum below.
            state["rings"][0]["payload"] = base64.b64encode(raw).decode("ascii")

        for mutate in mutations + [nan_payload]:
            changed = deepcopy(original["state"])
            mutate(changed)
            checkpoints.write_checkpoint(self.root / "bad.json", changed)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                engine.load_checkpoint("bad.json", directory=self.root)
            self.assertEqual(self.state(engine), before)
            self.assertEqual(engine._publication_epoch, epoch)
        for data in (b"truncated", b'{"version":1,"version":1}',
                     checkpoints.canonical(dict(original, version=2)),
                     checkpoints.canonical(dict(original, sha256="0" * 64))):
            (self.root / "bad.json").write_bytes(data)
            with self.assertRaises(ValueError):
                engine.load_checkpoint("bad.json", directory=self.root)
            self.assertEqual(self.state(engine), before)
            self.assertEqual(engine._publication_epoch, epoch)
        view = engine._ring_pages[0]
        try:
            engine._ring_pages[0] = view[:engine._total_adapter_numel - 1]
            with self.assertRaisesRegex(ValueError, "slab"):
                engine.load_checkpoint("good.json", directory=self.root)
        finally:
            engine._ring_pages[0] = view
        self.assertEqual(self.state(engine), before)

    def test_failed_replacement_keeps_original_and_removes_temporary(self):
        destination = self.root / "state.json"
        destination.write_bytes(b"original")
        with patch.object(checkpoints.os, "replace", side_effect=OSError("injected disk failure")):
            with self.assertRaises(OSError):
                checkpoints.write_checkpoint(destination, {})
        self.assertEqual(destination.read_bytes(), b"original")
        self.assertEqual(list(self.root.iterdir()), [destination])

    def test_size_limit_and_symlink_cannot_escape_checkpoint_sandbox(self):
        engine = self.engine()
        engine.save_checkpoint("state.json", directory=self.root)
        before = self.state(engine)
        with patch.object(checkpoints, "MAX_FILE_BYTES", 8), self.assertRaises(ValueError):
            engine.load_checkpoint("state.json", directory=self.root)
        self.assertEqual(self.state(engine), before)
        with tempfile.TemporaryDirectory(dir=self.root.parent, prefix="tmp_checkpoint_outside_") as outside:
            try:
                (self.root / "link").symlink_to(outside, target_is_directory=True)
            except OSError as error:
                if error.errno in (errno.EPERM, errno.EACCES) or getattr(error, "winerror", None) == 1314:
                    self.skipTest("Host does not permit creating test symlinks")
                raise
            with self.assertRaises(ValueError):
                engine.save_checkpoint("link/escape.json", directory=self.root)
            self.assertFalse((Path(outside) / "escape.json").exists())

    def test_publication_failure_rolls_back_all_rings(self):
        engine = self.engine()
        engine.patch_bundle(0, patches(engine), version=7, wait=True)
        engine.save_checkpoint("state.json", directory=self.root)
        engine.patch_bundle(0, patches(engine, 2), version=8, wait=True)
        engine.patch_bundle(1, patches(engine, 3), version=9, wait=True)
        before = self.state(engine)
        original_copy, count = torch.Tensor.copy_, 0

        def fail_second(tensor, source, *args, **kwargs):
            nonlocal count
            count += 1
            if count == 2:
                raise RuntimeError("injected publication failure")
            return original_copy(tensor, source, *args, **kwargs)

        with patch.object(torch.Tensor, "copy_", fail_second), self.assertRaisesRegex(RuntimeError, "injected"):
            engine.load_checkpoint("state.json", directory=self.root)
        self.assertEqual(self.state(engine), before)

    def test_queued_old_nrem_cannot_overwrite_loaded_checkpoint(self):
        with NREMKnowledgeSeedingWorker() as worker:
            engine = self.engine(worker=worker)
            engine.save_checkpoint("state.json", directory=self.root)
            entered, release = Event(), Event()

            def hold():
                entered.set()
                if not release.wait(10):
                    raise TimeoutError("Test gate not released")

            worker.submit(hold)
            self.assertTrue(entered.wait(5))
            future = engine.patch_bundle(0, patches(engine), version=9)
            try:
                engine.load_checkpoint("state.json", directory=self.root)
            finally:
                release.set()
            with self.assertRaisesRegex(RuntimeError, "state changed"):
                future.result(10)
            self.assertEqual(engine.get_marker(0, target_layer=-1), 0)

    def test_sandbox_paths_active_generation_and_retained_ring_removal(self):
        engine = self.engine(regions=1)
        engine.save_checkpoint("state.json", directory=self.root)
        for name in ("../escape.json", str(self.root / "absolute.json"), "stream.json:ads", ""):
            with self.subTest(name=name), self.assertRaises(ValueError):
                engine.save_checkpoint(name, directory=self.root)
        iterator = engine.generate_stream(GenerationRequest(input_ids=torch.tensor([[2]]), max_new_tokens=3, session_id="active"))
        try:
            next(iterator)
            with self.assertRaisesRegex(RuntimeError, "active generation"):
                engine.load_checkpoint("state.json", directory=self.root)
        finally:
            iterator.close()
        engine.close_session("active")
        engine.register_intent_text("retained", "tok_3", ring_id=2)
        engine.generate(GenerationRequest(input_ids=torch.tensor([[2]]), max_new_tokens=2, session_id="retained", intent_label="retained"))
        before = self.state(engine)
        with self.assertRaisesRegex(ValueError, "leased"):
            engine.load_checkpoint("state.json", directory=self.root)
        self.assertEqual(self.state(engine), before)

    def test_mock_cli_preloads_checkpoint_before_listening(self):
        from examples.serve_council import MockByteTokenizer
        engine = CouncilEngine(make_tiny_qwen("cpu", vocab_size=256), MockByteTokenizer(), CouncilEngineConfig(
            device="cpu", backend="torch", regions=1, rank=4, target_layers=(-2, -1), trigger_mode="always"))
        self.engines.append(engine)
        engine.register_intent_text("known", "tok_1", ring_id=0)
        engine.patch_bundle(0, patches(engine), version=7, wait=True)
        engine.save_checkpoint("startup.json", directory=self.root)
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTORCH_NVML_BASED_CUDA_CHECK="1", PYTHONUNBUFFERED="1")
        environment.pop("MOE2COUNCIL_TEST_NATIVE", None)
        command = [sys.executable, "-m", "moe2council.http_server", "--mock", "--device", "cpu", "--backend", "torch",
                   "--port", "0", "--rank", "4", "--target-layers", "-2", "-1", "--auto-intent",
                   "--checkpoint-dir", str(self.root), "--checkpoint", "startup.json"]
        child = subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        lines, collected = Queue(), []

        def read_output():
            for line in child.stdout:
                lines.put(line)
            lines.put(None)

        reader = Thread(target=read_output, daemon=True)
        reader.start()
        try:
            while True:
                line = lines.get(timeout=90)
                if line is None:
                    self.fail("Server exited before listening: " + "".join(collected))
                collected.append(line)
                if line.startswith("Listening on "):
                    address = urlsplit(line.split("Listening on ", 1)[1].strip())
                    break

            def request(method, path, body=None):
                connection = HTTPConnection(address.hostname, address.port, timeout=30)
                try:
                    connection.request(method, path, json.dumps(body) if body else None, {"Content-Type": "application/json"})
                    response = connection.getresponse()
                    self.assertEqual(response.status, 200)
                    return json.loads(response.read())
                finally:
                    connection.close()

            status = request("GET", "/v1/council/status")
            self.assertEqual([row["marker"] for row in status["adapter_versions"]], [7, 7])
            result = request("POST", "/v1/chat/completions", dict(model="mock-qwen", messages=[dict(role="user", content="tok_1")], max_tokens=2))
            self.assertTrue(result["choices"][0]["message"]["content"])
            structured = request('POST', '/v1/chat/completions', dict(model='mock-qwen',
                messages=[dict(role='user', content='Return JSON')], max_tokens=32,
                response_format=dict(type='json_object'), logprobs=True, top_logprobs=2))
            choice = structured['choices'][0]
            self.assertIsInstance(json.loads(choice['message']['content']), dict)
            self.assertEqual(choice['finish_reason'], 'stop')
            self.assertEqual(len(choice['logprobs']['content']), structured['usage']['completion_tokens'])
        finally:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=15)
            reader.join(5)
            child.stdout.close()


@unittest.skipUnless(torch.cuda.is_available() and os.getenv("MOE2COUNCIL_TEST_NATIVE") == "1", "Native CUDA opt-in")
class NativeCheckpointRestartTest(unittest.TestCase):
    def check_process_restart(self, mock):
        # No parent model/pool is retained while the subprocess owns the 6 GB GPU.
        gc.collect()
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir=root / "tests", prefix="tmp_restart_checkpoint_") as temporary:
            for rank in (4, 8):
                directory = Path(temporary) / str(rank)
                for phase in ("create", "load"):
                    command = [sys.executable, str(root / "tests/checkpoint_restart_worker.py"),
                               "--root", str(directory), "--rank", str(rank), "--phase", phase]
                    if mock:
                        command.append("--mock")
                    completed = subprocess.run(command, cwd=root, capture_output=True, text=True,
                                               encoding="utf-8", errors="replace", timeout=300)
                    self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                    result = json.loads((directory / (phase + "_result.json")).read_text(encoding="utf-8"))
                    self.assertEqual(result["status"], "PASS")
                    for measured in result["drift"].values():
                        self.assertEqual(measured, dict(allocated=0, reserved=0, device_used=0))
                    if phase == "load":
                        self.assertTrue(result["restart_logits_bit_exact"])
                        self.assertTrue(result["corrupt_rejected_unchanged"])

    def test_tiny_rank_four_eight_native_process_restart(self):
        self.check_process_restart(True)

    @unittest.skipUnless(os.getenv("MOE2COUNCIL_TEST_REAL_WEIGHTS") == "1", "Cached real-weight opt-in")
    def test_real_rank_four_eight_native_process_restart(self):
        self.check_process_restart(False)


if __name__ == "__main__":
    unittest.main()
