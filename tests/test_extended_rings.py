"""Reference, concurrency, CLI and opt-in compiled CUDA contract checks."""

from concurrent.futures import ThreadPoolExecutor
import contextlib
import io
import json
import os
import threading
import unittest

import torch

from moe2council.manifests import ManifestRegistry, RingManifest, TensorSignature
from moe2council.native_slab import RingPageManager
from moe2council.rings import MetaRing, ObservationRing
from run_local_suite import benchmark, main


class ManifestTest(unittest.TestCase):
    def test_known_fallback_signatures_and_concurrent_identity(self):
        registry = ManifestRegistry()
        features = torch.ones(2, 3)
        known = RingManifest("camera", TensorSignature.from_tensor(features, "visual"))
        registry.register(known)
        self.assertIs(registry.resolve(features, "visual"), known)
        with ThreadPoolExecutor(8) as executor:
            results = list(executor.map(lambda _: registry.resolve(features, "audio"), range(40)))
        self.assertTrue(all(result is results[0] for result in results))
        self.assertTrue(results[0].ad_hoc)
        self.assertNotEqual(registry.resolve(features.double(), "audio"), results[0])
        self.assertNotEqual(registry.resolve(torch.ones(1, 3), "audio"), results[0])

    def test_invalid_and_capacity(self):
        registry = ManifestRegistry(max_entries=1)
        registry.resolve(torch.ones(1, 2), "visual")
        with self.assertRaises(RuntimeError):
            registry.resolve(torch.ones(2, 2), "visual")
        with self.assertRaises(ValueError):
            registry.resolve(torch.ones(2, dtype=torch.int64), "audio")
        with self.assertRaises(ValueError):
            registry.resolve(torch.ones(2, 2), "unknown")


class ObservationTest(unittest.TestCase):
    def test_concurrent_audio_and_visual_producers(self):
        class Features(ObservationRing):
            def process(self, features, manifest):
                return features.sum().item(), manifest.signature.modality

        with Features(capacity=64) as ring, ThreadPoolExecutor(8) as producers:
            futures = list(producers.map(
                lambda index: ring.ingest(torch.full((2, 3), float(index)),
                                          "audio" if index % 2 else "visual"), range(60)))
            results = [future.result(5) for future in futures]
        self.assertEqual(results, [(index * 6., "audio" if index % 2 else "visual")
                                   for index in range(60)])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_snapshot_from_producer_stream(self):
        class Camera(ObservationRing):
            def process(self, features, manifest):
                # A CPU result also observes completion of worker CUDA reads.
                return features.cpu()

        with Camera() as camera:
            with torch.cuda.stream(torch.cuda.Stream()):
                source = torch.ones(16, 32, device="cuda") * 7
                future = camera.ingest(source, "visual")
                source.zero_()
            torch.testing.assert_close(future.result(10), torch.full((16, 32), 7.))

    def test_owned_snapshot_bounded_ingestion_and_shutdown(self):
        entered, resume = threading.Event(), threading.Event()

        class Camera(ObservationRing):
            def process(self, features, manifest):
                entered.set()
                if not resume.wait(5):
                    raise RuntimeError("worker timeout")
                return features, manifest

        camera = Camera(capacity=1)
        try:
            features = torch.ones(2, 3)
            future = camera.ingest(features, "visual")
            self.assertTrue(entered.wait(5))
            features.zero_()
            with self.assertRaises(BufferError):
                camera.ingest(features, "audio")
            resume.set()
            snapshot, manifest = future.result(5)
            torch.testing.assert_close(snapshot, torch.ones(2, 3))
            self.assertTrue(manifest.ad_hoc)
        finally:
            resume.set()
            camera.close()
        with self.assertRaises(RuntimeError):
            camera.ingest(features, "audio")

    def test_abstract_errors_and_recovered_capacity(self):
        with self.assertRaises(TypeError):
            ObservationRing()

        class Broken(ObservationRing):
            def process(self, features, manifest):
                raise LookupError("bad frame")

        with Broken(capacity=1) as ring:
            for _ in range(2):
                with self.assertRaises(LookupError):
                    ring.ingest(torch.ones(1, 2), "audio").result(5)
            with self.assertRaises(ValueError):
                ring.ingest(torch.ones(1, 2), "text")


class PageContract:
    device = "cpu"
    backend = "torch"

    def test_pointer_swaps_copy_zero_and_forward(self):
        manager = RingPageManager(2, 5, 3, device=self.device, backend=self.backend)
        pointers = [manager.pointer(i) for i in range(2)]
        self.assertEqual(pointers[1] - pointers[0], 5 * 3 * 4)
        weights = torch.randn(5, 3, device=self.device)
        hidden = torch.randn(7, 3, device=self.device)
        manager.copy(1, weights)
        for page in (1, 0, 1):
            manager.activate(page)
            reference = hidden @ weights.T if page else torch.zeros(7, 5, device=self.device)
            torch.testing.assert_close(manager.forward(hidden), reference, rtol=1e-4, atol=1e-5)
        manager.zero(1)
        self.assertEqual(manager.forward(hidden).count_nonzero().item(), 0)
        self.assertEqual(pointers, [manager.pointer(i) for i in range(2)])

    def test_validation_and_aliasing(self):
        manager = RingPageManager(1, 2, 3, device=self.device, backend=self.backend)
        for page in (-1, 1, True):
            with self.assertRaises(ValueError):
                manager.activate(page)
        with self.assertRaises(ValueError):
            manager.copy(0, manager.view())
        for hidden in (torch.ones(1, 2, device=self.device),
                       torch.ones(1, 3, dtype=torch.float64, device=self.device),
                       torch.ones(1, 3, device=self.device, requires_grad=True)):
            with self.assertRaises(ValueError):
                manager.forward(hidden)

    def test_meta_delta_threshold_and_in_place_injection(self):
        manager = RingPageManager(2, 3, 4, device=self.device, backend=self.backend)
        manager.activate(1)
        pointer = manager.pointer()
        down, up = torch.ones(2, 4, device=self.device), torch.ones(3, 2, device=self.device)
        meta = MetaRing(scale=0.1)
        self.assertFalse(meta.adapt(manager, down, up, 0.35))
        self.assertTrue(meta.adapt(manager, down, up, 0.8))
        torch.testing.assert_close(manager.view(), torch.full((3, 4), 0.1, device=self.device))
        self.assertEqual(manager.pointer(), pointer)
        self.assertEqual(manager.view(0).count_nonzero().item(), 0)
        with self.assertRaises(ValueError):
            meta.delta(down, up, float("nan"))


class ReferencePageTest(PageContract, unittest.TestCase):
    def test_default_dtype_does_not_change_slab_contract(self):
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            manager = RingPageManager(1, 2, 3, device="cpu", backend="torch")
            self.assertEqual(manager.view().dtype, torch.float32)
        finally:
            torch.set_default_dtype(previous)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
class CudaReferencePageTest(PageContract, unittest.TestCase):
    device = "cuda"

    def test_cross_stream_rejected(self):
        manager = RingPageManager(1, 2, 2, device="cuda", backend=self.backend)
        with torch.cuda.stream(torch.cuda.Stream()):
            with self.assertRaises(RuntimeError):
                manager.activate(0)


@unittest.skipUnless(os.getenv("MOE2COUNCIL_TEST_NATIVE") == "1" and torch.cuda.is_available(),
                     "Set MOE2COUNCIL_TEST_NATIVE=1 with a CUDA compiler to test native sources")
class NativePageTest(CudaReferencePageTest):
    backend = "native"

    def test_native_bounds_and_invalid_input(self):
        manager = RingPageManager(1, 2, 3, device="cuda")
        self.assertEqual(manager._native.pointer(0), manager.pointer())
        with self.assertRaises(RuntimeError):
            manager._native.activate(-1)
        with self.assertRaises(RuntimeError):
            manager._native.forward(torch.ones(1, 3))
        with self.assertRaises(RuntimeError):
            manager._native.copy(0, manager.view())
        with self.assertRaises(RuntimeError):
            manager._native.copy(0, torch.ones(2, 3, device="cuda", dtype=torch.float64))
        with self.assertRaises(RuntimeError):
            manager._native.zero(1)
        with torch.cuda.stream(torch.cuda.Stream()):
            with self.assertRaises(RuntimeError):
                manager._native.activate(0)


class HarnessTest(unittest.TestCase):
    def test_cpu_100_steps_and_json(self):
        result = benchmark(device="cpu", backend="torch")
        self.assertEqual(result["steps"], 100)
        self.assertEqual(len(result["handoff_latency_ms"]), 100)
        self.assertAlmostEqual(result["counter_decay"]["final"], 0.9 ** 100)
        self.assertTrue(result["static_storage_stable"])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["--benchmark", "--device", "cpu", "--backend", "torch", "--steps", "2"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())["status"], "ok")

    def test_errors_are_structured(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["--benchmark", "--device", "cpu"])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(output.getvalue())["status"], "error")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_100_steps(self):
        result = benchmark(device="cuda", backend="torch")
        self.assertGreater(result["max_memory_allocated_bytes"], 0)
        self.assertEqual(len(result["handoff_cuda_event_ms"]), 100)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
