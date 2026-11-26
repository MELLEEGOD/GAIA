"""Exact zero-init identity, nonzero residuals and static graph replay."""
import gc
import os
import unittest

import torch

from moe2council.expert_sheet import ExpertSheet, SheetSpec, SheetSlicePlan
from moe2council.modular_ring import ActiveRing, ModularFFN
from moe2council.generation_kernel import RegionalQwenKernel, LiveAdaptedQwenKernel, greedy_generate
from tests.test_live_lora_and_nrem import tiny_qwen


class ModularFFNTest(unittest.TestCase):
    def test_anchor_parity_nonzero_residual_and_restore(self):
        torch.set_num_threads(1)
        model = tiny_qwen()
        sheet = ExpertSheet(SheetSpec(3, 16, 8, 2), pin_memory=False).initialize()
        ring = ActiveRing(sheet)
        inputs = torch.tensor([[1, 2, 3]])
        with torch.inference_mode():
            base = model(inputs).logits
            for count in (0, 1, 2):
                ring.materialize_ring([SheetSlicePlan.column(sheet.spec, k) for k in range(count)])
                kernel = RegionalQwenKernel(model, capacity=16, backend="torch", regions=1)
                kernel.attach_modular_ring(ring)
                originals = [layer.mlp for layer in model.model.layers]
                with kernel:
                    self.assertTrue(torch.equal(base, model(inputs).logits))
                self.assertEqual(originals, [layer.mlp for layer in model.model.layers])
            sheet.cell(0, 0)["down_proj"].fill_(.125)
            ring.materialize_ring(SheetSlicePlan.column(sheet.spec, 0))
            wrapped = ModularFFN(model.model.layers[0].mlp, ring, 0)
            x = torch.randn(1, 2, 16).half()
            self.assertFalse(torch.equal(wrapped(x), wrapped.anchor(x)))
            ring.materialize_ring(())
            self.assertTrue(torch.equal(wrapped(x), wrapped.anchor(x)))
        ring.close()

    def test_engine_opt_in(self):
        from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest
        model = tiny_qwen()
        engine = CouncilEngine(model, config=CouncilEngineConfig(device="cpu", backend="torch", regions=1, capacity=16))
        sheet = ExpertSheet(SheetSpec(2, 16, 8, 2), pin_memory=False).initialize()
        ring = engine.enable_modular_ring(sheet)
        engine.materialize_ring(SheetSlicePlan.column(sheet.spec, 0))
        result = engine.generate(GenerationRequest(input_ids=torch.tensor([[1, 2]]), max_new_tokens=2))
        self.assertEqual(len(result.tokens), 2)
        with self.assertRaises(RuntimeError):
            engine.enable_modular_ring(sheet)
        del engine
        gc.collect()
        ring.close()


@unittest.skipUnless(os.environ.get("MOE2COUNCIL_TEST_NATIVE") == "1" and torch.cuda.is_available(), "native GPU opt-in")
class ModularGraphTest(unittest.TestCase):
    def test_static_capture_zero_one_two_and_swaps(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream), torch.inference_mode():
            model = tiny_qwen("cuda")
            sheet = ExpertSheet(SheetSpec(3, 16, 8, 2)).initialize()
            ring = ActiveRing(sheet, device="cuda")
            kernel = LiveAdaptedQwenKernel(model, capacity=16, backend="native", regions=1)
            kernel.attach_modular_ring(ring)
            inputs = torch.tensor([[1, 2]], device="cuda")
            kernel.allow_reentry = True
            with kernel:
                kernel.prepare_decode_graphs()
                graph = kernel.decode_graphs[0][0]
                baseline = None
                for selection in ((), (0,), (0, 1), (2,), ()):
                    ring.materialize_ring([SheetSlicePlan.column(sheet.spec, e) for e in selection])
                    kernel.reset_session_state()
                    tokens = greedy_generate(model, inputs, kernel, max_new_tokens=4)
                    if baseline is None:
                        baseline = tokens
                    self.assertEqual(tokens, baseline)
                    self.assertIs(kernel.decode_graphs[0][0], graph)
                self.assertTrue(kernel.last_was_graph)
                zero_logits = kernel.last_decode_logits.cpu()
                sheet.cell(0, 0)['down_proj'].fill_(.125)
                ring.materialize_ring(SheetSlicePlan.column(sheet.spec, 0))
                kernel.reset_session_state()
                greedy_generate(model, inputs, kernel, max_new_tokens=4)
                self.assertFalse(torch.equal(kernel.last_decode_logits.cpu(), zero_logits))
                self.assertIs(kernel.decode_graphs[0][0], graph)
            del kernel, graph, model, inputs
            gc.collect()
            ring.close()


if __name__ == "__main__":
    unittest.main()
