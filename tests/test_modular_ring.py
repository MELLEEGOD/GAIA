"""Offline publication transitions and fixed-address storage."""
import unittest
import os
import gc

import torch

from moe2council.expert_sheet import ExpertSheet, SheetSpec, SheetSlicePlan
from moe2council.modular_ring import ActiveRing


class ActiveRingTest(unittest.TestCase):
    def test_swaps_cache_masks_and_addresses(self):
        for layout in ("expert_major", "layer_major"):
            sheet = ExpertSheet(SheetSpec(3, 8, 4, 5, layout), pin_memory=False).initialize()
            ring = ActiveRing(sheet)
            addresses = ring.storage.data_ptr(), ring.slot_table.data_ptr()
            for i in range(20):
                plan = (SheetSlicePlan.column(sheet.spec, i % 3) if i % 2 else
                        SheetSlicePlan.stitched(sheet.spec, [(i + l) % 3 for l in range(5)]))
                metrics = ring.materialize_ring(plan)
                self.assertEqual(metrics["dma_bytes"], sheet.spec.cell_bytes * 5)
                self.assertEqual(ring.materialize_ring(plan)["dma_bytes"], 0)
                self.assertEqual(addresses, (ring.storage.data_ptr(), ring.slot_table.data_ptr()))
                self.assertTrue(torch.equal(ring.slot_table[:, 0], torch.ones(5).half()))
                self.assertEqual(ring.slot_table[:, 1].sum(), 0)
                for layer, expert in enumerate(plan.selection):
                    self.assertTrue(torch.equal(ring.cells[layer][0]["gate_proj"], sheet.cell(expert, layer)["gate_proj"]))
            ring.materialize_ring(())
            self.assertEqual(ring.slot_table.sum(), 0)
            ring.close()
            ring.close()
            with self.assertRaises(RuntimeError):
                ring.materialize_ring(plan)

    def test_mutation_invalidates_cache_and_bad_plan_is_atomic(self):
        sheet = ExpertSheet(SheetSpec(2, 8, 4, 2), pin_memory=False).initialize()
        ring = ActiveRing(sheet)
        plan = SheetSlicePlan.column(sheet.spec, 1)
        ring.materialize_ring((plan, plan))
        sheet.cell(1, 0)["down_proj"].fill_(1)
        self.assertGreater(ring.materialize_ring(plan)["dma_bytes"], 0)
        before = ring.storage.clone()
        with self.assertRaises(ValueError):
            ring.materialize_ring(SheetSlicePlan(plan.selection, ((0, 0, 10**9),), sheet.spec))
        self.assertTrue(torch.equal(before, ring.storage))
        with self.assertRaises(ValueError):
            ring.materialize_ring((plan,) * 3)
        ring.close()


@unittest.skipUnless(os.environ.get("MOE2COUNCIL_TEST_NATIVE") == "1" and torch.cuda.is_available(), "native GPU opt-in")
class CUDAActiveRingTest(unittest.TestCase):
    def test_twenty_swaps_exact_three_counter_teardown(self):
        torch.cuda.init()
        # Warm CUDA streams, events and copy/fill kernels before measuring ownership.
        warm_stream = torch.cuda.Stream()
        with torch.cuda.stream(warm_stream):
            warm_sheet = ExpertSheet(SheetSpec(1, 32, 16, 28)).initialize()
            warm_ring = ActiveRing(warm_sheet, device="cuda")
            warm_ring.materialize_ring(SheetSlicePlan.column(warm_sheet.spec, 0))
            warm_ring.cells[0][0]["up_proj"].cpu()
            warm_ring.close()
        del warm_ring, warm_sheet, warm_stream
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()

        def counters():
            torch.cuda.synchronize()
            free, total = torch.cuda.mem_get_info()
            return torch.cuda.memory_allocated(), torch.cuda.memory_reserved(), total - free

        before = counters()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            sheet = ExpertSheet(SheetSpec(3, 32, 16, 28)).initialize()
            ring = ActiveRing(sheet, device="cuda")
            address = ring.storage.data_ptr()
            for i in range(20):
                plan = (SheetSlicePlan.column(sheet.spec, i % 3) if i % 2 else
                        SheetSlicePlan.stitched(sheet.spec, [(i + l) % 3 for l in range(28)]))
                ring.materialize_ring(plan)
                self.assertEqual(ring.materialize_ring(plan)["dma_bytes"], 0)
                self.assertEqual(address, ring.storage.data_ptr())
                self.assertTrue(torch.equal(ring.cells[3][0]["up_proj"].cpu(), sheet.cell(plan.selection[3], 3)["up_proj"]))
            ring.close()
        del ring, sheet, stream
        gc.collect()
        torch.cuda.empty_cache()
        self.assertEqual(tuple(a - b for a, b in zip(counters(), before)), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
