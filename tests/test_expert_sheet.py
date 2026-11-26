"""Offline sheet integrity and physical DMA layout tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from moe2council.expert_sheet import ExpertSheet, SheetSpec, SheetSlicePlan, PREFIX, aligned


class ExpertSheetTest(unittest.TestCase):
    def test_roundtrip_and_zero_init(self):
        for layout in ("expert_major", "layer_major"):
            sheet = ExpertSheet(SheetSpec(3, 8, 4, 5, layout), pin_memory=False).initialize()
            sheet.cell(2, 3)["router"].fill_(.25)
            with TemporaryDirectory() as root:
                path = Path(root) / "experts.sheet"
                sheet.save(path)
                loaded = ExpertSheet.load(path, pin_memory=False)
                self.assertEqual(loaded.spec, sheet.spec)
                self.assertTrue(torch.equal(loaded.storage, sheet.storage))
                self.assertEqual(float(loaded.cell(2, 3)["down_proj"].abs().sum()), 0)

    def test_corruption_truncation_and_trailing_bytes(self):
        sheet = ExpertSheet(SheetSpec(2, 8, 4, 3), pin_memory=False).initialize()
        with TemporaryDirectory() as root:
            path = Path(root) / "experts.sheet"
            sheet.save(path)
            original = path.read_bytes()
            _, length, _ = PREFIX.unpack(original[:PREFIX.size])
            for index in (0, PREFIX.size, aligned(PREFIX.size + length) - 1, len(original) - 1):
                data = bytearray(original)
                data[index] ^= 1
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    ExpertSheet.load(path, pin_memory=False)
            for data in (original[:10], original[:-1], original + b"x"):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    ExpertSheet.load(path, pin_memory=False)

    def test_nonfinite_cells_are_rejected(self):
        sheet = ExpertSheet(SheetSpec(1, 8, 4, 2), pin_memory=False)
        sheet.cell(0, 0)['router'][0] = float('nan')
        with TemporaryDirectory() as root:
            path = Path(root) / 'nan.sheet'
            sheet.save(path)
            with self.assertRaisesRegex(ValueError, 'finite'):
                ExpertSheet.load(path, pin_memory=False)

    def test_strides_plans_and_gather(self):
        for layout in ("expert_major", "layer_major"):
            spec = SheetSpec(3, 8, 4, 5, layout)
            sheet = ExpertSheet(spec, pin_memory=False)
            for expert in range(3):
                for layer in range(5):
                    sheet.cell(expert, layer)["router"].fill_(expert * 10 + layer)
                    self.assertEqual(spec.offset(expert, layer) % 64, 0)
            column = SheetSlicePlan.column(spec, 1)
            self.assertEqual(len(column.spans), 1 if layout == "expert_major" else 5)
            stitched = SheetSlicePlan.stitched(spec, (0, 1, 2, 1, 0))
            destination = torch.empty(spec.layers * spec.cell_bytes, dtype=torch.uint8)
            for source, dest, count in stitched.spans:
                destination[dest:dest + count].copy_(sheet.storage[source:source + count])
            for layer, expert in enumerate(stitched.selection):
                cell = ExpertSheet.views(destination[layer * spec.cell_bytes:(layer + 1) * spec.cell_bytes], spec)
                self.assertEqual(float(cell["router"][0]), expert * 10 + layer)

    def test_reject_invalid_dimensions_and_selection(self):
        for kwargs in (dict(experts=0), dict(hidden_size=True), dict(layout="other"), dict(layers=10**12)):
            with self.assertRaises(ValueError):
                SheetSpec(**(dict(experts=2, hidden_size=8) | kwargs))
        spec = SheetSpec(2, 8)
        for selection in ((0,), (2,) * 28, (-1,) * 28, (True,) * 28):
            with self.assertRaises(ValueError):
                SheetSlicePlan.stitched(spec, selection)


if __name__ == "__main__":
    unittest.main()
