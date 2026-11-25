"""Sharing retries must remain bounded and must never remove the old file."""

import errno
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core import atomic_io


class AtomicWriteTest(unittest.TestCase):
    def test_transient_windows_denial_retries_without_losing_original(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix="tmp_atomic_") as temporary:
            destination = Path(temporary) / "state"
            destination.write_bytes(b"old")
            replace, attempts = atomic_io.os.replace, []
            denied = PermissionError(errno.EACCES, "sharing conflict")
            denied.winerror = 5

            def transient(source, target):
                attempts.append(1)
                self.assertEqual(destination.read_bytes(), b"old")
                if len(attempts) < 3:
                    raise denied
                return replace(source, target)

            with patch.object(atomic_io, "_WINDOWS", True), patch.object(atomic_io.os, "replace", transient), \
                    patch.object(atomic_io.time, "sleep") as sleep:
                atomic_io.atomic_write(destination, b"new")
            self.assertEqual(destination.read_bytes(), b"new")
            self.assertEqual(len(attempts), 3)
            self.assertEqual(sleep.call_count, 2)
            self.assertEqual(list(Path(temporary).iterdir()), [destination])

    def test_permanent_denial_is_bounded_preserves_original_and_cleans_temporary(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix="tmp_atomic_") as temporary:
            destination = Path(temporary) / "state"
            destination.write_bytes(b"old")
            denied = PermissionError(errno.EACCES, "permanent denial")
            denied.winerror = 5
            with patch.object(atomic_io, "_WINDOWS", True), patch.object(atomic_io.os, "replace", side_effect=denied) as replace, \
                    patch.object(atomic_io.time, "sleep"), self.assertRaises(PermissionError):
                atomic_io.atomic_write(destination, b"new")
            self.assertLessEqual(replace.call_count, 12)
            self.assertGreater(replace.call_count, 1)
            self.assertEqual(destination.read_bytes(), b"old")
            self.assertEqual(list(Path(temporary).iterdir()), [destination])

    def test_unrelated_io_errors_are_not_retried(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent, prefix="tmp_atomic_") as temporary:
            destination = Path(temporary) / "state"
            with patch.object(atomic_io.os, "replace", side_effect=OSError("disk failure")) as replace, self.assertRaises(OSError):
                atomic_io.atomic_write(destination, b"new")
            self.assertEqual(replace.call_count, 1)
            self.assertFalse(destination.exists())
