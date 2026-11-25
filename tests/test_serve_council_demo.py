"""Regression coverage for the serving demo's public CLI/stdout contract."""

import os
from pathlib import Path
import re
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]


class ServeCouncilDemoTest(unittest.TestCase):
    def test_cli_rejects_nonpositive_limits_before_loading(self):
        from examples.serve_council import main
        for arguments in (["--turns", "0"], ["--tokens", "0"], ["--tokens", "-1"]):
            with self.subTest(arguments=arguments), patch.object(sys, "argv", ["moe2council-serve", *arguments]):
                with patch("examples.serve_council.run_demo") as demo, redirect_stderr(StringIO()):
                    with self.assertRaises(SystemExit) as result:
                        main()
                    self.assertEqual(result.exception.code, 2)
                    demo.assert_not_called()

    def run_demo(self, device, backend, mock=True):
        env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1",
                   PYTHONUNBUFFERED="1", PYTHONHASHSEED="42", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", TORCH_CUDA_ARCH_LIST="7.5",
                   TORCH_EXTENSIONS_DIR=str(ROOT / "benchmarks/native_test_extensions"))
        result = subprocess.run(
            [sys.executable, "-m", "examples.serve_council", "--turns", "2", "--tokens", "4", "--stream",
             "--device", device, "--backend", backend] + (["--mock"] if mock else []),
            cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
        details = f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        self.assertEqual(result.returncode, 0, details)
        self.assertIn(f"backend={backend}", result.stdout, details)
        streamed = re.findall(r"^\s*Streamed output:\s*([^\r\n]*)", result.stdout, re.MULTILINE)
        self.assertEqual(len(streamed), 2, details)
        for output in streamed:
            self.assertTrue(output.strip(), details)
            if mock:
                self.assertRegex(output, r"\btok_\d+\b", details)
        self.assertIn("[Hot-Patch] Ring 0 marker updated to 7.0 (verified: True)", result.stdout)
        if not mock:
            self.assertIn("Pretrained model loaded successfully.", result.stdout)
            self.assertNotIn("Initializing tiny_qwen", result.stdout)
        self.assertEqual(len(re.findall(r"\[Metrics\] Tokens: [1-9]\d*", result.stdout)), 2, details)
        self.assertRegex(result.stdout, r"Net VRAM Drift\s*:\s*0 bytes", details)
        self.assertIn("[PASS] Strict 0-byte post-close VRAM drift confirmed.", result.stdout, details)
        self.assertIn("COUNCIL SERVING ENGINE DEMONSTRATION COMPLETE: ALL PASS", result.stdout, details)

    def test_mock_cpu_torch_streaming_two_turns(self):
        self.run_demo("cpu", "torch")

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv("MOE2COUNCIL_TEST_NATIVE") == "1",
                         "Enable native tests with CUDA and MOE2COUNCIL_TEST_NATIVE=1")
    def test_mock_cuda_native_streaming_two_turns(self):
        self.run_demo("cuda", "native")

    @unittest.skipUnless(os.getenv("MOE2COUNCIL_TEST_REAL_WEIGHTS") == "1" and
                         torch.cuda.is_available() and os.getenv("MOE2COUNCIL_TEST_NATIVE") == "1",
                         "Opt in with cached Qwen weights and MOE2COUNCIL_TEST_REAL_WEIGHTS=1")
    def test_real_cuda_native_streaming_two_turns(self):
        self.run_demo("cuda", "native", mock=False)


if __name__ == "__main__":
    unittest.main()
