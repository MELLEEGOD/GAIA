# One-command Kaggle T4 benchmark

Enable a T4 GPU accelerator in a Linux Kaggle notebook and put this repository
in a writable location (for example `/kaggle/working/moe2council`). From that
repository directory, prepare dependencies once:

```bash
python -m pip install -e '.[cuda]'
python benchmarks/run_kaggle_t4.py
```

In a notebook cell use `!python benchmarks/run_kaggle_t4.py` after changing to
the repository directory. CUDA PyTorch, the CUDA toolkit (`nvcc`), a C++ compiler
and ninja must be available. No model download is needed. The runner checks for
a T4 and forces `CUDA_VISIBLE_DEVICES=0` and `TORCH_CUDA_ARCH_LIST=7.5` before
starting any CUDA process. On a dual-T4 session only the first GPU is used.

Four isolated processes run the existing sustained benchmark: 8 rings with NREM,
16 rings with NREM, 16 rings without NREM, and 16 rings with NREM off, novel
intents on and the intent cache explicitly disabled. All use polling completion.
Defaults are 12 five-second measurement windows per suite, plus six seconds of
warmup each; native extension compilation adds startup time. Stage-timing and
lock-telemetry instrumentation are omitted to avoid perturbing the measurements.

Each invocation creates a fresh `benchmarks/kaggle_t4_*` directory containing
`summary.json`, `summary.md`, raw per-suite JSON and console logs. Use
`--output-dir /kaggle/working/t4-results` to select a **new** destination.
Existing destinations are refused to avoid overwriting evidence. For a short
smoke run use `--windows 2 --window-seconds 1`; do not compare its tails with
the default sustained run.

The table reports each suite's throughput, pooled request p99 (not an average
of window percentiles), worst window p99, and all three end-to-start VRAM drifts.
PASS requires the benchmark's p99 stability criterion, zero drift in allocated,
reserved and device-used memory, full lease recovery, physical page reuse, and
the expected NREM patch activity. Cold admission additionally requires no cache
hits or retained entries, one capacity eviction per request, and a bounded live
prototype catalog throughout measurement. A stability failure or process error
returns exit code 1; remaining suites still run. Inspect JSON errors and logs.
Device-used VRAM includes other GPU users, so shared-device interference can
legitimately fail the strict zero-drift check. CPU-only tests verify orchestration
and reporting; only an actual T4 run establishes GPU performance.
