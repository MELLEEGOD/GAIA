import json
import os
import subprocess
import sys
from unittest.mock import Mock

import pytest
import torch

from moe2council.expert_sheet import ExpertSheet, SheetSpec
from moe2council.generation_kernel import LiveAdaptedQwenKernel, greedy_generate_stream
from moe2council.ring_cache import DecayedRingCache
from tests.test_live_lora_and_nrem import tiny_qwen


MATH = ("columns", (0,))
CODE = ("columns", (1,))
MIXED = ("columns", (1, 2))
STITCHED = ("stitched", ((0,), (2,)))


@pytest.fixture
def host_cache():
    sheet = ExpertSheet(SheetSpec(3, 16, 8, 2), pin_memory=False).initialize()
    kernel = Mock()
    kernel.cache.get_seq_length.return_value = 0
    cache = DecayedRingCache(sheet, device="cpu", max_resident_rings=2, decay_gamma=.5,
                             hit_boost=1., min_alive_score=.2)
    yield cache, kernel
    cache.close_all()


def test_hit_boost_decay_and_expiration(host_cache):
    cache, kernel = host_cache
    math = cache.attach_for_prompt(kernel, MATH)
    assert math.dma_copies == 1
    assert cache.attach_for_prompt(kernel, MATH) is math
    assert math.dma_copies == 0
    assert kernel.attach_modular_ring.call_count == 1
    entry = cache.entries[MATH]
    assert (entry.hits, entry.decay_score, entry.last_step) == (2, 1.5, 2)
    cache.attach_for_prompt(kernel, CODE)
    assert entry.decay_score == .75
    cache.attach_for_prompt(kernel, CODE)
    assert entry.decay_score == .375
    cache.attach_for_prompt(kernel, CODE)
    assert math.closed
    assert cache.snapshot_counters() == dict(hits=3, misses=2, evictions=0, decayed_reaps=1)


def test_capacity_reaps_lowest_score_and_accepts_stitched_plan(host_cache):
    cache, kernel = host_cache
    math = cache.attach_for_prompt(kernel, MATH)
    code = cache.attach_for_prompt(kernel, CODE)
    cache.attach_for_prompt(kernel, MATH)
    stitched = cache.attach_for_prompt(kernel, STITCHED)
    assert not math.closed and code.closed
    assert stitched.active == ((0, 2),)
    assert cache.snapshot_counters() == dict(hits=1, misses=3, evictions=1, decayed_reaps=0)
    assert kernel.release_modular_ring.call_args.args == (code,)


def test_cached_ring_refreshes_when_host_cells_change(host_cache):
    cache, kernel = host_cache
    ring = cache.attach_for_prompt(kernel, MATH)
    cache.sheet.cell(0, 0)["router"].fill_(1)
    assert cache.attach_for_prompt(kernel, MATH) is ring
    assert ring.dma_copies == 1 and torch.all(ring.cells[0][0]["router"] == 1)
    assert kernel.attach_modular_ring.call_count == 1


def test_backbone_prompt_ages_resident_ring_without_allocating(host_cache):
    cache, kernel = host_cache
    ring = cache.attach_for_prompt(kernel, MATH)
    assert cache.attach_for_prompt(kernel, ("columns", ())) is None
    assert cache.entries[MATH].decay_score == .5
    kernel.detach_modular_ring.assert_called_once_with()
    assert cache.attach_for_prompt(kernel, MATH) is ring
    assert ring.dma_bytes == 0


@pytest.mark.skipif(not torch.cuda.is_available() or not os.environ.get("CUDA_HOME"), reason="activate native CUDA tools")
def test_native_one_two_one_graph_reuse_and_zero_teardown_drift():
    from benchmarks.formal_inference import release_cuda_caches

    torch.cuda.set_per_process_memory_fraction(.75)
    stream = torch.cuda.Stream()

    def exercise():
        with torch.cuda.stream(stream), torch.inference_mode():
            model = tiny_qwen("cuda")
            sheet = ExpertSheet(SheetSpec(3, 16, 8, 2), pin_memory=True).initialize()
            sheet.cell(1, 0)["down_proj"].fill_(.125)
            kernel = LiveAdaptedQwenKernel(model, capacity=16, regions=1, backend="native")
            with kernel:
                cache = DecayedRingCache(sheet, max_resident_rings=2)
                try:
                    ids = torch.tensor([[1, 2]], device="cuda")
                    first_graph = None
                    for spec in (MATH, MIXED, MATH):
                        cache.attach_for_prompt(kernel, spec)
                        kernel.prepare_decode_graphs()
                        graph = kernel.decode_graphs[0][0]
                        if first_graph is None:
                            first_graph = graph
                        assert (graph is first_graph) == (spec == MATH)
                        captured = list(greedy_generate_stream(model, ids, kernel, max_new_tokens=3))
                        assert kernel.last_was_graph and len(captured) == 3
                        with pytest.raises(RuntimeError, match="Reset"):
                            cache.attach_for_prompt(kernel, CODE)
                        kernel.reset_session_state()
                        capture = kernel.decode_graphs
                        kernel.decode_graphs = None
                        assert list(greedy_generate_stream(model, ids, kernel, max_new_tokens=3)) == captured
                        kernel.reset_session_state()
                        kernel.decode_graphs = capture
                    cache.attach_for_prompt(kernel, STITCHED)
                    assert cache.stats["evictions"] == 1
                finally:
                    cache.close_all()
                assert not kernel._modular_graphs and kernel.decode_graphs is None

    exercise()
    release_cuda_caches()
    before = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    exercise()
    release_cuda_caches()
    after = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    assert tuple(end - start for start, end in zip(before, after)) == (0, 0)
    assert torch.cuda.max_memory_reserved() <= 4.5 * 1024**3


def test_formal_cli_loads_binary_sheet_in_mock_mode(tmp_path):
    from benchmarks.eval_formal_suite import ROOT

    path = tmp_path / "test.sheet"
    ExpertSheet(SheetSpec(2, 16, 8, 2), pin_memory=False).save(path)
    subprocess.run([sys.executable, str(ROOT / "benchmarks/eval_formal_suite.py"),
                    "--mock", "--limit", "4", "--checkpoint", str(path), "--output-dir", str(tmp_path)],
                   check=True, cwd=ROOT)
    report = json.loads((tmp_path / "formal_comparison_report.json").read_text(encoding="utf-8"))
    council = report["configurations"]["gaia_council"]
    assert council["adapter_provenance"]["spec"]["experts"] == 2
    assert council["peak_vram_bytes"] is None and council["ring_cache_stats"] is None
    assert council["summary"]["routing_accuracy"] is None
