import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import torch

from moe2council.native_slab import load_native


@pytest.mark.skipif(os.getenv("MOE2COUNCIL_TEST_NATIVE") != "1" or not torch.cuda.is_available(),
                    reason="Enable native tests with CUDA and MOE2COUNCIL_TEST_NATIVE=1")
def test_native_compute_events_preserve_stream_order_timing_and_owner_lifetime():
    allocator = load_native().StaticSlabAllocator(page_bytes=64 * 1024 * 1024)
    page_id, page = allocator.acquire_slab(0)
    start, end = allocator.event(enable_timing=True), allocator.event(enable_timing=True)
    unused = allocator.event()
    assert unused.query()
    unused.synchronize()
    with pytest.raises(RuntimeError, match="timing events"):
        start.elapsed_time(end)
    # Record from the default stream: the event still belongs to the slab stream.
    start.record()
    allocator.run_on_compute_stream(lambda: page[:32].fill_(7))
    end.record()
    end.synchronize()
    assert end.query()
    assert page[:32].cpu().tolist() == [7] * 32
    assert start.elapsed_time(end) >= 0
    assert end.elapsed_time(end) == 0
    unused.record()
    unused.synchronize()
    with pytest.raises(RuntimeError, match="timing events"):
        start.elapsed_time(unused)
    allocator.release_slab(page_id)
    del page, allocator
    end.record()
    end.synchronize()  # The borrowed event keeps its allocator/stream alive.


@pytest.mark.skipif(os.getenv("MOE2COUNCIL_TEST_NATIVE") != "1" or not torch.cuda.is_available(),
                    reason="Enable native tests with CUDA and MOE2COUNCIL_TEST_NATIVE=1")
def test_native_scalar_writes_validate_before_mutation_and_reject_stale_owners():
    allocator = load_native().StaticSlabAllocator(page_bytes=64 * 1024 * 1024)
    page_id, page = allocator.acquire_slab(3)
    done = allocator.event()
    allocator.write_scalar(page_id, 0, .12345, expected_ring_id=3)
    allocator.write_scalar(page_id, page.numel() - 1, 65504, expected_ring_id=3)
    done.record()
    done.synchronize()
    assert page[0].item() == torch.tensor(.12345, dtype=torch.float16).item()
    assert page[-1].item() == 65504
    before = allocator.run_on_compute_stream(page.clone)
    for offset, value in ((-1, 1), (page.numel(), 1), (0, float("nan")), (0, float("inf")), (0, 65505)):
        with pytest.raises(ValueError):
            allocator.write_scalar(page_id, offset, value, expected_ring_id=3)
    with pytest.raises(ValueError, match="no longer owned"):
        allocator.write_scalar(page_id, 0, 1, expected_ring_id=4)
    done.record()
    done.synchronize()
    torch.testing.assert_close(page, before, rtol=0, atol=0)
    allocator.release_slab(page_id)
    with pytest.raises(ValueError, match="not acquired"):
        allocator.write_scalar(page_id, 0, 1, expected_ring_id=3)
    reused, replacement = allocator.acquire_slab(4)
    with pytest.raises(ValueError, match="no longer owned"):
        allocator.write_scalar(reused, 0, 1, expected_ring_id=3)
    done.record()
    done.synchronize()
    assert replacement[0].item() == replacement[-1].item() == 0
    allocator.release_slab(reused)


@pytest.mark.skipif(os.getenv("MOE2COUNCIL_TEST_NATIVE") != "1" or not torch.cuda.is_available(),
                    reason="Enable native tests with CUDA and MOE2COUNCIL_TEST_NATIVE=1")
def test_native_projection_dispatch_matches_torch_and_validates_storage():
    allocator = load_native().StaticSlabAllocator(page_bytes=64 * 1024 * 1024)
    page_id, page = allocator.acquire_slab(3)
    with torch.inference_mode(), allocator.compute_stream_context():
        for rows, width in ((17, 33), (31, 64), (32, 8192)):
            weight = torch.randn(rows, width, device="cuda", dtype=torch.float16) * .01
            page[:weight.numel()].copy_(weight.flatten())
            x = torch.randn(width, device="cuda", dtype=torch.float16)
            output = torch.empty(rows, device="cuda", dtype=torch.float16)
            allocator.matvec(page_id, x, output, expected_ring_id=3)
            torch.testing.assert_close(output, torch.mv(weight, x), rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="FP16 inference vectors"):
            allocator.matvec(page_id, x.cpu(), output, expected_ring_id=3)
        with pytest.raises(RuntimeError, match="dimensions must fit"):
            allocator.matvec(page_id, x, torch.empty(page.numel() // x.numel() + 1,
                                                    device="cuda", dtype=torch.float16))
        with pytest.raises(RuntimeError, match="must not overlap"):
            allocator.matvec(page_id, x, x[:32], expected_ring_id=3)
        with pytest.raises(RuntimeError, match="must not overlap"):
            allocator.matvec(page_id, x, page[:32], expected_ring_id=3)
        with pytest.raises(ValueError, match="no longer owned"):
            allocator.matvec(page_id, x, output, expected_ring_id=4)
    with pytest.raises(RuntimeError, match="compute stream context"):
        allocator.matvec(page_id, x, output, expected_ring_id=3)
    allocator.release_slab(page_id)


@pytest.mark.skipif(os.getenv("MOE2COUNCIL_TEST_NATIVE") != "1" or not torch.cuda.is_available(),
                    reason="Enable native tests with CUDA and MOE2COUNCIL_TEST_NATIVE=1")
def test_static_slab_reuse_and_stream_ordered_patch():
    allocator = load_native().StaticSlabAllocator(page_bytes=1_000_000_000)
    first, page = allocator.acquire_slab(0)
    second, neighbor = allocator.acquire_slab(1)
    assert allocator.pool_bytes == 2_000_000_000
    assert allocator.page_count == 2
    assert page.dtype == torch.float16 and page.is_cuda
    assert neighbor.data_ptr() - page.data_ptr() == allocator.page_bytes
    with pytest.raises(RuntimeError, match="exhausted"):
        allocator.acquire_slab(2)

    prefix = page[:32]
    sentinel = page[32:33]

    def read_before():
        prefix.fill_(1)
        sentinel.fill_(2)
        return prefix.clone()

    before = allocator.run_on_compute_stream(read_before)
    producer = torch.cuda.Stream()
    with torch.cuda.stream(producer):
        staging = torch.full((32,), 3, dtype=torch.float16, device=page.device)
        with pytest.raises(RuntimeError, match="staging tensor size"):
            allocator.atomic_hot_patch_slab(first, staging, copy_bytes=66)

        seeding_started = Event()

        def seed():
            with torch.cuda.stream(producer):
                seeding_started.set()
                allocator.atomic_hot_patch_slab(first, staging)

        with ThreadPoolExecutor(max_workers=1) as nrem:
            def finish_token():
                patch = nrem.submit(seed)
                assert seeding_started.wait(timeout=10)
                return patch, prefix.clone()

            patch, before_first = allocator.run_on_compute_stream(finish_token)
            patch.result(timeout=10)
        after_first = allocator.run_on_compute_stream(prefix.clone)
        staging.fill_(4)
        allocator.atomic_hot_patch_slab(first, staging)
        after_second = allocator.run_on_compute_stream(prefix.clone)

    allocator.run_on_compute_stream(lambda: neighbor[:1].fill_(7))
    address = page.data_ptr()
    allocator.release_slab(first)
    with pytest.raises(ValueError, match="not acquired"):
        allocator.release_slab(first)
    reused, replacement = allocator.acquire_slab(2)
    assert reused == first
    assert replacement.data_ptr() == address
    with pytest.raises(ValueError, match="no longer owned"):
        allocator.atomic_hot_patch_slab(reused, staging, expected_ring_id=0)

    def read_after():
        # Check every element without a multi-GiB reduction temporary on a 6 GB GPU.
        dirty_count = sum(chunk.count_nonzero().item() for chunk in replacement.split(1 << 20))
        return (before.cpu(), before_first.cpu(), after_first.cpu(), after_second.cpu(),
                dirty_count, neighbor[0].item())

    old, last_read, middle, patched, dirty_count, neighbor_marker = allocator.run_on_compute_stream(read_after)
    assert old.tolist() == [1] * 32
    assert last_read.tolist() == [1] * 32
    assert middle.tolist() == [3] * 32
    assert patched.tolist() == [4] * 32
    assert dirty_count == 0
    assert neighbor_marker == 7
    allocator.release_slab(second)

    del allocator, page, neighbor, prefix, sentinel
    # The borrowed tensor keeps the allocation alive until its storage dies.
    assert replacement[32].item() == 0
