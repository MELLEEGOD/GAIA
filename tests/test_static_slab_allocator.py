import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import torch

from moe2council.native_slab import load_native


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
