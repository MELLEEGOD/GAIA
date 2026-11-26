# GAIA modular ring RTX 2060 report

Status: PASS

| Layout | Ring | Publish ms (p50) | Copies | Effective GB/s | Cache hit ms |
| --- | --- | ---: | ---: | ---: | ---: |
| expert_major | column | 11.244 | 1 | 5.946 | 0.144 |
| expert_major | stitched | 11.220 | 28 | 5.888 | 0.135 |
| layer_major | column | 11.283 | 28 | 5.874 | 0.138 |
| layer_major | stitched | 11.152 | 24 | 5.966 | 0.131 |

| Decode | tok/s | TTFT ms | p99 ITL ms | Owned peak bytes | Close drift |
| --- | ---: | ---: | ---: | ---: | --- |
| gaia_base | 58.78 | 59.19 | 18.24 | 3405774848 | [0, 0, 0] |
| column_k1 | 51.02 | 90.05 | 21.29 | 3539992576 | [0, 0, 0] |
| column_k2 | 50.41 | 114.70 | 21.22 | 3542089728 | [0, 0, 0] |
| stitched_k1 | 52.09 | 100.66 | 21.02 | 3542089728 | [0, 0, 0] |
| stitched_k2 | 50.66 | 114.57 | 21.54 | 3542089728 | [0, 0, 0] |

Full teardown drift: {'allocated': 0, 'reserved': 0, 'device_used': 0}
Combined CouncilEngine (legacy pool included): {'native_legacy_pool_bytes': 2000000000, 'owned_peak_bytes': 5560964096, 'observed_device_used_bytes': 6442123264, 'close_and_swap_drift': {'allocated': 0, 'reserved': 0, 'device_used': 0}, 'zero_init_column_stitched_parity': True, 'active_slots': 2, 'gpu_kv_slots': 1}
Dev: {"base": {"correct": 0, "final_marker": 1, "nonempty": 4}, "zero": {"correct": 0, "final_marker": 1, "nonempty": 4}, "trained": {"correct": 0, "final_marker": 2, "nonempty": 4}}

Publication timings include descriptor validation and synchronization; file SHA-256 validation happens once on load. Effective GB/s is end-to-end, not isolated PCIe bandwidth.
Decode-table owned peaks use PyTorch reserved bytes with the native KV kernel directly. The separate combined-engine probe adds the 2 GB native legacy pool to its owned peak.
WDDM device_used includes other processes. Only owned peaks establish the 5.65 GB process bound.
Device-only replay profiles exclude host token delivery. The streaming API performs a D2H scalar readback per returned token.
Teardown baseline follows an identical full-model warm-up. Full teardown collects closed graphs, clears the per-stream cuBLAS workspace cache, then releases allocator caches; session-close checks do none of these.
