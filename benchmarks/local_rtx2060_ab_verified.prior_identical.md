# Local RTX 2060 benchmark

| Workload | Rate | Median ms | p90 ms | p99 ms | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| eager decode | 21.16 tok/s | 46.034 | 52.612 | 60.904 | PASS |
| graph decode | 64.35 tok/s | 15.061 | 15.551 | 17.714 | PASS |
| nrem decode | 64.10 tok/s | 15.105 | 15.574 | 16.238 | PASS |

## VRAM bytes

| Workload | Start | End | Drift |
| --- | --- | --- | --- |

NREM: 0 deadline misses; 0 missing tokens; p99 change vs graph control -8.33%.

Serving is the existing real-slab projection stress workload, not full-model request throughput.
Decode intervals use CUDA events. Zero stalls means zero observed token gaps over the configured deadline,
not proof of literally zero synchronization or video frame drops. Inspect raw samples and NREM p99 change.

Patch-effect proof:

{
  "effective_weight_delta_l2": 0.0023914272896945477,
  "projection_output_delta_l2": 0.004432224202901125,
  "logits_delta_l2": 0.17858392000198364,
  "same_graph_replayed": true,
  "fixed_input_and_position": true,
  "repeated_unpatched_output_identical": true,
  "marker_after_patch": 1.0,
  "timing_scope": "untimed verification before warmup; effective weight delta is ||a||2 * ||b||2"
}

Warmed adjacent graph/NREM pairs reverse order each pair; small rate differences are not evidence of a speedup.
