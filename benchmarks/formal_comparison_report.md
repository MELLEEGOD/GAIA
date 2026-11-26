# Formal comparison

RTX comparison on local weights. Built-in synthetic fixtures unless dataset_dir is supplied. Synthetic rank-16 council adapters unless a checkpoint is supplied; no specialist accuracy claim.

| Configuration | Pass@1 | Tool schema validity | Steady tok/s | Fresh TTFT ms | Prefix TTFT ms | p99 ITL ms | Peak owned VRAM bytes | Post-close drift bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| vanilla_hf | 0.750 | 1.000 | 15.628 | 69.306 | 66.959 | 101.600 | 3342860288 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| gaia_base | 0.750 | 1.000 | 62.671 | 78.509 | 79.373 | 20.438 | 5418357760 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |
| gaia_council | 0.875 | 1.000 | 54.219 | 80.825 | 90.683 | 82.129 | 5418357760 | {'allocated': 0, 'reserved': 0, 'device_used': 0} |

Greedy decoding uses identical rendered prompt tokens and token limits. Council alone enables schema/tool constraints; that difference is explicit.
Built-in fixtures are synthetic mini-slices, not published benchmark scores. HumanEval candidates run in a temporary subprocess with a process-tree timeout; this is not a security sandbox.
Steady throughput excludes the first token; TTFT excludes model loading and graph capture. Peak owned VRAM includes the native slab pool. Raw device-wide counters can reflect external desktop activity.

## Per-suite accuracy

| Configuration | Suite | Cases | Pass@1 | Schema validity | Function accuracy | Argument value accuracy |
|---|---|---:|---:|---:|---:|---:|
| vanilla_hf | gsm8k | 2 | 1.000 | n/a | n/a | n/a |
| vanilla_hf | humaneval | 2 | 1.000 | n/a | n/a | n/a |
| vanilla_hf | ifeval | 2 | 0.000 | 0.000 | n/a | n/a |
| vanilla_hf | tools | 2 | 1.000 | 1.000 | 1.000 | 1.000 |
| gaia_base | gsm8k | 2 | 1.000 | n/a | n/a | n/a |
| gaia_base | humaneval | 2 | 1.000 | n/a | n/a | n/a |
| gaia_base | ifeval | 2 | 0.000 | 0.000 | n/a | n/a |
| gaia_base | tools | 2 | 1.000 | 1.000 | 1.000 | 1.000 |
| gaia_council | gsm8k | 2 | 1.000 | n/a | n/a | n/a |
| gaia_council | humaneval | 2 | 1.000 | n/a | n/a | n/a |
| gaia_council | ifeval | 2 | 0.500 | 1.000 | n/a | n/a |
| gaia_council | tools | 2 | 1.000 | 1.000 | 1.000 | 1.000 |

## Routing and memory limits

vanilla_hf: routing accuracy n/a; lookup acceptance n/a; teardown drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; device-used saturated: False.
gaia_base: routing accuracy n/a; lookup acceptance 0.292; teardown drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; device-used saturated: True.
gaia_council: routing accuracy 1.000; lookup acceptance 0.243; teardown drift {'allocated': 0, 'reserved': 0, 'device_used': 0}; device-used saturated: True.

WDDM device-used saturation cannot exclude paging. The owned-memory gate remains strictly below physical capacity. 
Post-close drift is sampled raw. Full teardown separately releases models/graphs/slabs, collects garbage, synchronizes CUDA, clears cuBLAS workspaces when available, and empties the allocator cache.

Initial result inherited cached repetition_penalty=1.1 and was replaced by a complete isolated rerun with explicit repetition_penalty=1.0. GAIA parameters were already 1.0.
