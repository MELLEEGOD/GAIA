# Streaming and persistent KV sessions

| Mode | Client TTFT ms | Observed median ITL ms | tok/s |
| --- | ---: | ---: | ---: |
| batch | 503.323 | n/a | 31.786 |
| stream | 285.027 | 14.836 | 31.524 |

Batch TTFT is when its complete result becomes visible; batch per-token ITL is not observable.
Request-level TTFT includes graph construction/capture for fresh requests, not model loading.

| Mode / turn | TTFT ms | tok/s | KV before -> after |
| --- | ---: | ---: | --- |
| batch / 1 | 509.612 | 31.394 | 0 -> 21 |
| batch / 2 | 272.933 | 58.613 | 21 -> 40 |
| batch / 3 | 267.831 | 59.730 | 40 -> 60 |

batch strict close drift bytes: {'allocated': 44434432, 'reserved': 0, 'device_used': 0}; separate post-GC diagnostic: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

| stream / 1 | 309.037 | 30.080 | 0 -> 21 |
| stream / 2 | 47.818 | 58.628 | 21 -> 40 |
| stream / 3 | 46.956 | 59.332 | 40 -> 60 |

stream strict close drift bytes: {'allocated': 44434432, 'reserved': 0, 'device_used': 0}; separate post-GC diagnostic: {'allocated': 0, 'reserved': 0, 'device_used': 0}.

Status: FAIL. Prefix bytes, kernel identity and KV pointers verified across all three turns.
