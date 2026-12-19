"""Synchronized wall time per speculative round, excluding prefill and warmup."""
import os
import statistics
import sys
import time

import torch

from .verify_phase4a import LIMIT, N, PROMPT, Qwen3Backbone, SlabConfig, SpeculativeDecoder, archive, prompt


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter_ns()


def check_proposals(d):
    start = d.cache.get_seq_length()-1
    pos = d.cache.positions[start:start+4]
    for temperature in (0., .8, 1.3):
        state = torch.cuda.get_rng_state()
        expected, q = d.draft.propose(d.hidden, d.current, pos[:3], temperature)
        kv = d.draft.kv[:, :, start:start+3].clone()
        torch.cuda.set_rng_state(state)
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            ids, probs = d.native.propose(d.hidden, d.current, pos, temperature)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        assert ids is d.graphs[4].ids and torch.equal(ids, expected)
        torch.testing.assert_close(probs, q)
        torch.testing.assert_close(d.draft.kv[:, :, start:start+3], kv)
    print("Greedy and sampled proposals, probabilities and FP16 KV matched")


@torch.inference_mode()
def main():
    paged = "paged" in sys.argv
    layout = SlabConfig(arena_bytes=576 << 20, window=1024, spotlight=2944,
                        refresh=8, fetch="mapped") if paged else None
    arena = layout.arena_bytes if paged else 0
    torch.cuda.set_per_process_memory_fraction((LIMIT-arena)/torch.cuda.get_device_properties(0).total_memory)
    model = Qwen3Backbone()
    d = SpeculativeDecoder(model, N+256 if paged else 4096, slabs=layout)
    graph = d.graphs[4]
    replay = graph.replay
    times = []

    def measured(ids):
        times.append(stamp())
        result = replay(ids)
        times.append(stamp())
        return result

    graph.replay = measured
    try:
        for mode in (["paged"] if paged else ["static", "thinking"]):
            d.prefill(archive(model) if paged else prompt(model, PROMPT, mode=="thinking"))
            if os.getenv("GAIA_FUSED_DRAFT") == "1":
                assert d.native is not None
                check_proposals(d)
            rows = []
            count = 0
            while count < 96:
                times.clear()
                begin = stamp()
                tokens = d.step(remaining=96-count)
                end = stamp()
                if times:
                    a, b = times
                    rows.append(((a-begin)/1e6, (b-a)/1e6, (end-b)/1e6))
                count += len(tokens)
                if tokens[-1] in d.eos:
                    break
            print(mode, "GAIA_FUSED_DRAFT", os.getenv("GAIA_FUSED_DRAFT"), "rounds", len(rows)-1,
                  "draft/verify/commit ms", "mean", list(map(statistics.mean, zip(*rows[1:]))),
                  "median", list(map(statistics.median, zip(*rows[1:]))))
        peak = [x+arena for x in (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())]
        print("peak GiB", [x/2**30 for x in peak])
        assert max(peak) <= LIMIT
    finally:
        d.close()


if __name__ == "__main__":
    main()
