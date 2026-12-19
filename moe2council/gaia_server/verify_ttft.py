"""Run on an exclusive GPU with the same startup path as --gaia."""
import json
from threading import Thread

from . import live_server, verify_live_server as http


def main():
    with live_server("127.0.0.1", 0) as server:
        http.BASE = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            verify(server.runtime)
        finally:
            server.shutdown()
            thread.join()


def verify(runtime):
    decoder = runtime.decoder
    graphs = (decoder.graphs[1].graph, decoder.graphs[4].graph, decoder.native.passes[False][0])
    assert all(g.replays for g in decoder.graphs.values())
    assert http.state()["memory"]["total_tokens"] == 0
    history = []

    def turn(limit=32):
        with http.request("/v1/chat/completions", dict(messages=history, temperature=0,
                          max_tokens=limit, use_eagle3="auto")) as response:
            data = json.load(response)
        timings = data["timings"]
        metrics = timings["ttft_breakdown_ms"]
        state = data["x_gaia_telemetry"]
        print(timings, state["memory"], state["vram"], flush=True)
        assert metrics["cached_prefix_tokens"] + metrics["prefilled_tokens"] == data["usage"]["prompt_tokens"]
        assert metrics["prefilled_tokens"] > 0
        assert state["memory"]["graph_recaptures"] == 0
        d = runtime.decoder
        assert graphs == (d.graphs[1].graph, d.graphs[4].graph, d.native.passes[False][0])
        return data["choices"][0]["message"], runtime.context[1].copy(), metrics["cached_prefix_tokens"]

    prompts = ("2+2", "Print every integer from 1 to 300, one per line. No ellipses, no skipping, no explanation.",
               "What is the sum of the last two integers? Reply with just the number.")
    for index, prompt in enumerate(prompts):
        history.append(dict(role="user", content=prompt))
        message, tokens, prefix = turn(1024 if index == 1 else 32)
        assert (prefix > 0) == (index > 0)
        if index == 1:
            assert len(tokens) >= 500
        if index < 2:
            history.append(message)
    history.extend([message, dict(role="user", content="Add one to that result. Reply with just the number.")])
    _, long_tokens, prefix = turn()
    assert prefix >= 500
    with http.request("/v1/gaia/session/reset", {}) as response:
        assert json.load(response)["memory"]["total_tokens"] == 0
    _, fresh, prefix = turn()
    assert prefix == 0 and fresh == long_tokens, (long_tokens, fresh)
    vram = http.state()["vram"]
    assert max(vram["peak_allocated_gib"], vram["peak_reserved_gib"]) <= 4.5
    print("Exact greedy IDs", long_tokens, "peak including arena", vram)


if __name__ == "__main__":
    main()
