"""Projection gate. Packed bytes plus scales per second, not dense FLOPs."""
import statistics

import torch

from . import Qwen3Backbone
from .int4 import Int4Linear


def timed(layer, x):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            layer(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(16):
                result = layer(x)
        graph.replay()
        samples = []
        start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for _ in range(5):
            start.record()
            for _ in range(10):
                graph.replay()
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop)/160)
        return statistics.median(samples), result.clone().cpu()


@torch.inference_mode()
def main(*, phase4=False):
    torch.manual_seed(73)
    torch.cuda.set_per_process_memory_fraction((9 << 29)/torch.cuda.get_device_properties(0).total_memory)
    model = Qwen3Backbone()
    layers = [m for m in model.model.layers[0].modules() if isinstance(m, Int4Linear)]
    assert len(layers) == 7 and all(m.native for m in layers)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    for count in (1, 4, 2, 3):
        times = [0., 0.]
        size = 0
        peak = 0.
        for layer in layers:
            x = torch.randn(count, layer.in_features, device="cuda", dtype=torch.half)
            ref = (x.float() @ layer.unpack().float().T).half().cpu()
            size += layer.packed.nbytes + layer.scales.nbytes
            for i, native in enumerate((False, True)):
                layer.native = native
                if count in (1, 4):
                    ms, y = timed(layer, x)
                    times[i] += ms
                elif native:
                    y = layer(x).cpu()
                if native:
                    error = (ref-y).abs().max().item()
                    peak = max(peak, error)
                    print(count, layer.in_features, layer.out_features, error)
                    torch.testing.assert_close(y, ref, rtol=0.001, atol=0.001)
        print("M", count, "max abs", peak)
        if phase4:
            assert peak <= .002
        if times[0]:
            for mode, ms in zip(("Triton", "sm75"), times):
                gb = size/ms/1e6
                print(mode, ms*36, "ms/36 layers", gb, "GB/s", gb/3.36, "%")
            assert times[1] < times[0]
            if count == 1:
                single = times[1]
            elif phase4:
                print("M4 / M1", times[1]/single, "before 47.49 GB/s")
                assert times[1]/single <= 1.25 and gb >= 110
    print("peak", torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
    assert torch.cuda.max_memory_reserved() <= 9 << 29


if __name__ == "__main__":
    main()
