"""Single-stream target graphs. A speculative append is invisible until commit."""
from contextlib import nullcontext

import torch

from ..gaia_qwen3.int4 import Int4Linear, load_w4
from ..gaia_qwen3.decode import prepare_decode
from ..gaia_slabs.paged import PagedKV


class DraftGraphs:
    """Capture once, sharing only persistent buffers on the backbone stream."""
    def __init__(self, draft, targets):
        self.ids = targets[4].ids
        self.pos = draft.positions[:4].clone()
        self.hidden = draft.kv.new_zeros(1, 1, 2560)
        self.temperature = torch.ones((), device="cuda")
        self.passes = {}
        self.repairs = {}
        stream = targets[1].model.capture_stream
        stream.wait_stream(torch.cuda.current_stream())

        def capture(run):
            graph = torch.cuda.CUDAGraph()
            run()
            with torch.cuda.graph(graph, stream=stream):
                output = run()
            return graph, output

        with torch.cuda.stream(stream):
            self.rope = draft.net.rotary_emb(self.hidden, draft.positions[None])
            norms = [draft.input_layernorm, draft.hidden_norm,
                     draft.post_attention_layernorm, draft.norm_weight]
            layers = [[p.packed, p.scales, p.outputs[(1, p.in_features)]] for p in (
                draft.k_proj, draft.v_proj, draft.q_proj, draft.o_proj,
                draft.gate_proj, draft.up_proj, draft.down_proj, draft.lm_head)]
            for sample in (False, True):
                temp = self.temperature if sample else self.temperature.new_empty(0)
                self.passes[sample] = capture(lambda: load_w4().draft_k_steps_native(
                    self.hidden.view(1, -1), self.ids, self.pos[:3], temp,
                    draft.net.embed_tokens.weight, draft.mapping, draft.positions, draft.kv,
                    *(t[0] for t in self.rope), norms, layers, draft.k_proj.legacy))
            for n in range(1, 5):
                target = targets[1 if n == 1 else 4]

                def repair():
                    inputs = torch.cat((self.hidden, target.fused[:, :n-1]), 1)
                    draft.attend(inputs, target.ids[:, :n], self.pos[:n], project_only=True)

                self.repairs[n], _ = capture(repair)
        torch.cuda.current_stream().wait_stream(stream)

    def propose(self, hidden, current, positions, temperature):
        self.hidden.copy_(hidden)
        self.ids[:, :1].copy_(current)
        self.pos.copy_(positions)
        graph, probs = self.passes[bool(temperature)]
        if temperature:
            self.temperature.fill_(temperature)
        graph.replay()
        return self.ids, probs

    def commit(self, hidden, position, n, proposed):
        if not proposed:
            self.hidden.copy_(hidden)
            self.pos[:1].copy_(position)
        elif n == 1:
            # The first proposal already used the true target hidden state.
            return
        self.repairs[n].replay()


class StagedAppend:
    def __init__(self, cache, pos):
        self.cache, self.pos = cache, pos
        self.kv = cache.local.new_zeros(cache.layers, 2, cache.heads, 4, 128)
        self.queries = torch.empty(cache.layers, cache.heads, len(pos), cache.groups, 128,
                                   device="cuda", dtype=torch.float32)

    def mask(self):
        cache, pos = self.cache, self.pos
        cfg = cache.layout
        local = torch.arange(cfg.anchors+cfg.window, device="cuda")
        valid = local < pos[0]
        replaced = local == cache.slots.index_select(0, pos)[:, None]
        visible = valid & (replaced.int().cumsum(0) == 0)
        spot = torch.arange(cfg.spotlight, device="cuda") < cache.published
        future = torch.arange(4, device="cuda") <= (pos-pos[0])[:, None]
        return torch.cat((visible, spot.expand(len(pos), -1), future), -1).repeat_interleave(
            cache.groups, 0)

    def commit(self, n):
        cache = self.cache
        pos = self.pos[:n]
        src = self.kv[:, :, :, :n]
        cache.local.index_copy_(3, cache.slots.index_select(0, pos), src)
        if cache.mapped is not None:
            cache.mapped.index_copy_(3, pos, src)
        else:
            for i, (k, v) in enumerate(src):
                cache.arena.offload(cache.chart, i, cache.length, k.contiguous(), v.contiguous())
        cache.length += n
        cache.decoded += n
        if cache.decoded % cache.layout.refresh == 0:
            cache.predictor.submit(self.queries[:, :, n-1].contiguous())


class TargetGraph:
    def __init__(self, model, cache, width, draft):
        self.model, self.cache, self.width = model, cache, width
        self.ids = torch.zeros((1, width), device="cuda", dtype=torch.long)
        self.pos = torch.arange(width, device="cuda")
        self.stage = StagedAppend(cache, self.pos) if isinstance(cache, PagedKV) else None
        self.replays = 0
        self.graph = torch.cuda.CUDAGraph()

        def run():
            if self.native_decode:
                if self.stage:
                    cache.predictor.fetch()
                logits, features = self.native_decode()
                return logits[0], features
            with draft.features() if draft else nullcontext() as taps:
                if self.stage:
                    cache.predictor.fetch()
                    h, _ = cache._block(model, self.ids, staged=self.stage)
                    h = model.model.norm(h)
                    logits = model.lm_head(h.expand(1, 4, -1).contiguous())[:, :width]
                else:
                    logits = model(self.ids, cache, self.pos, width).logits
            return logits[0], taps[0] if taps else None

        stream = model.capture_stream
        stream.wait_stream(model.stream)
        if not self.stage:
            cache.capturing = True
            cache.match_verify = True
        layers = [m for m in model.modules() if isinstance(m, Int4Linear)]
        try:
            self.native_decode = prepare_decode(model, cache, self.ids, self.pos, self.stage, draft)
            stream.wait_stream(model.stream)
            for layer in layers:
                layer.matching = True
            with torch.cuda.stream(stream):
                for _ in range(2):
                    run()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.logits, self.fused = run()
        finally:
            for layer in layers:
                layer.matching = False
            if not self.stage:
                cache.capturing = False
                cache.match_verify = False
        model.stream.wait_stream(stream)

    def replay(self, ids):
        if torch.cuda.current_stream() != self.model.stream:
            raise RuntimeError("Wrong CUDA stream")
        if ids.shape != self.ids.shape:
            raise ValueError("Wrong verify width")
        if self.stage:
            self.cache.predictor.publish(replay=True)
        self.pos.copy_(self.cache.step_positions(self.width))
        if ids is not self.ids:
            self.ids.copy_(ids)
        self.graph.replay()
        self.replays += 1
        return self.logits

    def commit(self, n):
        if not 1 <= n <= self.width:
            raise ValueError("Cannot commit beyond the verified prefix")
        if self.stage:
            self.stage.commit(n)
        else:
            # Rejected static slots are outside every causal mask and the
            # next append overwrites them before use.
            self.cache.lengths = [x+n for x in self.cache.lengths]
            self.cache.update_calls += len(self.cache.lengths)
