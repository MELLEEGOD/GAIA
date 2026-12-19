"""Batch-one K=3 EAGLE-3 with a committed prefix and a pending token."""
from contextlib import nullcontext
from dataclasses import dataclass
import math
import os

import torch

from .eagle import Eagle3
from .graphs import DraftGraphs, TargetGraph
from ..gaia_qwen3.runtime import StaticKV
from ..gaia_slabs.paged import PagedKV


@dataclass
class AcceptanceGate:
    alpha: float = 1.
    skip: int = 0

    def draft(self):
        if not self.skip:
            return True
        self.skip -= 1
        return False

    def observe(self, accepted):
        self.alpha = .75*self.alpha+.25*accepted/3
        self.skip = 4 if self.alpha < .55 else 0


def draw(prob):
    return (prob/torch.empty_like(prob).exponential_()).argmax(-1)


def verify(logits, ids, probs, mapping, temperature):
    """Emit the accepted prefix followed by one correction or bonus token."""
    if not temperature:
        tokens = logits.argmax(-1)
        accept = tokens[:-1] == ids[0, 1:]
    else:
        p = (logits.float()/temperature).softmax(-1)
        if not probs:
            return [int(draw(p[0]))], 0
        q = torch.zeros_like(p[:-1])
        q.index_copy_(1, mapping, torch.stack(probs))
        index = ids[0, 1:, None]
        keep = p[:-1].gather(1, index)/q.gather(1, index)
        accept = torch.rand_like(keep).flatten() < keep.flatten()
        # Exponential races do not need a normalized residual distribution.
        corrected = draw((p[:-1]-q).clamp_min_(0))
        tokens = torch.cat((torch.where(accept, ids[0, 1:], corrected), draw(p[-1:])))
    result = torch.cat((tokens, accept.long())).tolist()
    accepted = 0
    for flag in result[len(logits):]:
        if not flag:
            break
        accepted += 1
    return result[:accepted+1], accepted


class SpeculativeDecoder:
    """Own one session on the backbone stream. Capture before ingesting KV."""
    @torch.inference_mode()
    def __init__(self, model, capacity=4096, *, slabs=None, speculative=True, paged_cache=None):
        if not 16 <= capacity <= 32768 or capacity%16:
            raise ValueError("Use a multiple of 16 through 32768")
        if torch.cuda.current_stream() != model.stream:
            raise RuntimeError("Use the owning stream")
        self.model = model
        self.eos = model.generation_config.eos_token_id
        if isinstance(self.eos, int):
            self.eos = [self.eos]
        self.owns_cache = paged_cache is None
        if paged_cache is not None:
            if (slabs or paged_cache.model is not model or paged_cache.capacity != capacity
                    or paged_cache.length):
                raise ValueError("Expected an empty paged cache for this model and capacity")
            paged_cache.check_stream()
            slabs = paged_cache.layout
        budget = (9 << 29) - (slabs.arena_bytes if slabs else 0)
        if slabs and slabs.magicpig:
            budget -= 36*4096*min(2048, capacity)
        kv = 0 if slabs else 36*4096*capacity
        if torch.cuda.memory_allocated()+kv+(capacity*4096+(128<<20) if speculative else 0)+(512<<20)>budget:
            raise MemoryError("Insufficient Phase 4A workspace")
        if paged_cache is not None:
            self.cache = paged_cache
        elif slabs:
            self.cache = PagedKV(model, capacity, slabs)
            self.cache.local.zero_()
            self.cache.spot.zero_()
        else:
            self.cache = StaticKV(model.config, capacity, 16, device="cuda",
                                  dtype=torch.half, backend="torch")
        self.draft = Eagle3(model, capacity) if speculative else None
        torch.cuda.empty_cache()
        self.graphs = {m: TargetGraph(model, self.cache, m, self.draft)
                       for m in ((1, 4) if speculative else (1,))}
        self.native = None
        if self.draft and self.draft.k_proj.native and os.getenv("GAIA_FUSED_DRAFT") != "0":
            self.native = DraftGraphs(self.draft, self.graphs)
        self.gate = AcceptanceGate()
        self.history = []

    @torch.inference_mode()
    def prefill(self, ids, *, prefix=0, temperature=0., reset_gate=True, features=None, mask=None):
        if ids.ndim != 2:
            raise ValueError("Expected token IDs")
        return self._prefill(ids, prefix, temperature, reset_gate, features, mask)

    @torch.inference_mode()
    def prefill_embeds(self, inputs_embeds, *, prefix=0, temperature=0., reset_gate=True,
                       features=None, mask=None, return_last_hidden_positions: list[int] | None = None):
        """Return selected normalized rows when requested, leaving decode ready as usual."""
        self.model.validate_embeds(inputs_embeds, self.cache.capacity - prefix)
        return self._prefill(inputs_embeds, prefix, temperature, reset_gate, features, mask,
                             return_last_hidden_positions)

    def _prefill(self, ids, prefix, temperature, reset_gate, features, mask, positions=None):
        cache = self.cache
        if not 0 <= prefix <= cache.get_seq_length() or (prefix and self.draft and features is None):
            raise ValueError("Expected a committed prefix with matching draft features")
        if ids.size(0)!=1 or not ids.size(1) or not math.isfinite(temperature) or temperature<0:
            raise ValueError("Invalid prompt or temperature")
        if isinstance(cache, PagedKV):
            cache.rewind(prefix)
        else:
            cache.lengths = [prefix]*len(cache.lengths)
        if reset_gate:
            self.gate = AcceptanceGate()
        self.history.clear()
        with self.draft.features() if self.draft else nullcontext() as fused:
            output = self.model(ids, cache, cache.step_positions(ids.size(1)),
                                return_last_hidden_positions=positions)
            logits = output.logits[0, -1]
        if self.draft:
            self.hidden = self.draft.seed(fused, ids, prefix, features)
        self.last_decode_logits = logits[None]
        if mask is not None:
            logits = mask(logits)
        pick = draw((logits.float()/temperature).softmax(0)) if temperature else logits.argmax()
        self.current = pick.view(1, 1)
        return int(pick) if positions is None else output.last_hidden_states

    @torch.inference_mode()
    def step(self, temperature=0., *, speculate=True, remaining=4, mask=None, barriers=()):
        if not math.isfinite(temperature) or temperature < 0 or remaining < 1:
            raise ValueError("Invalid sampling options")
        cache, draft = self.cache, self.draft
        start = cache.get_seq_length()
        propose = (mask is None and speculate and draft and start+4<=cache.capacity and remaining>1
                   and self.gate.draft())
        ids, probs = self.current, []
        if propose and self.native:
            ids, probs = self.native.propose(self.hidden, ids, cache.positions[start-1:start+3], temperature)
        elif propose:
            ids, probs = draft.propose(self.hidden, ids, cache.positions[start-1:start+2], temperature)
        graph = self.graphs[ids.size(1)]
        logits = graph.replay(ids)
        if mask is not None:
            logits = mask(logits)
        tokens, accepted = verify(logits, ids, probs, draft.mapping if draft else None, temperature)
        if propose:
            self.gate.observe(accepted)
        if isinstance(cache, PagedKV):
            # Never let a verification batch skip a spotlight refresh.
            remaining = min(remaining, cache.layout.refresh-cache.decoded%cache.layout.refresh)
        for j, token in enumerate(tokens):
            if token in self.eos or token in barriers:
                remaining = min(remaining, j+1)
                break
        tokens = tokens[:remaining]
        n = len(tokens)
        graph.commit(n)
        if draft:
            # Replace predicted hidden states with target features. Draft KV
            # at t consumes the target state at t and the embedding at t+1.
            if self.native:
                self.native.commit(self.hidden, cache.positions[start-1:start], n, propose)
            else:
                inputs = torch.cat((self.hidden, graph.fused[:, :n-1]), 1)
                draft.attend(inputs, ids[:, :n], cache.positions[start-1:start-1+n], project_only=True)
            self.hidden = graph.fused[:, n-1:n].clone()
        self.history.append((graph.width, accepted, self.gate.alpha, n))
        self.current = ids.new_full((1, 1), tokens[-1])
        return tokens

    def decode(self, limit, temperature=0., *, speculate=True):
        tokens = []
        while len(tokens)<limit:
            tokens.extend(self.step(temperature, speculate=speculate, remaining=limit-len(tokens)))
            if tokens[-1] in self.eos:
                break
        return tokens

    def close(self):
        self.native = None
        if self.owns_cache and isinstance(self.cache, PagedKV):
            self.cache.predictor.close()
        self.graphs.clear()
