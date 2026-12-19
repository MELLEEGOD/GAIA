"""Idle two-hop graph consolidation, without appending dreams to live KV."""
from itertools import combinations
import time
from uuid import uuid4

import torch

from ..gaia_control.confidence import ExpertPatch
from ..gaia_control.protocols import HandoffManifest
from ..gaia_control.ring_graph import cosine
from .experts import chat
from .nrem import adapter_path, fit, projection, save_adapter


def dream_pair(rings, domains=None):
    """Prefer a strong shared neighbor and recently active endpoints."""
    best = None
    for a, b in combinations((k for k in rings if rings[k].reasoning), 2):
        if domains is not None and domains[a] == domains[b]:
            continue
        left, right = rings[a], rings[b]
        if b in left.outgoing or a in right.outgoing:
            continue
        for neighbor in left.outgoing.keys() & right.outgoing.keys() & rings.keys():
            support = left.outgoing[neighbor].weight * right.outgoing[neighbor].weight
            priority = support * (1 + left.decay_score + right.decay_score)
            best = max(best or (priority, a, b), (priority, a, b))
    return best[1:] if best else None


def closest_expert(control, ring):
    vec = control.graph.users[control.user_id][ring].centroid
    return max(control.metadata.experts, key=lambda e: cosine(e.signature_vec, vec))


def assemble(control, a, b):
    """Use the same Unified Council projection and restrict residency to the pair."""
    rings = control.graph.users[control.user_id]
    experts = control.metadata.experts
    left, right = rings[a].centroid, rings[b].centroid

    first, second = closest_expert(control, a), closest_expert(control, b)
    if first.domain == second.domain:
        raise ValueError("Expected a cross-domain pair")
    query = [x+y for x, y in zip(left, right)]
    manifest = HandoffManifest(schema_version="1.0", handoff_uuid=str(uuid4()),
        timestamp=time.time(), user_id=control.user_id, source_ring_id=a, target_ring_id=b,
        context_window_mapping={"dream": [0, 0]}, parent_summary_embedding=left,
        council_prob_vectors={"core": [float(e == first) for e in experts]},
        novelty_score=min(1., max(0., 1-cosine(left, right))), backlinks=[a],
        expert_metadata=control.metadata, project_file_refs=[])
    council = control.model.council
    try:
        patch = council.select_completion(manifest, query).result()
        ids = (first.expert_id, second.expert_id)
        if not set(ids).issubset(patch.ids):
            raise ValueError("Missing dream expert")
        control.model.attach_ring(control.store.prefetch(ExpertPatch(ids, {})))
    finally:
        council.unload_council()
    return first.domain, second.domain


@torch.inference_mode()
def tick(sleep, *, max_tokens=24, preserve=()):
    """Call between turns. Keep the active ring's factors and KV intact."""
    c, cache, model = sleep.control, sleep.cache, sleep.model
    cache.check_stream()
    if sleep.pending is not None:
        return None
    rings = c.graph.users[c.user_id]
    pair = dream_pair(rings, {k: closest_expert(c, k).domain for k in rings})
    if pair is None:
        sleep.prune(preserve)
        return None
    a, b = pair
    saved = model.factors.cpu()
    down = model.down_a.cpu()
    try:
        left, right = assemble(c, a, b)
        prompt = chat(model.tokenizer,
            f"Give one short sentence explaining how {left} helps with {right}.")
        if not 1 <= max_tokens <= 64 - prompt.size(1):
            raise ValueError("Dream exceeds the readout window")
        ids = prompt
        targets, tokens = [], []
        for _ in range(max_tokens):
            if sleep.checkpoint:
                sleep.checkpoint()
            states = tuple(t[-1:] for t in cache.readout(ids))
            logits = projection(model, states, model.factors[-1])
            targets.append(logits)
            token = int(logits.argmax())
            if token in c.engine.config.eos_token_ids:
                break
            tokens.append(token)
            ids = torch.cat((ids, ids.new_tensor([[token]])), dim=1)
        if not tokens:
            raise RuntimeError("Empty trajectory")
        model.detach_ring()
        start = prompt.size(1)-1
        states = tuple(t[start:start+len(targets)] for t in cache.readout(ids))
        result = fit(model, states, torch.cat(targets), steps=sleep.steps, lti=sleep.lti, checkpoint=sleep.checkpoint)
    finally:
        spec = {i: (a0, bt.T) for i, (a0, bt) in enumerate(saved) if a0.any()}
        if down.any():
            spec[len(saved)-1] = down, saved[-1, 1].T
        model.attach_ring(spec)
    if sleep.checkpoint:
        sleep.checkpoint()
    path = adapter_path(sleep.directory, c.user_id, a, b)
    save_adapter(path, result)
    c.graph.record(c.user_id, b, rings[b].centroid, a)
    sleep.prune(preserve)
    return pair, model.tokenizer.decode(tokens), path, result
