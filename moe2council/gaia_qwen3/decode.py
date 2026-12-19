"""Bind one fixed-width target graph to the model and its KV storage."""
import os

import torch

from .int4 import load_w4


def native_weights(model):
    weights = []
    for layer in model.model.layers:
        attn, mlp = layer.self_attn, layer.mlp
        row = [layer.input_layernorm.weight, layer.post_attention_layernorm.weight,
               attn.q_norm.weight, attn.k_norm.weight]
        for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj,
                     mlp.gate_proj, mlp.up_proj, mlp.down_proj):
            if not proj.native:
                return None
            row.extend((proj.packed, proj.scales))
        weights.append(row)
    return weights


def prepare_decode(model, cache, ids, pos, stage=None, draft=None):
    if os.getenv("GAIA_FUSED_DECODE") == "0":
        return None
    weights = native_weights(model)
    if weights is None:
        return None

    m = ids.size(1)
    capacity = cache.capacity
    net = model.model
    embed = net.embed_tokens.weight
    if not hasattr(cache, "decode_rope"):
        phase = cache.positions.float()[:, None] * net.rotary_emb.inv_freq
        cache.decode_rope = torch.cat((phase.cos(), phase.sin()), -1)

    def scratch(cols):
        return embed.new_empty(m, cols)

    args = dict(h=scratch(2560), x=scratch(2560), q=scratch(4096), k=scratch(1024),
                v=scratch(1024), context=scratch(4096), delta=scratch(2560),
                gate=scratch(9728), up=scratch(9728), norm=net.norm.weight,
                factors=model.factors, down=model.down_a, active=model.ring_ranks,
                pos=pos, rope=cache.decode_rope)
    banks = []
    if hasattr(model, "deep_a"):
        args.update(deep_a=model.deep_a, deep_b=model.deep_b)
    length = capacity
    if stage is None:
        for key, value in zip(cache.keys, cache.values):
            banks.extend((key.storage(), value.storage()))
    else:
        args.update(staged=stage.kv, queries=stage.queries, slots=cache.slots,
                    published=cache.published, local=cache.local, spot=cache.spot)
        length = cache.local.size(3) + cache.spot.size(3) + 4
        tail = cache.predictor.tail
        if tail is not None:
            args.update(tail=tail.kv, bias=tail.log_weight)
            length += tail.size
    args["partials"] = torch.empty(m, 32, (length+63)//64, 132, device=embed.device,
                                   dtype=torch.float32)
    if m == 4:
        args["workspace"] = scratch(9728)
    if draft:
        args["taps"] = scratch(3*2560).unsqueeze(0)
    plan = load_w4().Decode(args, weights, banks, capacity, model.config.rms_norm_eps)
    flat_ids = ids.view(-1)
    normalized = args["x"]
    pad = m == 1 and (stage is not None or draft is not None or getattr(cache, "match_verify", False))
    head_input = embed.new_empty(4, 2560) if pad else normalized
    logits = embed.new_empty(head_input.size(0), embed.size(0))
    result = logits[:m].unsqueeze(0)
    features = scratch(2560).unsqueeze(0) if draft else None
    head_weight = embed.T

    def run():
        torch.index_select(embed, 0, flat_ids, out=args["h"])
        plan.forward_decode_native()
        if draft:
            draft.fc.project(args["taps"], draft.fc.packed, draft.fc.scales, features,
                             True, False, draft.fc.workspace)
        if pad:
            head_input.copy_(normalized)
        torch.mm(head_input, head_weight, out=logits)
        return result, features

    return run
