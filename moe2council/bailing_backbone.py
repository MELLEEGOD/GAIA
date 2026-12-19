"""BailingMoE v2 attention and shared backbone used by profiling and GAIA v8."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm, repeat_kv, rotate_half


class BailingStaticCache:
    """Single-sequence KV arena. Only the position tensor changes on replay."""

    def __init__(self, model, capacity):
        weight, cfg = model.word_embeddings.weight, model.config
        self.capacity, self.length = capacity, 0
        self.positions = torch.arange(capacity, device=weight.device)
        self.position = self.positions[:1].clone()
        self.rope = model.rope(self.positions, weight.dtype)
        self.kv = weight.new_zeros((cfg.num_hidden_layers, 2, 1, cfg.num_key_value_heads, capacity, cfg.head_dim))

    def get_seq_length(self):
        return self.length

    def reset(self):
        self.length = 0

    def update(self, key, value, index, position):
        keys, values = self.kv[index].unbind()
        if position is self.position:
            keys.index_copy_(2, position, key)
            values.index_copy_(2, position, value)
            return keys, values
        end = self.length + key.shape[2]
        keys[:, :, self.length:end].copy_(key)
        values[:, :, self.length:end].copy_(value)
        return keys[:, :, :end], values[:, :, :end]


class BailingAttention(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.index = index
        self.q_heads, self.kv_heads, self.head_dim = (
            config.num_attention_heads, config.num_key_value_heads, config.head_dim)
        self.query_key_value = nn.Linear(config.hidden_size, (self.q_heads + 2 * self.kv_heads) * self.head_dim,
                                         bias=config.use_qkv_bias)
        self.dense = nn.Linear(self.q_heads * self.head_dim, config.hidden_size, bias=config.use_bias)
        self.query_layernorm = Qwen2RMSNorm(self.head_dim, config.rms_norm_eps) if config.use_qk_norm else nn.Identity()
        self.key_layernorm = Qwen2RMSNorm(self.head_dim, config.rms_norm_eps) if config.use_qk_norm else nn.Identity()

    def forward(self, x, position, rope, cache=None):
        b, length, _ = x.shape
        qkv = self.query_key_value(x).view(b, length, self.q_heads + 2 * self.kv_heads, self.head_dim)
        q, k, v = (state.transpose(1, 2) for state in qkv.split((self.q_heads, self.kv_heads, self.kv_heads), dim=2))
        q, k = self.query_layernorm(q), self.key_layernorm(k)
        cos, sin = rope
        rotary_dim = cos.shape[-1]
        q, k = (torch.cat((state[..., :rotary_dim] * cos + rotate_half(state[..., :rotary_dim]) * sin,
                           state[..., rotary_dim:]), dim=-1) for state in (q, k))
        mask = None
        if isinstance(cache, BailingStaticCache):
            k, v = cache.update(k, v, self.index, position)
            if position is cache.position:
                mask = cache.positions[None, :] <= position[:, None]
        elif cache is not None:
            k, v = cache.update(k, v, self.index)
        groups = self.q_heads // self.kv_heads
        if 1 < length < k.shape[-2]:
            mask = torch.arange(k.shape[-2], device=x.device)[None, :] <= position[:, None]
        hidden = F.scaled_dot_product_attention(q, repeat_kv(k, groups), repeat_kv(v, groups),
                                                attn_mask=mask, is_causal=mask is None and length > 1)
        return self.dense(hidden.transpose(1, 2).reshape(b, length, -1))


class BailingMLP(nn.Module):
    def __init__(self, hidden_size, width):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, width, bias=False)
        self.up_proj = nn.Linear(hidden_size, width, bias=False)
        self.down_proj = nn.Linear(width, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class BailingLayer(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.attention = BailingAttention(config, index)
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(config.hidden_size, config.rms_norm_eps)
        width = (config.intermediate_size if index < config.first_k_dense_replace
                 else config.moe_intermediate_size * config.num_shared_experts)
        self.mlp = BailingMLP(config.hidden_size, width)

    def attend(self, hidden, position, rope, cache=None):
        return hidden + self.attention(self.input_layernorm(hidden), position, rope, cache)

    def forward(self, hidden, position, rope, cache=None):
        hidden = self.attend(hidden, position, rope, cache)
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class BailingBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = SimpleNamespace(**config)
        cfg = self.config
        if cfg.model_type != "bailing_moe" or cfg.hidden_act != "silu" or cfg.tie_word_embeddings:
            raise ValueError("Expected the untied SwiGLU BailingMoE v2 backbone")
        self.word_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_token_id)
        self.layers = nn.ModuleList(BailingLayer(cfg, index) for index in range(cfg.num_hidden_layers))
        self.norm = Qwen2RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def get_input_embeddings(self):
        return self.word_embeddings

    def rope(self, positions, dtype):
        cfg = self.config
        kind = (cfg.rope_scaling or {}).get("rope_type", "default")
        if kind not in ("default", "yarn"):
            raise ValueError("Use default or static YaRN RoPE for GAIA v8")
        inv_freq, scaling = ROPE_INIT_FUNCTIONS[kind](cfg, positions.device)
        frequencies = torch.outer(positions.float(), inv_freq)
        angles = torch.cat((frequencies, frequencies), dim=-1)
        return tuple((wave * scaling).to(dtype) for wave in (angles.cos(), angles.sin()))

    def forward(self, input_ids=None, *, inputs_embeds=None, cache=None, decode=False):
        """Return last-position logits, with contiguous positions for the full prefix."""
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids or inputs_embeds")
        embeddings = self.word_embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        if embeddings.ndim != 3 or not embeddings.shape[1] or embeddings.shape[2] != self.config.hidden_size:
            raise ValueError("Expected nonempty [batch, tokens, hidden_size] embeddings")
        start = cache.get_seq_length() if cache is not None else 0
        end = start + embeddings.shape[1]
        if isinstance(cache, BailingStaticCache):
            if embeddings.shape[0] != 1 or end > cache.capacity or (decode and end != start + 1):
                raise ValueError("Invalid static KV batch or sequence length")
            if decode:
                position = cache.position
                rope = tuple(table.index_select(0, position) for table in cache.rope)
            else:
                position = cache.positions[start:end]
                rope = tuple(table[start:end] for table in cache.rope)
        else:
            position = torch.arange(start, end, device=embeddings.device)
            rope = self.rope(position, embeddings.dtype)
        for layer in self.layers:
            embeddings = layer(embeddings, position, rope, cache)
        if isinstance(cache, BailingStaticCache) and not decode:
            cache.length = end
        return self.lm_head(self.norm(embeddings[:, -1:]))

    def next_token_logits(self, embeddings, cache):
        return self(inputs_embeds=embeddings, cache=cache)
