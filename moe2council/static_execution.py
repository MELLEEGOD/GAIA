"""Bounded Qwen decoding with reusable, request-owned static K/V and input buffers."""

import inspect

import torch
from torch import nn
from transformers.cache_utils import Cache, StaticCache


class BoundedStaticCache(StaticCache):
    """Allocate each KV buffer once; track lengths without scanning GPU tensors."""

    def __init__(self, config, batch_size, max_cache_len, device, dtype):
        # Initialize the base without allocating a second set of static buffers.
        # Newer Transformers cache classes no longer inherit from nn.Module.
        Cache.__init__(self)
        self.max_batch_size, self.max_cache_len = batch_size, max_cache_len
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_heads = config.num_key_value_heads
        self.dtype = dtype
        self.key_cache, self.value_cache = [], []
        shape = (batch_size, self.num_key_value_heads, max_cache_len, self.head_dim)
        for layer in range(config.num_hidden_layers):
            for kind, buffers in (("key", self.key_cache), ("value", self.value_cache)):
                buffer = torch.zeros(shape, device=device, dtype=dtype)
                if isinstance(self, nn.Module):
                    self.register_buffer(f"{kind}_{layer}", buffer, persistent=False)
                buffers.append(buffer)
        self._lengths = [0] * config.num_hidden_layers
        self._start = self._end = 0
        self.positions = torch.arange(max_cache_len, device=device)

    def begin_write(self, length):
        if type(length) is not int or length < 1 or len(set(self._lengths)) != 1:
            raise ValueError("Cache writes require a positive length and synchronized layer positions")
        self._start, self._end = self._lengths[0], self._lengths[0] + length
        if self._end > self.max_cache_len:
            raise ValueError("Static KV cache capacity exceeded")
        return self.positions[self._start:self._end]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        position = (cache_kwargs or {}).get("cache_position")
        expected = self.positions[self._start:self._end]
        if (position is None or position.shape != expected.shape
                or position.data_ptr() != expected.data_ptr()
                or key_states.shape != value_states.shape
                or key_states.shape != (self.max_batch_size, self.num_key_value_heads,
                                       self._end - self._start, self.head_dim)
                or self._lengths[layer_idx] != self._start):
            raise ValueError("Only the runner's bounded, sequential cache writes are supported")
        result = super().update(key_states, value_states, layer_idx, cache_kwargs)
        self._lengths[layer_idx] = self._end
        return result

    def get_seq_length(self, layer_idx=0):
        return self._lengths[layer_idx]

    def reset(self):
        for buffer in self.key_cache + self.value_cache:
            buffer.zero_()
        self._lengths = [0] * len(self.key_cache)
        self._start = self._end = 0


class StaticQwenRunner:
    """Fixed batch, bounded context, greedy decoding; returns CPU tokens only.

    Expert storage and KV/input buffers are static. Stock HF/PyTorch operators
    still use allocator-managed temporaries; this is not an allocation-free graph.
    """

    def __init__(self, council_model, *, max_seq_len=128, batch_size=1, budget=None):
        if type(max_seq_len) is not int or max_seq_len < 2 or type(batch_size) is not int or batch_size < 1:
            raise ValueError("Use a positive batch and max_seq_len >= 2")
        if council_model.config.model_type != "qwen2_moe":
            raise ValueError("The bounded runner supports Qwen2-MoE only")
        if max_seq_len > council_model.config.max_position_embeddings:
            raise ValueError("Context exceeds the model's configured position limit")
        self.model, self.budget = council_model, budget
        gate = next(iter(council_model.blocks.values())).gate.weight
        self.device, self.dtype = gate.device, gate.dtype
        self.max_seq_len, self.batch_size = max_seq_len, batch_size
        if budget is not None:
            budget.require_device(self.device)
            budget.check()
        self.cache = BoundedStaticCache(
            council_model.config, batch_size, max_seq_len, self.device, self.dtype,
        )
        self.tokens = torch.zeros(batch_size, max_seq_len, device=self.device, dtype=torch.long)
        self.mask = torch.zeros_like(self.tokens)
        parameters = inspect.signature(council_model.model.forward).parameters
        self._last_logits_kwargs = {
            name: 1 for name in ("logits_to_keep", "num_logits_to_keep") if name in parameters
        }

    def _check_budget(self, *args):
        if self.budget is not None:
            self.budget.check()

    def run(self, input_ids, *, max_new_tokens=8, attention_mask=None):
        if (input_ids.device.type != "cpu" or input_ids.dtype != torch.long
                or input_ids.ndim != 2 or input_ids.shape[0] != self.batch_size
                or input_ids.shape[1] < 1):
            raise ValueError("Provide nonempty CPU int64 input_ids with the configured fixed batch")
        if (type(max_new_tokens) is not int or max_new_tokens < 1
                or input_ids.shape[1] + max_new_tokens > self.max_seq_len):
            raise ValueError("Prompt plus generation exceeds the fixed context budget")
        if (input_ids < 0).any() or (input_ids >= self.model.config.vocab_size).any():
            raise ValueError("Token IDs exceed the vocabulary")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if (attention_mask.device.type != "cpu" or attention_mask.shape != input_ids.shape
                or not ((attention_mask == 0) | (attention_mask == 1)).all()
                or not attention_mask.any(dim=1).all() or not (attention_mask[:, -1] == 1).all()):
            raise ValueError("Use a CPU binary prompt mask with valid final tokens (left padding)")
        hooks = []
        # The model's fail-fast request lock also protects all runner-owned buffers.
        with self.model._request():
            try:
                self.cache.reset()
                self.tokens.zero_()
                self.mask.zero_()
                length = input_ids.shape[1]
                self.tokens[:, :length].copy_(input_ids)
                self.mask[:, :length].copy_(attention_mask)
                if self.budget is not None:
                    hooks = [self.model.model.register_forward_pre_hook(self._check_budget),
                             self.model.model.register_forward_hook(self._check_budget)]
                start = 0
                for _ in range(max_new_tokens):
                    positions = self.cache.begin_write(length - start)
                    kwargs = dict(
                        input_ids=self.tokens[:, start:length], attention_mask=self.mask,
                        past_key_values=self.cache, cache_position=positions,
                        position_ids=(self.mask.cumsum(-1) - 1).clamp_min(0)[:, start:length],
                        use_cache=True, return_dict=True,
                    )
                    output = self.model.model(**kwargs, **self._last_logits_kwargs)
                    self.tokens[:, length].copy_(output.logits[:, -1].argmax(-1))
                    self.mask[:, length] = 1
                    del output
                    start, length = length, length + 1
                for block in self.model.blocks.values():
                    block._check_interrupt()
                self._check_budget()
                return self.tokens[:, :length].to("cpu", copy=True)
            finally:
                for hook in hooks:
                    hook.remove()
                self.cache.reset()
                self.tokens.zero_()
                self.mask.zero_()
