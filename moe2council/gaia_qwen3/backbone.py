"""Qwen3-4B with tied FP16 embeddings and weight-only INT4 projections."""
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer, GenerationConfig, Qwen3Config, Qwen3Model
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from .int4 import Int4Linear
from . import prefill


def sampling_defaults(enable_thinking=False):
    if type(enable_thinking) is not bool:
        raise ValueError("enable_thinking must be boolean")
    return dict(temperature=0.6 if enable_thinking else 0.7,
                top_p=0.95 if enable_thinking else 0.8, top_k=20)


class Qwen3Backbone(nn.Module):
    """One compute stream. Publish {layer: (A[rank,H], B[H,rank])} between tokens."""
    sampling_defaults = staticmethod(sampling_defaults)
    deep_active = False
    deep_training = None

    def reserve_deep(self):
        """Allocate once, before constructing any decoder graphs."""
        c = self.config
        for name, width in (("deep_a", c.intermediate_size), ("deep_b", c.hidden_size)):
            self.register_buffer(name, self.down_a.new_zeros(c.num_hidden_layers, 8, width),
                                 persistent=False)
        for i, layer in enumerate(self.model.layers):
            layer.mlp.down_proj.register_forward_hook(self._deep_delta(i), prepend=True)

    def _deep_delta(self, i):
        def apply(module, args, output):
            if self.deep_training is not None:
                a, b = self.deep_training
                if a is None:
                    return output
                left, right = a[i].half(), b[i].half()
            else:
                left, right = self.deep_a[i], self.deep_b[i]
            x = args[0].reshape(-1, left.size(1))
            return torch.addmm(output.reshape(len(x), -1), x @ left.T, right).view_as(output)
        return apply

    @torch.inference_mode()
    def set_deep(self, pair):
        if torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Publish on the owning CUDA stream")
        if pair is None:
            self.deep_b.zero_()
            self.deep_a.zero_()
        else:
            buffers = (self.deep_a, self.deep_b)
            if len(pair) != 2 or any(src.shape != dst.shape or src.dtype != torch.half
                                     or not src.isfinite().all() for src, dst in zip(pair, buffers)):
                raise ValueError("Invalid deep adapter")
            for src, dst in zip(pair, buffers):
                dst.copy_(src)
        self.deep_active = pair is not None
        self.revision += 1

    def __init__(self, cache_dir=".model-cache/hub", rank=8):
        super().__init__()
        if type(rank) is not int or rank < 1:
            raise ValueError("Expected positive residual rank")
        path = Path(snapshot_download("Qwen/Qwen3-4B", cache_dir=cache_dir, local_files_only=True))
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.generation_config = GenerationConfig.from_pretrained(path)
        c = self.config = Qwen3Config.from_pretrained(path)
        if (c.model_type, c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads,
            c.head_dim, c.hidden_size, c.hidden_act, c.tie_word_embeddings, c.rope_scaling,
            c.use_sliding_window) != ("qwen3", 36, 32, 8, 128, 2560, "silu", True, None, False):
            raise ValueError("Unexpected Qwen3-4B architecture")
        c._attn_implementation = "sdpa"
        with torch.device("meta"):
            self.model = Qwen3Model(c)
            self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
        self.model.rotary_emb = Qwen3RotaryEmbedding(c, device="cuda")
        # Stream a matrix at a time. Never instantiate a dense checkpoint on GPU.
        for shard in sorted(path.glob("model-*.safetensors")):
            with safe_open(shard, framework="pt") as f:
                for name in f.keys():
                    mod, _, attr = name.rpartition(".")
                    target = self.get_submodule(mod)
                    matrix = f.get_tensor(name)
                    if matrix.shape != getattr(target, attr).shape:
                        raise ValueError(f"Invalid weight shape for {name}")
                    if isinstance(target, nn.Linear):
                        self.set_submodule(mod, Int4Linear(matrix))
                    else:
                        setattr(target, attr, nn.Parameter(matrix.to("cuda", torch.float16), False))
        self.lm_head.weight = self.model.embed_tokens.weight
        tensors = [*self.parameters(), *self.buffers()]
        if any(not t.is_cuda for t in tensors):
            raise ValueError("Incomplete local Qwen3 checkpoint")
        self.weight_bytes = sum(t.nbytes for t in tensors)
        if self.weight_bytes > 2.6 * 2**30:
            raise MemoryError("INT4 weight budget exceeded")
        self.stream = torch.cuda.current_stream()
        # cuBLAS retains workspace per stream across decoder replacements.
        self.capture_stream = torch.cuda.Stream()
        self.revision = 0
        shape = (c.num_hidden_layers, 2, rank, c.hidden_size)
        self.host = torch.zeros(shape, pin_memory=True, dtype=torch.float16)
        self.host_ranks = torch.zeros(shape[0], pin_memory=True, dtype=torch.int32)
        self.register_buffer("ring_ranks", torch.zeros_like(self.host_ranks, device="cuda"),
                             persistent=False)
        self.register_buffer("factors", torch.zeros_like(self.host, device="cuda"), persistent=False)
        # The final ring may take its input after SwiGLU instead of before it.
        # The two placements share B and exactly one A is live at a time.
        self.down_host = torch.zeros(rank, c.intermediate_size, pin_memory=True, dtype=torch.half)
        self.register_buffer("down_a", torch.zeros_like(self.down_host, device="cuda"), persistent=False)
        self.model.layers[-1].mlp.down_proj.register_forward_hook(self._down_delta)
        self.published = torch.cuda.Event()
        for i, layer in enumerate(self.model.layers):
            layer.mlp.register_forward_hook(self._residual(i))
        self.eval()
        torch.cuda.empty_cache()

    def _down_delta(self, module, args, output):
        if self.deep_training is not None:
            return output
        x = args[0].flatten(0, 1)
        return torch.addmm(output.flatten(0, 1), x @ self.down_a.T,
                           self.factors[-1, 1]).view_as(output)

    def _residual(self, index):
        def apply(module, args, output):
            a, bt = self.factors[index].unbind()
            x = args[0].flatten(0, 1)
            return torch.addmm(output.flatten(0, 1), x @ a.T, bt).view_as(output)
        return apply

    @torch.inference_mode()
    def attach_ring(self, ring_spec):
        if torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Publish on the owning CUDA stream")
        self.published.synchronize()
        self.host.zero_()
        self.host_ranks.zero_()
        self.down_host.zero_()
        for index, (a, b) in ring_spec.items():
            if type(index) is not int or not 0 <= index < len(self.host):
                raise ValueError("Invalid ring layer")
            dst = self.host[index]
            left = (self.down_host if index == len(self.host)-1 and a.ndim == 2
                    and a.size(1) == self.down_host.size(1) else dst[0])
            if (a.ndim != 2 or not 0 < a.size(0) <= dst.size(1) or
                    a.size(1) != left.size(1) or b.shape != (dst.size(2), len(a))):
                raise ValueError("Invalid low-rank factors")
            left[:len(a)].copy_(a)
            self.host_ranks[index] = -len(a) if left is self.down_host else len(a)
            dst[1, :len(a)].copy_(b.T)
            if not torch.isfinite(dst).all() or not torch.isfinite(left).all():
                raise ValueError("Nonfinite FP16 factors")
        self.down_a.copy_(self.down_host, non_blocking=True)
        self.factors.copy_(self.host, non_blocking=True)
        self.ring_ranks.copy_(self.host_ranks, non_blocking=True)
        self.published.record(self.stream)
        self.revision += 1

    def hot_attach_experts(self, delta_w):
        self.attach_ring(delta_w)

    @torch.inference_mode()
    def publish_staged(self, arena, stage, master):
        """Inter-token replacement of the reserved final MLP residual."""
        if torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Publish on the owning CUDA stream")
        if (master.shape != self.host[-1].shape or master.dtype != torch.float16
                or master.is_cuda or not torch.isfinite(master).all()):
            raise ValueError("Invalid staged adapter master")
        arena.patch(self.factors[-1], stage)
        self.ring_ranks[-1].fill_(master.size(1))
        self.published.record(self.stream)
        self.host[-1].copy_(master)
        self.host_ranks[-1] = master.size(1)
        self.revision += 1

    def detach_ring(self):
        self.attach_ring({})

    unload_council = detach_ring

    @torch.inference_mode()
    def prefill_embeds(self, inputs_embeds, past_key_values, num_logits_to_keep=1, *,
                       return_last_hidden_positions: list[int] | None = None):
        cache = past_key_values
        self.validate_embeds(inputs_embeds, cache.capacity - cache.get_seq_length())
        return self(inputs_embeds, cache, cache.step_positions(inputs_embeds.size(1)),
                    num_logits_to_keep, return_last_hidden_positions=return_last_hidden_positions)

    def validate_embeds(self, x, available):
        if (not isinstance(x, torch.Tensor) or x.ndim != 3 or x.size(0) != 1
                or x.size(2) != self.config.hidden_size or not 0 < x.size(1) <= available
                or x.dtype != torch.float16 or x.device != self.model.embed_tokens.weight.device
                or not x.is_contiguous() or any(not t.isfinite().all() for t in x.split(512, 1))):
            raise ValueError("Expected finite contiguous device FP16 [1,S,2560] within cache capacity")

    @torch.inference_mode()
    def forward(self, input_ids, past_key_values, cache_position, num_logits_to_keep=1,
                use_cache=True, return_dict=True, *, return_last_hidden_positions=None):
        cache = past_key_values
        collect = None
        positions = return_last_hidden_positions
        if positions is not None:
            n = input_ids.size(1)
            if (input_ids.ndim != 3 or not isinstance(positions, list) or not positions
                    or any(type(i) is not int or not -n <= i < n for i in positions)):
                raise ValueError("Expected hidden positions within the appended embeddings")
            indices = [i % n for i in positions]
            selected = [None] * len(indices)

            def collect(h, offset):
                for j, i in enumerate(indices):
                    if offset <= i < offset + h.size(1):
                        selected[j] = h[0, i-offset].clone()

        def result(logits):
            out = SimpleNamespace(logits=logits, past_key_values=cache)
            if collect is not None:
                out.last_hidden_states = self.model.norm(torch.stack(selected))
            return out

        if hasattr(cache, "forward_paged"):
            return result(cache.forward_paged(self, input_ids, cache_position, num_logits_to_keep,
                                              collect_hidden=collect))
        # Bound prefill workspace even for long prompts. Only project requested rows.
        outputs = []
        remaining = input_ids.size(1)
        fast = (not cache.capturing and prefill.enabled(self, remaining)
                and cache_position.data_ptr() == cache.step_positions(remaining).data_ptr())
        chunk = prefill.chunks(remaining, fast)
        for ids, pos in zip(input_ids.split(chunk, 1), cache_position.split(chunk)):
            if fast and len(pos) >= 5:
                h = prefill.block(self, cache, ids)
            else:
                h = prefill.embeddings(self.model, ids)
                rope = self.model.rotary_emb(h, pos[None])
                end = cache.capacity if cache.capturing else cache.get_seq_length() + len(pos)
                mask = (cache.positions[:end] <= pos[:, None])[None, None]
                for layer in self.model.layers:
                    h = layer(h, attention_mask=mask, past_key_value=cache,
                              cache_position=pos, position_embeddings=rope, use_cache=True)[0]
            if collect is not None:
                collect(h, n-remaining)
            remaining -= len(pos)
            keep = num_logits_to_keep - remaining
            if keep > 0:
                normalized = self.model.norm(h[:, -keep:])
                if getattr(cache, "match_verify", False) and normalized.size(1) == 1:
                    outputs.append(self.lm_head(normalized.expand(1, 4, -1).contiguous())[:, :1])
                else:
                    outputs.append(self.lm_head(normalized))
        return result(outputs[0] if len(outputs) == 1 else torch.cat(outputs, 1))
