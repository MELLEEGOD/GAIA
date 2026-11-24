"""Inference-only stateful routing and request lifetime management."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import threading

import torch
from torch import nn
from torch.nn import functional as F

from .bridge import RegionBridge
from .clusters import ExpertClusters
from .council import CouncilRing
from .memory_paging import KVPageIndex


class RoutingInterrupted(RuntimeError):
    """Cooperative cancellation at a token/expert execution boundary."""


@dataclass
class RoutingState:
    context: torch.Tensor
    anchor: torch.Tensor
    probabilities: torch.Tensor
    active_regions: torch.Tensor
    evaluations: torch.Tensor


class ScopeTracker:
    """Compare a running context with the context of the last council decision."""

    def __init__(self, divergence_threshold: float = 0.35, context_decay: float = 0.9):
        if not 0 < divergence_threshold <= 2:
            raise ValueError("divergence_threshold must be in (0, 2]")
        if not 0 <= context_decay < 1:
            raise ValueError("context_decay must be in [0, 1)")
        self.divergence_threshold = divergence_threshold
        self.context_decay = context_decay

    def observe(
        self, state: RoutingState, hidden: torch.Tensor, valid: torch.Tensor,
    ) -> torch.Tensor:
        candidate = self.context_decay * state.context + (1 - self.context_decay) * hidden.float()
        state.context = torch.where(valid[:, None], candidate, state.context)
        distance = 1 - F.cosine_similarity(state.context, state.anchor, dim=-1, eps=1e-8)
        # Equal zero vectors have no directional change.
        distance = torch.where((state.context == state.anchor).all(dim=-1), 0.0, distance)
        return valid & (distance > self.divergence_threshold)


class CouncilMoEBlock(nn.Module):
    """Replacement for the Transformers 4.x Mixtral sparse MoE block.

    The original gate ranks experts *within* each selected region. The council
    owns region selection, and the bridge fuses at most two regional outputs.
    """

    def __init__(
        self, original: nn.Module, clusters: ExpertClusters, *,
        num_nodes: int = 6, divergence_threshold: float = 0.35,
        context_decay: float = 0.9, collaboration_ratio: float = 0.8,
        return_router_logits: bool = True, dictionary_pages: KVPageIndex | None = None,
    ):
        super().__init__()
        clusters.validate(len(original.experts))
        self.experts = original.experts
        self.gate = original.gate
        self.top_k = getattr(original, "top_k", getattr(original.gate, "top_k", None))
        if type(self.top_k) is not int or not 1 <= self.top_k <= len(self.experts):
            raise ValueError("The MoE gate must declare a valid top_k")
        self.norm_topk_prob = getattr(original, "norm_topk_prob", getattr(original.gate, "norm_topk_prob", True))
        if not return_router_logits and self.top_k == 1:
            self.norm_topk_prob = False  # DeepSeek only renormalizes multi-expert dispatch.
        self.scoring_func = getattr(original.gate, "scoring_func", "softmax")
        if self.scoring_func not in ("softmax", "sigmoid"):
            raise ValueError("Unsupported local gate scoring function")
        if getattr(original.gate, "topk_method", "greedy") != "greedy":
            raise ValueError("Grouped/biased DeepSeek routers require a dedicated adapter")
        self.routing_scale = getattr(original.gate, "routed_scaling_factor", 1.0)
        self.return_router_logits = return_router_logits
        self.shared_expert = getattr(original, "shared_expert", getattr(original, "shared_experts", None))
        self.shared_expert_gate = getattr(original, "shared_expert_gate", None)
        self.clusters = clusters
        self.council = CouncilRing(self.gate.weight.shape[1], len(clusters.groups), num_nodes)
        self.council.to(device=self.gate.weight.device, dtype=self.gate.weight.dtype)
        self.bridge = RegionBridge(collaboration_ratio)
        self.scope = ScopeTracker(divergence_threshold, context_decay)
        self.state: RoutingState | None = None
        self.token_mask: torch.Tensor | None = None
        self.dictionary_pages = dictionary_pages
        self.expert_pool = None
        self.shared_expert_pool = None
        self.interrupt_event: threading.Event | None = None

    def _apply(self, fn, recurse=True):
        if self.expert_pool is None and self.shared_expert_pool is None:
            return super()._apply(fn, recurse=recurse)
        # Keep CPU masters out of device placement; pool storage is already placed.
        offline = {}
        if self.expert_pool is not None:
            offline["experts"] = self._modules.pop("experts")
        if self.shared_expert_pool is not None:
            offline["shared_expert"] = self._modules.pop("shared_expert")
        try:
            return super()._apply(fn, recurse=recurse)
        finally:
            self._modules.update(offline)

    def attend_dictionary(self, query, keys, values, *, key_valid=None):
        if self.dictionary_pages is None or self.state is None:
            raise RuntimeError("Dictionary reads require a page directory and an active routing request")
        return self.dictionary_pages.attention(
            query, keys, values, self.state.active_regions, key_valid=key_valid,
        )

    def _check_interrupt(self):
        if self.interrupt_event is not None and self.interrupt_event.is_set():
            raise RoutingInterrupted("Council request interrupted")

    def reset(self) -> None:
        self.state = None
        self.token_mask = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Council routing is inference-only; use the converted wrapper")
        batch, length, hidden_size = hidden_states.shape
        valid = self.token_mask
        if valid is None or tuple(valid.shape) != (batch, length):
            raise RuntimeError("Routing requires the request's token mask")
        valid = valid.to(hidden_states.device)
        if self.state is None:
            counts = valid.sum(dim=1, keepdim=True)
            if (counts == 0).any():
                raise ValueError("Each prompt must contain at least one unmasked token")
            context = (hidden_states.float() * valid.unsqueeze(-1)).sum(dim=1) / counts
            probabilities = self.council(context.to(hidden_states.dtype))
            self.state = RoutingState(
                context, context.clone(), probabilities, self.bridge.select(probabilities),
                torch.ones(batch, device=hidden_states.device, dtype=torch.long),
            )
        state = self.state
        if state.context.shape != (batch, hidden_size):
            raise RuntimeError("Batch shape changed during a routing request")
        outputs, router_logits = [], []
        for step in range(length):
            self._check_interrupt()
            token = hidden_states[:, step]
            changed = self.scope.observe(state, token, valid[:, step])
            if changed.any():
                probabilities = self.council(state.context[changed].to(token.dtype))
                state.probabilities[changed] = probabilities
                state.active_regions[changed] = self.bridge.select(probabilities)
                state.anchor[changed] = state.context[changed]
                state.evaluations[changed] += 1
            regional = token.new_zeros(batch, len(self.clusters.groups), hidden_size)
            dispatch = torch.zeros(batch, len(self.experts), device=token.device, dtype=torch.float32)
            local_logits = F.linear(token, self.gate.weight, getattr(self.gate, "bias", None)).float()
            if self.scoring_func == "softmax":
                local_scores = local_logits if self.norm_topk_prob else local_logits.log_softmax(-1)
            else:
                local_scores = F.logsigmoid(local_logits)
            region_weights = self.bridge.weights(state.probabilities, state.active_regions)
            for region, group in enumerate(self.clusters.groups):
                rows = torch.where(state.active_regions[:, region] & valid[:, step])[0]
                if rows.numel() == 0:
                    continue
                indices = torch.tensor(group, device=token.device)
                scores = local_scores[rows][:, indices]
                scores, local_indices = scores.topk(min(self.top_k, len(group)), dim=-1)
                weights = scores.softmax(-1) if self.norm_topk_prob else scores.exp() * self.routing_scale
                chosen = indices[local_indices]
                for expert_index in group:
                    self._check_interrupt()
                    row_in_region, slot = torch.where(chosen == expert_index)
                    if row_in_region.numel() == 0:
                        continue
                    selected_rows = rows[row_in_region]
                    weight = weights[row_in_region, slot]
                    expert = self.experts[expert_index]
                    expert_output = (expert(token[selected_rows]) if self.expert_pool is None
                                     else self.expert_pool.run(expert, token[selected_rows]))
                    regional[selected_rows, region] += expert_output * weight.to(token.dtype)[:, None]
                    dispatch[selected_rows, expert_index] = weight * region_weights[selected_rows, region]
            combined = self.bridge(regional, state.probabilities, state.active_regions)
            if self.shared_expert is not None:
                shared = (self.shared_expert(token) if self.shared_expert_pool is None
                          else self.shared_expert_pool.run(self.shared_expert, token))
                if self.shared_expert_gate is not None:
                    shared = self.shared_expert_gate(token).sigmoid() * shared
                combined = combined + shared * valid[:, step, None]
            outputs.append(combined)
            # Diagnostic dispatch logits, including the council's regional weights.
            router_logits.append(dispatch.clamp_min(torch.finfo(torch.float32).tiny).log())
        self._check_interrupt()
        output = torch.stack(outputs, dim=1)
        logits = torch.stack(router_logits, dim=1).reshape(batch * length, -1)
        return (output, logits) if self.return_router_logits else output


class CouncilModel(nn.Module):
    """Own request state around an in-place converted Hugging Face model.

    Use forward() for independent prompts and generate() for cached decoding.
    Never call the wrapped model directly: state and mask lifetime belong here.
    Simultaneous requests fail explicitly instead of sharing routing state.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self._request_lock = threading.Lock()
        self._interrupt_event = threading.Event()
        for block in self.blocks.values():
            block.interrupt_event = self._interrupt_event
            for pool in (block.expert_pool, block.shared_expert_pool):
                if pool is not None and hasattr(pool, "interrupt_event"):
                    pool.interrupt_event = self._interrupt_event

    def _apply(self, fn, recurse=True):
        if any(block.expert_pool is not None or block.shared_expert_pool is not None
               for block in self.blocks.values()):
            raise RuntimeError("Set device/dtype before conversion when expert pooling is enabled")
        return super()._apply(fn, recurse=recurse)

    def interrupt(self) -> None:
        """Signal an active request without taking its lock or synchronizing CUDA."""
        self._interrupt_event.set()

    @property
    def blocks(self) -> dict[str, CouncilMoEBlock]:
        return {name: module for name, module in self.model.named_modules()
                if isinstance(module, CouncilMoEBlock)}

    @property
    def config(self):
        return self.model.config

    def reset(self) -> None:
        for block in self.blocks.values():
            block.reset()

    def _prepare_masks(self, module, args, kwargs):
        if self._interrupt_event.is_set():
            raise RoutingInterrupted("Council request interrupted")
        inputs = kwargs.get("input_ids")
        if inputs is None:
            inputs = kwargs.get("inputs_embeds")
        if inputs is None and args:
            inputs = args[0]
        if inputs is None or inputs.shape[1] == 0:
            raise ValueError("Provide nonempty input_ids or inputs_embeds")
        batch, length = inputs.shape[:2]
        mask = kwargs.get("attention_mask")
        if mask is None and len(args) > 1:
            mask = args[1]
        if mask is None:
            mask = torch.ones((batch, length), device=inputs.device, dtype=torch.bool)
        if mask.ndim != 2 or mask.shape[0] != batch or mask.shape[1] < length:
            raise ValueError("attention_mask must be a 2D token mask covering the input")
        if not ((mask == 0) | (mask == 1)).all():
            raise ValueError("attention_mask must contain only zero and one")
        positions = kwargs.get("cache_position")
        query_mask = (mask[:, -length:] if positions is None
                      else mask.index_select(1, positions.to(mask.device)))
        if query_mask.shape != (batch, length):
            raise ValueError("cache_position must cover exactly the current query tokens")
        for block in self.blocks.values():
            block.token_mask = query_mask.bool()

    @contextmanager
    def _request(self):
        if self.training or self.model.training:
            raise RuntimeError("CouncilModel supports eval mode only")
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("A routing request is already active on this model")
        hook = None
        try:
            self._interrupt_event.clear()
            self.reset()
            hook = self.model.register_forward_pre_hook(self._prepare_masks, with_kwargs=True)
            with torch.no_grad():
                yield
        finally:
            if hook is not None:
                hook.remove()
            self.reset()
            self._request_lock.release()

    def forward(self, *args, **kwargs):
        if kwargs.get("past_key_values") is not None or len(args) > 2:
            raise ValueError("External KV caches and positional cache arguments are unsupported")
        with self._request():
            result = self.model(*args, **kwargs)
            if self._interrupt_event.is_set():
                raise RoutingInterrupted("Council request interrupted")
            return result

    def generate(self, *args, **kwargs):
        if len(args) > 1:
            raise ValueError("Pass generation options by keyword")
        config = deepcopy(kwargs.get("generation_config") or self.model.generation_config)
        config.update(**kwargs)
        mode = config.get_generation_mode(assistant_model=kwargs.get("assistant_model"))
        if mode not in ("greedy_search", "sample") or config.num_return_sequences != 1:
            raise ValueError("Use single-sequence greedy or sampling generation")
        if not config.use_cache:
            raise ValueError("Stateful generation requires use_cache=True")
        if (kwargs.get("past_key_values") is not None
                or getattr(config, "cache_implementation", None) is not None):
            raise ValueError("External and custom caches are unsupported")
        with self._request():
            result = self.model.generate(*args, **kwargs)
            if self._interrupt_event.is_set():
                raise RoutingInterrupted("Council request interrupted")
            return result
