"""Prompt-routed inference for a GAIA v8 Bailing backbone and expert sheet."""

import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache

from .bailing_backbone import BailingBackbone, BailingStaticCache
from .computer_use import ActionConstraint, prompt_node_ids
from .council_router import PromptCouncilRouter
from .expert_sheet import ExpertSheet, SheetSlicePlan
from .ring_cache import DecayedRingCache
from .structured_output import TokenVocabulary


GPU_BUDGET = int(4.5 * 1024**3)


def bounded_device(device):
    device = torch.device(device)
    if device.type == "cuda":
        index = 0 if device.index is None else device.index
        device = torch.device("cuda", index)
        total = torch.cuda.get_device_properties(index).total_memory
        torch.cuda.set_per_process_memory_fraction(min(.75, GPU_BUDGET / total), index)
    return device


def backbone_parts(backbone):
    yield "embeddings", backbone.word_embeddings
    for index, layer in enumerate(backbone.layers):
        yield f"layer-{index:02d}", layer
    yield "norm", backbone.norm
    yield "head", backbone.lm_head


class BailingCouncilMLP(nn.Module):
    def __init__(self, shared, config):
        super().__init__()
        self.shared, self.cells = shared, ()
        self.register_buffer("bias", torch.zeros(2, device=shared.gate_proj.weight.device), persistent=False)
        self.gain = 1.
        self.scaling, self.normalize = config.routed_scaling_factor, config.norm_topk_prob

    def bind(self, cells, gain, bias):
        self.cells, self.gain = cells, gain
        for slot, offset in enumerate(bias):
            self.bias[slot].fill_(offset)

    def forward(self, x):
        if not self.cells:
            return self.shared(x)
        logits = F.linear(x.float(), torch.stack([cell["router"] for cell in self.cells]).float())
        scores = (logits + self.bias[:len(self.cells)]).sigmoid()
        if self.normalize and len(self.cells) > 1:
            scores = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        output = self.shared(x)
        residual = torch.zeros_like(output, dtype=torch.float32)
        for column, cell in enumerate(self.cells):
            h = F.silu(F.linear(x, cell["gate_proj"])) * F.linear(x, cell["up_proj"])
            residual.add_(F.linear(h, cell["down_proj"]).float() * scores[..., column:column+1])
        return output + (residual * (self.scaling * self.gain)).to(output.dtype)


class GaiaV8:
    """One owner stream/thread and one prompt at a time."""

    @classmethod
    def load(cls, directory, *, device="cuda", max_resident_rings=3):
        directory = Path(directory)
        device = bounded_device(device)
        manifest = json.loads((directory / "backbone.json").read_text(encoding="utf-8"))
        if manifest["format"] != "gaia-v8-fp16":
            raise ValueError("Expected a GAIA v8 FP16 export")
        with torch.device("meta"):
            model = BailingBackbone(manifest["config"])
        for name, module in backbone_parts(model):
            module.load_state_dict(load_file(directory / f"{name}.safetensors", device=str(device)), assign=True)
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        sheet = ExpertSheet.load(directory / "experts.sheet", pin_memory=device.type == "cuda")
        return cls(model.eval(), tokenizer, sheet, manifest["columns"], max_resident_rings=max_resident_rings,
                   calibration=manifest.get("calibration"), original_expert_ids=manifest.get("original_expert_ids"))

    def __init__(self, backbone, tokenizer, sheet, columns, *, max_resident_rings=3,
                 calibration=None, original_expert_ids=None):
        self.backbone, self.tokenizer = backbone, tokenizer
        self.device = bounded_device(backbone.word_embeddings.weight.device)
        self.graphs = {}
        self.capture_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self.cache = DynamicCache()
        cfg = backbone.config
        self.layers = list(backbone.layers[cfg.first_k_dense_replace:])
        if (sheet.spec.layers != len(self.layers) or sheet.spec.hidden_size != cfg.hidden_size
                or sheet.spec.intermediate_size != cfg.moe_intermediate_size):
            raise ValueError("Expert sheet does not match the Bailing backbone")
        if (not columns or any(not values for values in columns.values())
                or any(type(column) is not int or not 0 <= column < sheet.spec.experts
                       for values in columns.values() for column in values)):
            raise ValueError("Invalid GAIA v8 column mapping")
        self.columns = columns
        if original_expert_ids is not None and (len(original_expert_ids) != sheet.spec.experts or
                any(len(ids) != len(self.layers) for ids in original_expert_ids)):
            raise ValueError("Invalid source expert mapping")
        self.router = PromptCouncilRouter(backbone, tokenizer, columns, original_expert_ids=original_expert_ids)
        self.calibration = calibration if calibration is not None else {
            k: [dict(gain=1., bias=[0.] * sheet.spec.experts) for _ in self.layers] for k in ("1", "2")}
        for k in ("1", "2"):
            rows = self.calibration.get(k, [])
            if len(rows) != len(self.layers) or any(
                    not math.isfinite(r["gain"]) or r["gain"] <= 0 or len(r["bias"]) != sheet.spec.experts
                    or not all(map(math.isfinite, r["bias"])) for r in rows):
                raise ValueError("Invalid per-layer routing calibration")
        self.rings = DecayedRingCache(sheet, device=self.device, max_resident_rings=max_resident_rings,
                                      fixed_slots=(1, 2))
        for layer in self.layers:
            layer.mlp = BailingCouncilMLP(layer.mlp, cfg)
        self.ring = None
        self.vision = self.vocabulary = None
        if self.capture_stream is not None:
            # cuBLAS retains a workspace per stream. Initialize both as part
            # of the backbone, even if the very first request includes vision.
            for stream in (torch.cuda.current_stream(self.device), self.capture_stream):
                with torch.cuda.stream(stream):
                    probe = backbone.word_embeddings.weight.new_zeros((8, 8))
                    torch.mm(probe, probe)

    def attach_modular_ring(self, ring):
        ring._check()
        if ring is not self.rings.fixed.get(ring.slots) or len(ring.active) != ring.slots:
            raise ValueError("Use the runtime's fixed, fully populated ring")
        rows = self.calibration[str(ring.slots)]
        for i, (layer, cells, row) in enumerate(zip(self.layers, ring.cells, rows)):
            layer.mlp.bind(cells, row["gain"], [row["bias"][plan[i]] for plan in ring.active])
        self.ring = ring

    def release_modular_ring(self, ring):
        if ring is self.ring:
            self.detach_modular_ring()

    def detach_modular_ring(self):
        for layer in self.layers:
            layer.mlp.cells = ()
        self.ring = None

    @torch.inference_mode()
    def reserve_cache(self, length):
        if self.cache.get_seq_length():
            raise RuntimeError("Cannot resize a live sequence")
        cfg = self.backbone.config
        limit = getattr(cfg, "gaia_context_length", cfg.max_position_embeddings)
        if not 0 < length <= limit:
            raise ValueError("Invalid KV sequence length")
        if isinstance(self.cache, BailingStaticCache) and self.cache.capacity >= length:
            return
        capacity = min(limit, max(128, 1 << (length - 1).bit_length()))
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.graphs.clear()
        self.cache = DynamicCache()
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory
            available = min(int(.75 * total), GPU_BUDGET) - torch.cuda.memory_allocated(self.device)
            per_token = (2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim
                         * self.backbone.word_embeddings.weight.element_size())
            if capacity * per_token > available:
                capacity = length
            if capacity * per_token > available:
                raise ValueError("The requested FP16 KV cache exceeds the available VRAM budget")
        self.cache = BailingStaticCache(self.backbone, capacity)

    def _capture(self, token):
        # Warm-up and capture overwrite only the current (uncommitted) position.
        # Neither advances the host length nor mutates any earlier KV entries.
        stream = self.capture_stream
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            ids = token.clone()
            for _ in range(2):
                self.backbone(ids, cache=self.cache, decode=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                logits = self.backbone(ids, cache=self.cache, decode=True)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        return graph, ids, logits

    @torch.inference_mode()
    def decode_step(self, token):
        """Return borrowed [1, 1, vocab] logits, overwritten by the next replay."""
        cache = self.cache
        if not isinstance(cache, BailingStaticCache):
            return self.backbone(token, cache=cache)
        if token.shape != (1, 1) or cache.length >= cache.capacity:
            raise ValueError("Expected a single token within KV capacity")
        cache.position.copy_(cache.positions[cache.length:cache.length + 1])
        if self.device.type == "cuda":
            self.ring._check()
            key = self.ring.slots, cache.capacity
            if key not in self.graphs:
                self.graphs[key] = self._capture(token)
            graph, ids, logits = self.graphs[key]
            ids.copy_(token)
            graph.replay()
        else:
            logits = self.backbone(token, cache=cache, decode=True)
        cache.length += 1
        return logits

    def attach_vision_projector(self, encoder=None, projector=None):
        """Mount a frozen encoder and projector accepting/returning token features."""
        if (encoder is None) != (projector is None):
            raise ValueError("Pass both vision modules or neither to unload")
        if self.vision is not None:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.cache, self.graphs = self._before_vision
            del self._before_vision
            for module in self.vision:
                module.cpu()
            self.vision = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        if encoder is not None:
            try:
                for module in (encoder, projector):
                    module.eval().requires_grad_(False).to(self.device)
            except BaseException:
                for module in (encoder, projector):
                    module.cpu()
                raise
            self._before_vision = self.cache, self.graphs.copy()
            self.vision = encoder, projector

    @torch.inference_mode()
    def generate(self, prompt, *, domain_override=None, slots_per_domain=1, max_new_tokens=128,
                 images=None, inputs_embeds=None, plans=None, valid_node_ids=None):
        """Route on prompt text. inputs_embeds replaces the text prefix, images precede it."""
        if slots_per_domain not in (1, 2) or type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("Use one or two specialists and a positive token limit")
        selected = self.router.select(prompt, domain_override=domain_override, slots_per_domain=slots_per_domain)
        plan_spec = selected.plan_spec
        if plans is not None:
            plans = (plans,) if isinstance(plans, SheetSlicePlan) else tuple(plans)
            if not 1 <= len(plans) <= 2 or any(p.spec != self.rings.sheet.spec for p in plans):
                raise ValueError("Supply one or two slice plans for this expert sheet")
            plan_spec = "stitched", tuple(zip(*(p.selection for p in plans), strict=True))
        cfg = self.backbone.config
        context_limit = getattr(cfg, "gaia_context_length", cfg.max_position_embeddings)
        if inputs_embeds is None:
            text = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                       tokenize=False, add_generation_prompt=True)
            ids = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
            if ids.shape[1] + max_new_tokens > context_limit:
                raise ValueError("Prompt and output exceed exported context length")
            embeddings = self.backbone.word_embeddings(ids.to(self.device))
        else:
            if (inputs_embeds.ndim != 3 or inputs_embeds.shape[0] != 1 or not inputs_embeds.shape[1]
                    or inputs_embeds.shape[2] != cfg.hidden_size):
                raise ValueError("Expected inputs_embeds of shape [1, tokens, hidden_size]")
            embeddings = inputs_embeds.to(self.backbone.word_embeddings.weight)
        if images is not None:
            if self.vision is None:
                raise ValueError("Mount a vision projector before passing images")
            encoder, projector = self.vision
            features = projector(encoder(images.to(self.device))).to(embeddings)
            if (features.ndim != 3 or features.shape[0] != 1 or not features.shape[1]
                    or features.shape[-1] != embeddings.shape[-1]):
                raise ValueError("Vision projector must return [1, tokens, hidden_size]")
            embeddings = torch.cat((features, embeddings), dim=1)
            del features
        length = embeddings.shape[1] + max_new_tokens
        if length > context_limit:
            raise ValueError("Prompt and output exceed exported context length")
        constraint = None
        if "computer_use" in selected.domains:
            if self.vocabulary is None:
                self.vocabulary = TokenVocabulary(self.tokenizer, cfg.vocab_size)
            nodes = prompt_node_ids(prompt) if valid_node_ids is None else valid_node_ids
            constraint = ActionConstraint(self.vocabulary, max_new_tokens, nodes)
        self.rings.attach_for_prompt(self, plan_spec)
        if self.device.type == "cuda":
            self.reserve_cache(length)
        tokens = []
        try:
            logits = self.backbone(inputs_embeds=embeddings, cache=self.cache)
            del embeddings
            token = torch.empty((1, 1), dtype=torch.long, device=self.device)
            for step in range(max_new_tokens):
                if constraint is None:
                    torch.argmax(logits, dim=-1, out=token)
                    token_id = int(token.item())
                    if token_id == cfg.eos_token_id:
                        break
                else:
                    token_id = constraint.select(logits, max_new_tokens - step)
                    token.fill_(token_id)
                tokens.append(token_id)
                if constraint is not None and constraint.complete:
                    break
                if step + 1 < max_new_tokens:
                    logits = self.decode_step(token)
        finally:
            if isinstance(self.cache, BailingStaticCache):
                self.cache.reset()
            else:
                self.cache = DynamicCache()
        if constraint is not None:
            return constraint.response(tokens)
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def close(self):
        if self.backbone is None:
            return
        self.attach_vision_projector()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.graphs.clear()
        self.cache = self.capture_stream = None
        self.rings.close_all()
        for layer in self.layers:
            layer.mlp = layer.mlp.shared
        self.layers.clear()
        self.backbone = self.router = self.rings = self.vocabulary = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
