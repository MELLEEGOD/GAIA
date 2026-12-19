"""Numerical, resource and grounding checks for prompt-routed Bailing decode."""

import json
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers.cache_utils import DynamicCache

from moe2council.bailing_backbone import BailingBackbone, BailingMLP
from moe2council.computer_use import ActionConstraint, format_computer_use_prompt, parse_computer_use_response
from moe2council.expert_sheet import ExpertSheet, SheetSlicePlan, SheetSpec
from moe2council.gaia_v8 import BailingCouncilMLP, GPU_BUDGET, GaiaV8, bounded_device
from moe2council.structured_output import TokenVocabulary
from scripts.gaia_v8_surgery import calibrate_layer, expert_path, route_tokens


class Bytes:
    def token_bytes(self, token):
        return bytes([token])

    def encode(self, text, **kwargs):
        return list(text.encode("ascii"))

    def decode(self, ids, **kwargs):
        return bytes(ids).decode("ascii")

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([self.encode(text)]))


def fixture(device):
    torch.manual_seed(102)
    cfg = dict(model_type="bailing_moe", hidden_act="silu", tie_word_embeddings=False,
               vocab_size=128, hidden_size=64, pad_token_id=0, eos_token_id=1,
               num_hidden_layers=3, first_k_dense_replace=1, intermediate_size=96,
               moe_intermediate_size=32, num_shared_experts=1, num_attention_heads=4,
               num_key_value_heads=1, head_dim=16, use_qkv_bias=False, use_bias=False,
               use_qk_norm=True, rms_norm_eps=1e-6, rope_scaling=dict(rope_type="yarn", factor=4.),
               rope_theta=600000., partial_rotary_factor=.5, max_position_embeddings=256,
               gaia_context_length=1024, norm_topk_prob=True, routed_scaling_factor=2.5)
    model = BailingBackbone(cfg).half().to(bounded_device(device)).eval()
    sheet = ExpertSheet(SheetSpec(4, 64, 32, 2), pin_memory=device == "cuda").initialize()
    for i in range(4):
        for j in range(2):
            cell = sheet.cell(i, j)
            cell["down_proj"].normal_(std=.06)
            cell["router"].normal_(std=.1)
    return GaiaV8(model, Bytes(), sheet, {"math": [0, 1], "coding": [2, 3], "computer_use": [3, 1]},
                  original_expert_ids=[[0, 0], [1, 1], [0, 2], [3, 3]],
                  calibration={str(k): [dict(gain=k / 3, bias=[.3, -.4, .1, -.2]) for _ in range(2)]
                               for k in (1, 2)})


def test_eight_expert_calibration():
    torch.manual_seed(7)
    cfg = dict(n_group=8, topk_group=4, num_experts=32, num_experts_per_tok=8,
               norm_topk_prob=True, routed_scaling_factor=2.5)
    x = torch.randn(128, 64)
    gate = torch.randn(32, 64) * .1
    bias = torch.linspace(-.15, .15, 32)
    experts = [BailingMLP(64, 32) for _ in range(32)]
    weights = {f"{expert_path(1, i)}.{key}": value for i, expert in enumerate(experts)
               for key, value in expert.state_dict().items()}
    source = SimpleNamespace(config=cfg, read=lambda names, *_: {n: weights[n] for n in names})
    scores, chosen, probs = route_tokens(cfg, x, gate, bias)
    reference = torch.zeros_like(x)
    for i, expert in enumerate(experts):
        rows, slots = torch.where(chosen == i)
        reference[rows] += expert(x[rows]).detach() * probs[rows, slots, None]
    hits = chosen.flatten().bincount(minlength=32).tolist()
    stats = dict(activation_count=hits, mean_router_probability=scores.mean(0).tolist())
    result = calibrate_layer(source, 1, [("math", x, reference)], {"math": stats}, gate, bias)
    picks = sorted(range(32), key=lambda i: (hits[i], stats["mean_router_probability"][i]), reverse=True)
    shared = BailingMLP(64, 32)
    council = BailingCouncilMLP(shared, SimpleNamespace(**cfg))
    for k in (1, 2):
        row = result[str(k)]
        cells = [dict(router=gate[i], **{name: getattr(experts[i], name).weight
                      for name in ("gate_proj", "up_proj", "down_proj")}) for i in picks[:k]]
        offsets = [row["bias"][i] for i in picks[:k]]
        council.bind(cells, row["gain"], offsets)
        residual = council(x) - shared(x)
        torch.testing.assert_close(residual.norm(), reference.norm(), rtol=1e-4, atol=1e-4)
        assert (x @ gate[picks[0]] + offsets[0]).sigmoid().std() > .05


def test_stitched_routing_and_image_positions():
    rt = fixture("cpu")
    try:
        assert rt.router.select("Solve for x").plan_spec == ("columns", (0,))
        mixed = rt.router.select("Write Python code to solve for x", domain_override=("math", "coding"))
        assert mixed.plan_spec == ("stitched", ((0, 3), (0, 2)))
        rt.router.multi_expert_margin = 10
        assert len(rt.router.select("unclear").domains) == 2
        rt.attach_vision_projector(nn.Identity(), nn.Linear(4, 64))
        text = torch.randn(1, 4, 64)
        image = torch.randn(1, 3, 4)
        positions = []
        def record(module, args):
            positions.append(args[1].tolist())
        hook = rt.backbone.layers[0].attention.register_forward_pre_hook(record)
        with torch.no_grad():
            rt.backbone.lm_head.weight.zero_()
        plan = SheetSlicePlan.stitched(rt.rings.sheet.spec, (2, 3))
        rt.generate("math", inputs_embeds=text, images=image, plans=plan, domain_override="math", max_new_tokens=3)
        hook.remove()
        assert positions == [list(range(7)), [7], [8]]
        assert rt.ring.active == ((2, 3),)
        with pytest.raises(ValueError, match="context"):
            rt.generate("math", inputs_embeds=text, images=image, domain_override="math", max_new_tokens=1018)
    finally:
        rt.close()


@pytest.mark.parametrize("name,args", [("click", {"node_id": "save"}),
                                       ("type_text", {"node_id": "save", "text": "hello"}),
                                       ("run_shell", {"cmd": "pwd"})])
def test_action_masks_and_generation(name, args):
    vocab = TokenVocabulary(Bytes(), 128)
    grammar = ActionConstraint(vocab, 96, ["save"])
    expected = json.dumps(dict(name=name, arguments=args), separators=(",", ":"))
    for i, byte in enumerate(expected.encode()):
        allowed = grammar.allowed(96 - i)
        if expected[:i].endswith('"node_id":"'):
            assert ord("x") not in allowed
        if expected[:i].endswith('"cmd":"'):
            assert ord('"') not in allowed
        if expected[:i].endswith('"arguments":{"'):
            assert ord("z") not in allowed
        assert byte in allowed
        grammar.advance(byte)
    assert grammar.complete
    rt = fixture("cpu")
    try:
        prompt = format_computer_use_prompt("Save", [{"id": "save", "role": "button"}])
        # Prefer an illegal token at every position. The legal runner-up must win.
        sequence = iter(expected.encode())
        def force(module, args, output):
            output.zero_()
            output[..., 0] = 10
            output[..., next(sequence)] = 5
        rt.backbone.lm_head.register_forward_hook(force)
        text = rt.generate(prompt, domain_override="computer_use", max_new_tokens=96)
        assert parse_computer_use_response(text, valid_node_ids=["save"]) == json.loads(expected)
        with pytest.raises(ValueError, match="too small"):
            rt.generate(prompt, domain_override="computer_use", max_new_tokens=2)
    finally:
        rt.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph verification")
def test_cuda_graph_parity_latency_and_drift():
    from benchmarks.formal_inference import release_cuda_caches

    assert bounded_device(torch.device("cuda")) == torch.device("cuda:0")
    release_cuda_caches()
    before = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()

    @torch.inference_mode()
    def exercise():
        # Allocate mutable ring calibration buffers outside inference mode.
        with torch.inference_mode(False):
            rt = fixture("cuda")
        def check_vision():
            baseline = torch.cuda.memory_allocated()
            rt.attach_vision_projector(nn.Identity(), nn.Linear(4, 64))
            rt.generate("math", domain_override="math", images=torch.randn(1, 2, 4),
                        inputs_embeds=torch.randn(1, 3, 64), max_new_tokens=4)
            rt.attach_vision_projector(None, None)
            assert torch.cuda.memory_allocated() - baseline == 0

        try:
            check_vision()
            rt.reserve_cache(128)
            ids = torch.tensor([[1, 3, 5, 9, 10, 12, 15]], device="cuda")
            pointers, graphs = {}, {}
            for columns in [(0,), (0, 1), (2,), (2, 3), (0,)]:
                k = len(columns)
                ring = rt.rings.attach_for_prompt(rt, ("columns", columns))
                assert pointers.setdefault(k, ring.storage.data_ptr()) == ring.storage.data_ptr()
                eager = DynamicCache()
                for cache in (eager, rt.cache):
                    rt.backbone(ids[:, :3], cache=cache)
                for i in range(3, 7):
                    token = ids[:, i:i+1]
                    reference = rt.backbone(token, cache=eager)
                    actual = rt.decode_step(token)
                    assert (reference - actual).abs().max().item() <= 1e-2
                graph = rt.graphs[k, 128][0]
                assert graphs.setdefault(k, graph) is graph
                rt.cache.reset()
                if columns == (0, 1):
                    steady = torch.cuda.memory_allocated()
                elif columns != (0,) or len(graphs) == 2:
                    assert torch.cuda.memory_allocated() == steady

            def bench(capture):
                cache = rt.cache if capture else DynamicCache()
                rt.backbone(ids, cache=cache)
                torch.cuda.synchronize()
                start = perf_counter()
                for _ in range(20):
                    if capture:
                        rt.decode_step(token)
                    else:
                        rt.backbone(token, cache=cache)
                torch.cuda.synchronize()
                elapsed = perf_counter() - start
                rt.cache.reset()
                return elapsed
            for columns in [(0,), (0, 1)]:
                rt.rings.attach_for_prompt(rt, ("columns", columns))
                eager_ms, graph_ms = [median(bench(flag) for _ in range(3)) * 50 for flag in (False, True)]
                print(f"k={len(columns)} eager {eager_ms:.3f} ms, replay {graph_ms:.3f} ms")
                assert graph_ms < eager_ms
            check_vision()
        finally:
            rt.close()

    exercise()
    release_cuda_caches()
    after = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    drift_bytes = tuple(end - start for start, end in zip(before, after))
    print(f"peak {torch.cuda.max_memory_reserved()} bytes, drift {drift_bytes}")
    assert drift_bytes == (0, 0)
    assert torch.cuda.max_memory_reserved() <= GPU_BUDGET
