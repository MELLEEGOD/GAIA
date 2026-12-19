import json

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from moe2council.bailing_backbone import BailingBackbone, BailingMLP
from moe2council.computer_use import format_computer_use_prompt, parse_computer_use_response
from moe2council.gaia_v8 import GaiaV8, backbone_parts
from scripts.gaia_v8_surgery import CALIBRATION, Source, export, profile


def test_profile_export_and_load_tiny_bailing_bundle(tmp_path):
    torch.manual_seed(13)
    config = dict(model_type="bailing_moe", hidden_act="silu", tie_word_embeddings=False, vocab_size=16,
                  hidden_size=16, pad_token_id=0, eos_token_id=1, num_hidden_layers=2,
                  first_k_dense_replace=1, intermediate_size=24, moe_intermediate_size=8,
                  num_shared_experts=1, num_experts=8, num_attention_heads=2, num_key_value_heads=1,
                  head_dim=8, use_qkv_bias=False, use_bias=False, use_qk_norm=True, rms_norm_eps=1e-6,
                  rope_scaling=None, rope_theta=10000., partial_rotary_factor=.5, max_position_embeddings=64,
                  num_experts_per_tok=2, n_group=2, topk_group=1, score_function="sigmoid",
                  moe_router_enable_expert_bias=True, norm_topk_prob=True, routed_scaling_factor=2.5)
    backend = Tokenizer(WordLevel({"[UNK]": 2, "Python": 3, "1": 4, "Solve": 5}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                       chat_template="{{ messages[0]['content'] }}")
    model = BailingBackbone(config)
    weights = {}
    for part, module in backbone_parts(model):
        static = {"embeddings": "model.word_embeddings", "norm": "model.norm", "head": "lm_head"}
        prefix = static[part] if part in static else "model.layers." + str(int(part[-2:]))
        for key, value in module.state_dict().items():
            if part == "layer-01" and key.startswith("mlp."):
                key = key.replace("mlp.", "mlp.shared_experts.")
            weights[f"{prefix}.{key}"] = value
    prefix = "model.layers.1.mlp"
    weights[f"{prefix}.gate.weight"] = torch.randn(8, 16)
    weights[f"{prefix}.gate.expert_bias"] = torch.zeros(8)
    for index in range(8):
        for key, value in BailingMLP(16, 8).state_dict().items():
            weights[f"{prefix}.experts.{index}.{key}"] = value
    save_file(weights, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": dict.fromkeys(weights, "model.safetensors")}), encoding="utf-8")

    source = Source(tmp_path)
    calibration = {domain: prompts[:1] for domain, prompts in CALIBRATION.items()}
    result = profile(source, tokenizer, calibration, device=torch.device("cpu"), max_prompt_tokens=12)
    for stats in result["layers"][0]["domains"].values():
        assert sum(stats["activation_count"]) == 2 * stats["tokens"]
    export(source, tokenizer, result, tmp_path / "gaia", experts_per_domain=2, yarn_factor=4.)
    runtime = GaiaV8.load(tmp_path / "gaia", device="cpu")
    try:
        assert runtime.backbone.config.gaia_context_length == 256
        assert runtime.router.select("Complete this Python function:\ndef sum_prices(a):").domains[0] == "coding"
        prompt = "Write Python code for this accessibility tree <button id='save'>."
        assert set(runtime.router.select(prompt).domains) == {"coding", "computer_use"}
        assert isinstance(runtime.generate("Solve 1 + 1", domain_override="math", max_new_tokens=2), str)
        assert isinstance(runtime.generate("Python", domain_override="coding", slots_per_domain=2, max_new_tokens=2), str)
        assert runtime.ring.slots == 2
        class Encoder(torch.nn.Module):
            def forward(self, images):
                return images
        runtime.attach_vision_projector(Encoder(), torch.nn.Linear(4, 16))
        assert isinstance(runtime.generate("Python", domain_override="coding", images=torch.zeros(1, 2, 4),
                                           max_new_tokens=1), str)
    finally:
        runtime.close()
    assert runtime.vision is None and runtime.ring is None


def test_desktop_action_schema_and_node_validation():
    prompt = format_computer_use_prompt("Save the document", [{"id": "save", "role": "button", "name": "Save"}])
    assert '"id":"save"' in prompt and '"run_shell"' in prompt
    action = '{"name":"click","arguments":{"node_id":"save"}}'
    assert parse_computer_use_response(action, valid_node_ids={"save"})["name"] == "click"
    with pytest.raises(ValueError, match="unknown"):
        parse_computer_use_response(action, valid_node_ids={"cancel"})
