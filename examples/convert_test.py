"""Offline conversion smoke test: python -m examples.convert_test."""

import argparse

import torch
from transformers import MixtralConfig, MixtralForCausalLM

from moe2council import convert_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="Execution device, e.g. cpu or cuda")
    parser.add_argument("--expert-pool-slots", type=int, default=None)
    args = parser.parse_args()
    torch.manual_seed(7)
    torch.set_num_threads(1)
    config = MixtralConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        num_local_experts=6, num_experts_per_tok=2,
        max_position_embeddings=64, bos_token_id=1, eos_token_id=None,
        pad_token_id=0, attn_implementation="eager",
    )
    original = MixtralForCausalLM(config).eval()
    weights = original.model.layers[0].block_sparse_moe.experts[0].w1.weight
    converted = convert_model(
        original, device=args.device, expert_pool_slots=args.expert_pool_slots,
        divergence_threshold=2.0,
    )
    assert converted.model.model.layers[0].block_sparse_moe.experts[0].w1.weight is weights
    for name, block in converted.blocks.items():
        block.clusters.validate(config.num_local_experts)
        print(f"{name}: {block.clusters.groups}")

    device = next(iter(converted.blocks.values())).gate.weight.device
    input_ids = torch.tensor([[1, 4, 7, 9], [0, 0, 1, 8]], device=device)
    attention_mask = input_ids.ne(0).long()
    output = converted(input_ids=input_ids, attention_mask=attention_mask)
    assert output.logits.shape == (2, 4, config.vocab_size)
    assert torch.isfinite(output.logits).all()
    calls = []

    def record_state(block, inputs, outputs):
        calls.append(block.state.evaluations.clone())

    hook = next(iter(converted.blocks.values())).register_forward_hook(record_state)
    try:
        generated = converted.generate(
            input_ids=input_ids, attention_mask=attention_mask,
            max_new_tokens=3, do_sample=False, use_cache=True,
        )
    finally:
        hook.remove()
    assert generated.shape == (2, 7)
    assert len(calls) == 3  # Prefill, then two cached decode steps.
    assert all(torch.equal(count.cpu(), torch.ones(2, dtype=torch.long)) for count in calls)
    assert all(block.state is None for block in converted.blocks.values())
    print("PASS: weights preserved, logits finite, cached routing retained, request state cleared")


if __name__ == "__main__":
    main()
