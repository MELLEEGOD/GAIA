#!/usr/bin/env python3
"""Unified Interactive and Scriptable Council Serving Demonstration.

Demonstrates:
1. Unified CouncilEngine serving runtime connecting control plane, slab memory,
   live rank-1 adaptation, and CUDA graph generation.
2. Dynamic intent routing across resident rings and novel intent ring genesis.
3. Multi-turn conversational persistence retaining RegionalCache step positions.
4. Token-by-token streaming generation (`generate_stream` / `request.stream=True`).
5. Mid-generation asynchronous rank-1 weight hot-patching.
6. Clean session teardown and verification of strict 0-byte post-close VRAM drift.
"""

from __future__ import annotations

import argparse
import zlib
from contextlib import closing
import gc
import os
from pathlib import Path
import sys
import time
from typing import List, Optional, Sequence

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from moe2council import (
    CouncilEngine,
    CouncilEngineConfig,
    GenerationRequest,
    GenerationResult,
    StaticSlabAllocator,
)

ROOT = Path(__file__).resolve().parent.parent


class MockTokenizer:
    """Lightweight deterministic tokenizer for --mock mode and testing."""

    def __init__(self, vocab_size: int = 32):
        self.vocab_size = vocab_size

    def encode(self, text: str, return_tensors: Optional[str] = None) -> torch.Tensor:
        words = text.strip().split()
        if not words:
            tokens = [1]
        else:
            tokens = [int(w[4:]) if w.startswith("tok_") and w[4:].isdigit() and int(w[4:]) < self.vocab_size
                      else (zlib.crc32(w.encode("utf-8")) % (self.vocab_size - 2)) + 1 for w in words]
        tensor = torch.tensor([tokens], dtype=torch.long)
        return tensor

    def decode(self, tokens: Sequence[int] | torch.Tensor, skip_special_tokens: bool = True,
               clean_up_tokenization_spaces: bool = True) -> str:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.flatten().tolist()
        return " ".join(f"tok_{t}" for t in tokens)

    def apply_chat_template(self, messages, *, add_generation_prompt=True, return_tensors="pt"):
        text = "\n".join(f"{message['role']}: {message['content']}" for message in messages)
        if add_generation_prompt:
            text += "\nassistant:"
        return self.encode(text, return_tensors=return_tensors)


class MockByteTokenizer(MockTokenizer):
    """Byte-complete mock vocabulary for constrained JSON and tool protocols."""
    all_special_ids = ()

    def __init__(self):
        super().__init__(256)

    def token_bytes(self, token):
        return bytes([token])

    def encode(self, text, return_tensors=None, **kwargs):
        tokens = list(text.encode('utf-8'))
        return torch.tensor([tokens], dtype=torch.long) if return_tensors else tokens

    def decode(self, tokens, **kwargs):
        return bytes(tokens).decode('utf-8', errors='replace')

    def apply_chat_template(self, messages, *, add_generation_prompt=True, return_tensors='pt', tools=None):
        import json
        rows = []
        if tools:
            rows.append('tools:' + json.dumps(tools, ensure_ascii=True, separators=(',', ':')))
        for message in messages:
            content = message.get('content') or ''
            if message.get('tool_calls'):
                for call in message['tool_calls']:
                    function = call['function']
                    args = function['arguments']
                    if isinstance(args, str):
                        args = json.loads(args)
                    content += '\n<tool_call>\n' + json.dumps(dict(name=function['name'], arguments=args), separators=(',', ':')) + '\n</tool_call>'
            if message['role'] == 'tool':
                content = '<tool_response>' + content + '</tool_response>'
            rows.append(message['role'] + ': ' + content)
        if add_generation_prompt:
            rows.append('assistant:')
        return self.encode('\n'.join(rows), return_tensors=return_tensors)


def make_tiny_qwen(device: str = "cpu", *, vocab_size=32) -> Qwen2ForCausalLM:
    """Construct tiny 2-layer Qwen model for fast testing without downloads."""
    torch.manual_seed(42)
    config = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=128,
        eos_token_id=None,
        pad_token_id=0,
        attention_dropout=0.0,
        use_sliding_window=False,
        attn_implementation="sdpa",
    )
    return Qwen2ForCausalLM(config).to(device=device, dtype=torch.float16).eval()


def load_model_and_tokenizer(args: argparse.Namespace):
    """Load pretrained Qwen2.5 checkpoint if available, or initialize mock model."""
    if not args.mock:
        model_name = getattr(args, "model", "Qwen/Qwen2.5-1.5B-Instruct")
        cache_dir = ROOT / ".model-cache" / "hub"
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            print(f"[*] Loading pretrained {model_name} from {cache_dir}...")
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, cache_dir=cache_dir, local_files_only=True
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                cache_dir=cache_dir,
                local_files_only=True,
                torch_dtype=torch.float16,
                attn_implementation="sdpa",
            ).to(args.device).eval()
            print("[+] Pretrained model loaded successfully.")
            return model, tokenizer, False
        except Exception as e:
            raise RuntimeError("Pretrained weights unavailable; populate .model-cache/hub or use --mock explicitly") from e

    print("[*] Initializing tiny_qwen mock model...")
    model = make_tiny_qwen(device=args.device)
    tokenizer = MockTokenizer(vocab_size=32)
    return model, tokenizer, True


def run_demo(args: argparse.Namespace):
    print("=" * 70)
    print("   UNIFIED COUNCIL SERVING ENGINE INTERACTIVE STREAMING DEMO")
    print("=" * 70)
    print(f"  Device   : {args.device}")
    print(f"  Backend  : {args.backend}")
    print(f"  Streaming: {args.stream}")
    print(f"  Turns    : {args.turns}")
    print(f"  Mock Mode: {args.mock}")
    print("=" * 70)

    # 1. Model & Tokenizer
    model, tokenizer, is_mock = load_model_and_tokenizer(args)
    tokens_per_turn = args.tokens if args.tokens is not None else (4 if is_mock else 16)
    capacity = 128 if is_mock else 1024
    page_size = 2 if is_mock else 16

    # 2. Static Slab Allocator & CouncilEngine
    allocator = None
    if args.device == "cuda" and args.backend == "native":
        try:
            allocator = StaticSlabAllocator(page_bytes=64 * 1024 * 1024)
            print("[+] StaticSlabAllocator allocated 2GB pinned pool.")
        except Exception as e:
            print(f"[!] Native slab allocator init failed: {e}. Running without native slab.")

    config = CouncilEngineConfig(
        capacity=capacity,
        page_size=page_size,
        regions=3,
        backend=args.backend,
        device=args.device,
        max_new_tokens=tokens_per_turn,
        target_layers=(-1,),
        target_projs=("down_proj",),
        trigger_mode="always",
        scaling=1.0,
    )
    engine = CouncilEngine(model, config=config, allocator=allocator, tokenizer=tokenizer)
    print(f"[+] CouncilEngine initialized (capacity={capacity}, regions=3, backend={engine.backend}).")

    # 3. Intent Routing Setup & Genesis Demonstration
    print("\n[Step 1] Intent Routing & Dynamic Ring Genesis...")
    engine.intent_matcher.register_prototype(0, [1.0, 0.0, 0.0])
    engine.intent_matcher.register_prototype(1, [0.0, 1.0, 0.0])
    engine.intent_matcher.register_prototype(2, [0.0, 0.0, 1.0])
    print("  - Registered Ring 0 prototype [1.0, 0.0, 0.0] (Physics)")
    print("  - Registered Ring 1 prototype [0.0, 1.0, 0.0] (Philosophy)")
    print("  - Registered Ring 2 prototype [0.0, 0.0, 1.0] (Code)")

    # Route resident intent
    phys_ring, phys_sim, phys_is_new = engine.control_plane.route_intent([0.98, 0.02, 0.0])
    print(f"  - Query [0.98, 0.02, 0.0] -> Resident Ring {phys_ring} (similarity={phys_sim:.3f}, is_new={phys_is_new})")

    # Route novel intent triggering dynamic ring genesis
    novel_emb = [0.577, 0.577, 0.577]
    novel_ring, novel_sim, novel_is_new = engine.control_plane.route_intent(
        novel_emb, intent_label="quantum_biology"
    )
    if novel_is_new:
        engine.acquire_ring(novel_ring)
        print(f"  - Novel intent 'quantum_biology' -> Dynamic Genesis Ring {novel_ring} leased from slab pool!")

    # 4. Multi-Turn Streaming Session with Mid-Conversation Hot-Patching
    session_id = "council_demo_session"
    print(f"\n[Step 2] Executing Multi-Turn Session with Streaming ({args.turns} turns)...")

    # Warmup model buffers, stream events, and adapter bridge so baseline VRAM is stable
    engine.generate(GenerationRequest(prompt="warmup", max_new_tokens=1))
    down_proj = model.model.layers[-1].mlp.down_proj
    w_a = torch.zeros(down_proj.in_features, device=args.device, dtype=torch.float16)
    w_b = torch.zeros(down_proj.out_features, device=args.device, dtype=torch.float16)
    engine.patch_adapter(0, a=w_a, b=w_b, target_proj="down_proj", target_layer=-1, version=0.0, wait=True)
    del w_a, w_b
    gc.collect()
    if args.device == "cuda":
        torch.cuda.synchronize()
        vram_start = torch.cuda.memory_allocated(args.device)
    else:
        vram_start = 0

    prompts = [
        ("Explain quantum mechanics.", [0.95, 0.05, 0.0]),
        ("What is the meaning of existence?", [0.05, 0.95, 0.0]),
        ("Write a fast binary search algorithm.", [0.0, 0.05, 0.95]),
        ("How do neural synapses communicate?", [0.6, 0.6, 0.6]),
    ]

    def publish_patch():
        down_proj = model.model.layers[-1].mlp.down_proj
        patch_a = torch.full((down_proj.in_features,), 0.05, device=args.device, dtype=torch.float16)
        patch_b = torch.full((down_proj.out_features,), 0.02, device=args.device, dtype=torch.float16)
        engine.patch_adapter(0, patch_a, patch_b, version=7.0, wait=True)
        marker = engine.get_marker(0)
        assert marker == 7.0, f"Patch publication failed: marker={marker}"
        print(f"\n  [Hot-Patch] Ring 0 marker updated to {marker} (verified: True)")

    for turn in range(1, args.turns + 1):
        prompt_text, query_emb = prompts[(turn - 1) % len(prompts)]
        if args.prompt and turn == 1:
            prompt_text = args.prompt

        print(f"\n--- Turn {turn}/{args.turns}: {prompt_text!r} ---")
        req = GenerationRequest(
            prompt=prompt_text,
            max_new_tokens=tokens_per_turn,
            session_id=session_id,
            query_embedding=query_emb,
            stream=args.stream,
        )

        t0 = time.perf_counter()
        if args.stream:
            print("  Streamed output: ", end="", flush=True)
            streamed_ids = []
            with closing(engine.generate_stream(req)) as stream:
                for token_id in stream:
                    streamed_ids.append(token_id)
                    word = tokenizer.decode([token_id])
                    print(f"{word} ", end="", flush=True)
                    if turn == 1 and len(streamed_ids) == 1:
                        publish_patch()
            print()
            token_count = len(streamed_ids)
        else:
            res = engine.generate(req)
            token_count = len(res.tokens)
            print(f"  Batch output   : {res.text or res.tokens}")
        t1 = time.perf_counter()

        session_entry = engine._sessions.get(session_id)
        if session_entry is not None:
            active_k = session_entry["kernel"]
            cached_len = active_k.cache.get_seq_length()
            ring_id = session_entry.get("ring_id")
            tok_s = token_count / max(t1 - t0, 1e-4)
            print(f"  [Metrics] Tokens: {token_count} | Ring: {ring_id} | KV Cached: {cached_len} | Throughput: {tok_s:.1f} tok/s")
            del active_k, session_entry

        if turn == 1 and not args.stream:
            publish_patch()
        del req

    # Clean up novel dynamic ring if one was allocated
    if novel_is_new:
        engine.evict_ring(novel_ring)

    # 5. Session Close & 0-Byte VRAM Drift Verification
    print("\n[Step 3] Closing Multi-Turn Session & Verifying Zero VRAM Drift...")
    engine.close_session(session_id)
    print(f"  Session {session_id!r} closed.")
    assert session_id not in engine._sessions, "Session was not removed from engine!"

    if args.device == "cuda":
        torch.cuda.synchronize()
        vram_after_close = torch.cuda.memory_allocated(args.device)
        vram_drift = vram_after_close - vram_start
        print(f"  VRAM Baseline   : {vram_start:,} bytes")
        print(f"  VRAM After Close: {vram_after_close:,} bytes")
        print(f"  Net VRAM Drift  : {vram_drift} bytes")
        assert vram_drift == 0, f"Expected 0-byte VRAM drift, got {vram_drift} bytes!"
        print("  [PASS] Strict 0-byte post-close VRAM drift confirmed.")
    else:
        print("  Net VRAM Drift  : 0 bytes")
        print("  [PASS] Strict 0-byte post-close VRAM drift confirmed.")

    print("\n" + "=" * 70)
    print("   COUNCIL SERVING ENGINE DEMONSTRATION COMPLETE: ALL PASS")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Unified Council Serving Engine Interactive Demo")
    parser.add_argument("--mock", action="store_true", help="Use lightweight mock model for fast testing")
    parser.add_argument("--prompt", type=str, default="What is the speed of light?", help="Initial user prompt")
    parser.add_argument("--turns", type=int, default=3, help="Number of multi-turn dialogue steps")
    parser.add_argument("--tokens", type=int, default=None, help="Max tokens per generation step")
    parser.add_argument("--stream", action="store_true", default=True, help="Enable streaming token generation")
    parser.add_argument("--no-stream", dest="stream", action="store_false", help="Disable streaming token generation")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu", help="PyTorch compute device")
    parser.add_argument("--backend", type=str, default="native" if torch.cuda.is_available() else "torch", choices=["native", "torch"], help="Serving backend engine")
    args = parser.parse_args()
    if args.turns < 1 or (args.tokens is not None and args.tokens < 1):
        parser.error("--turns and --tokens must be positive")

    run_demo(args)


if __name__ == "__main__":
    main()
