"""Isolated native checkpoint restart proof; invoked only by guarded GPU tests."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from benchmarks.benchmark_streaming_sessions import memory, drift
from examples.serve_council import load_model_and_tokenizer
from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("create", "load"), required=True)
    parser.add_argument("--rank", type=int, choices=(4, 8), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    if os.getenv("MOE2COUNCIL_TEST_NATIVE") != "1" or not torch.cuda.is_available():
        raise RuntimeError("Requires CUDA and MOE2COUNCIL_TEST_NATIVE=1")
    torch.set_num_threads(1)
    args.root.mkdir(parents=True, exist_ok=True)
    model, tokenizer, _ = load_model_and_tokenizer(argparse.Namespace(
        mock=args.mock, model="Qwen/Qwen2.5-1.5B-Instruct", device="cuda"))
    engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(capacity=128, regions=1,
        device="cuda", backend="native", rank=args.rank, target_layers=(-2, -1), trigger_mode="always"))
    assert engine.backend == "native"
    ids = torch.tensor([[2, 3, 4]], device="cuda")
    reference_path = args.root / "reference.json"
    evidence = dict(phase=args.phase, rank=args.rank, model="tiny" if args.mock else "Qwen/Qwen2.5-1.5B-Instruct", drift={})

    def generate(intent=None):
        try:
            result = engine.generate(GenerationRequest(input_ids=ids, max_new_tokens=4, session_id="proof", intent_label=intent))
            kernel = engine._sessions["proof"]["kernel"]
            logits = engine.allocator.run_on_compute_stream(lambda: kernel.last_decode_logits.cpu().clone())
            return dict(tokens=result.tokens, logits_bits=logits.view(torch.int16).tolist(),
                        text=tokenizer.decode(result.tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False))
        finally:
            engine.close_session("proof")

    def measured(name, operation):
        before = memory()
        start = perf_counter()
        result = operation()
        evidence[name + "_ms"] = (perf_counter() - start) * 1000
        evidence["drift"][name] = drift(before, memory())
        assert evidence["drift"][name] == dict(allocated=0, reserved=0, device_used=0), evidence
        return result

    try:
        if args.phase == "create":
            engine.register_intent_text("known", "tok_1" if args.mock else "Write Python code to sort numbers.", ring_id=0)
            adapters = [dict(target_layer=layer, target_proj=projection,
                             a=torch.linspace(-.02, .02, args.rank * row["in_features"]).view(args.rank, -1),
                             b=torch.linspace(-.02, .02, args.rank * row["out_features"]).view(-1, args.rank))
                        for (layer, projection), row in engine._adapter_layouts.items()]
            engine.patch_bundle(0, adapters, version=7, wait=True)
            reference = generate("known")
            reference["intents"] = engine.list_intents()
            reference_path.write_text(json.dumps(reference), encoding="utf-8")
            measured("save", lambda: engine.save_checkpoint("council.json", directory=args.root))
            measured("save_bundle", lambda: engine.save_checkpoint("bundle.json", ring_id=0, directory=args.root))
        else:
            generate()  # Warm identical graph/workspace shapes without loading any adapter.
            measured("load_bundle", lambda: engine.load_checkpoint("bundle.json", directory=args.root))
            measured("load", lambda: engine.load_checkpoint("council.json", directory=args.root))
            assert engine.get_marker(0, target_layer=-2) == engine.get_marker(0, target_layer=-1) == 7
            reference = json.loads(reference_path.read_text(encoding="utf-8"))
            assert engine.list_intents() == reference["intents"]
            actual = measured("session_close", lambda: generate("known"))
            assert actual["tokens"] == reference["tokens"]
            assert actual["logits_bits"] == reference["logits_bits"]
            evidence["restart_logits_bit_exact"] = True
            document = json.loads((args.root / "council.json").read_text(encoding="utf-8"))
            document["sha256"] = "0" * 64
            (args.root / "corrupt.json").write_text(json.dumps(document), encoding="utf-8")
            before_payload = engine.allocator.run_on_compute_stream(
                lambda: engine._ring_pages[0][:engine._total_adapter_numel].cpu().clone())
            epoch = engine._publication_epoch

            def reject():
                try:
                    engine.load_checkpoint("corrupt.json", directory=args.root)
                except ValueError:
                    return
                raise AssertionError("Corrupt checkpoint was accepted")

            measured("corruption_rejection", reject)
            after_payload = engine.allocator.run_on_compute_stream(
                lambda: engine._ring_pages[0][:engine._total_adapter_numel].cpu().clone())
            assert torch.equal(before_payload.view(torch.int16), after_payload.view(torch.int16))
            assert engine._publication_epoch == epoch
            evidence["corrupt_rejected_unchanged"] = True

        def teardown():
            for ring in tuple(engine._ring_pages):
                engine.evict_ring(ring)

        measured("teardown", teardown)
        evidence["status"] = "PASS"
        (args.root / (args.phase + "_result.json")).write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        print(json.dumps(evidence), flush=True)
    finally:
        for session in tuple(engine._sessions):
            engine.close_session(session)
        for ring in tuple(engine._ring_pages):
            engine.evict_ring(ring)


if __name__ == "__main__":
    main()
