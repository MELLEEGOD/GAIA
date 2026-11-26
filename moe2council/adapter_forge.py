"""Offline CPU conversion of PEFT factors and model deltas into GAIA checkpoints."""

import argparse
import json
import math
from pathlib import Path
import re

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from . import checkpoints
from .council_runtime import CouncilEngine, CouncilEngineConfig
from .loading import _shard_path, _weight_map


RANKS = (1, 4, 8, 16)
PEFT_KEY = re.compile(r"\.layers\.(\d+)\.mlp\.down_proj\.lora_([AB])(?:\.[^.]+)?\.weight$")


def local_config(path):
    path = Path(path)
    return AutoConfig.from_pretrained(path if path.is_dir() else path.parent, local_files_only=True)


def layout_engine(config, rank, layers, *, scaling=1., trigger_mode="always", regions=1):
    if type(rank) is not int or rank not in RANKS:
        raise ValueError("Use a target rank of 1, 4, 8 or 16")
    # Only dimensions are needed; never materialize random full model weights.
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    return CouncilEngine(model, config=CouncilEngineConfig(device="cpu", backend="torch", rank=rank,
        target_layers=tuple(layers), scaling=scaling, trigger_mode=trigger_mode, regions=regions))


def engine_for_layout(layout, regions=1):
    config = AutoConfig.for_model(**layout["model"])
    engine = layout_engine(config, layout["rank"], [row["layer"] for row in layout["adapters"]],
                           scaling=layout["scaling"], trigger_mode=layout["trigger_mode"], regions=regions)
    if checkpoints.canonical(checkpoints.layout_descriptor(engine)) != checkpoints.canonical(layout):
        raise ValueError("Unsupported or inconsistent down_proj checkpoint layout")
    return engine


def finite_matrix(value):
    value = value.detach().to(device="cpu", dtype=torch.float32)
    if value.ndim != 2 or not torch.isfinite(value).all():
        raise ValueError("Adapter weights must be finite matrices")
    return value


def half_factors(a, b):
    a, b = a.contiguous().half(), b.contiguous().half()
    if not a.isfinite().all() or not b.isfinite().all():
        raise ValueError("Adapter factors overflow FP16")
    return a, b


def svd_factors(matrix, rank):
    """Deterministic CPU truncated SVD, with zero padding for a wider target rank."""
    matrix = finite_matrix(matrix)
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    count = min(rank, len(s))
    a = torch.zeros((rank, matrix.shape[1]))
    b = torch.zeros((matrix.shape[0], rank))
    # Fix the arbitrary SVD signs so serialized factors are reproducible.
    signs = u[:, :count].gather(0, u[:, :count].abs().argmax(0).unsqueeze(0)).squeeze(0).sign()
    roots = s[:count].sqrt()
    a[:count] = vh[:count] * (roots * signs).unsqueeze(1)
    b[:, :count] = u[:, :count] * (roots * signs)
    return a, b


def project_factors(a, b, rank, scaling=1.):
    a, b = finite_matrix(a), finite_matrix(b)
    if a.shape[0] < 1 or b.shape[1] != a.shape[0] or not math.isfinite(scaling):
        raise ValueError("Invalid LoRA rank, shapes or scaling")
    if a.shape[0] == rank:
        return half_factors(a, b * scaling)
    # QR reduces the SVD to source-rank dimensions without forming dense BA.
    qb, rb = torch.linalg.qr(b * scaling, mode="reduced")
    qa, ra = torch.linalg.qr(a.T, mode="reduced")
    small_a, small_b = svd_factors(rb @ ra.T, rank)
    return half_factors(small_a @ qa.T, qb @ small_b)


def tensor_map(path):
    path = Path(path).resolve()
    if path.is_dir():
        return path, _weight_map(path)
    if path.suffix != ".safetensors" or not path.is_file():
        raise ValueError("Use a local safetensors file or model directory")
    from safetensors import safe_open
    with safe_open(path, framework="pt", device="cpu") as reader:
        return path.parent, {key: path.name for key in reader.keys()}


def read_tensor(root, mapping, key):
    from safetensors import safe_open
    if key not in mapping:
        raise ValueError(f"Missing model tensor: {key}")
    with safe_open(_shard_path(root, mapping[key]), framework="pt", device="cpu") as reader:
        return reader.get_tensor(key)


def pattern_value(config, name, layer, default):
    module = f"model.layers.{layer}.mlp.down_proj"
    matches = [value for pattern, value in config.get(name, {}).items()
               if module == pattern or module.endswith('.' + pattern) or re.fullmatch(pattern, module)]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous PEFT {name} for {module}")
    return matches[0] if matches else default


@torch.inference_mode()
def import_peft(source, base_model, output, rank=16):
    source = Path(source)
    config = json.loads((source / "adapter_config.json").read_text(encoding="utf-8"))
    if (config.get("peft_type", "LORA") != "LORA" or config.get("fan_in_fan_out")
            or config.get("use_dora") or config.get("use_rslora") or config.get("bias", "none") != "none"
            or config.get("modules_to_save")):
        raise ValueError("Only standard unbiased linear LoRA adapters are supported")
    safe = source / "adapter_model.safetensors"
    if safe.exists():
        from safetensors.torch import load_file
        tensors = load_file(safe, device="cpu")
    else:
        tensors = torch.load(source / "adapter_model.bin", map_location="cpu", weights_only=True)
    pairs = {}
    for key, value in tensors.items():
        match = PEFT_KEY.search(key)
        if match:
            layer, factor = int(match[1]), match[2]
            if factor in pairs.setdefault(layer, {}):
                raise ValueError("Duplicate down_proj LoRA factor")
            pairs[layer][factor] = value
    if not pairs or any(set(pair) != {"A", "B"} for pair in pairs.values()):
        raise ValueError("Use complete down_proj LoRA A/B pairs")
    engine = layout_engine(local_config(base_model), rank, sorted(pairs))
    patches = []
    for layer, pair in sorted(pairs.items()):
        source_rank = pattern_value(config, "rank_pattern", layer, config["r"])
        alpha = pattern_value(config, "alpha_pattern", layer, config["lora_alpha"])
        if type(source_rank) is not int or source_rank < 1 or pair["A"].shape[0] != source_rank:
            raise ValueError("PEFT rank metadata does not match its weights")
        a, b = project_factors(pair["A"], pair["B"], rank, float(alpha) / source_rank)
        patches.append(dict(target_layer=layer, a=a, b=b))
    engine.patch_bundle(0, patches, version=1, wait=True)
    return engine.save_checkpoint(output, ring_id=0)


@torch.inference_mode()
def extract_svd(base_model, specialist, output, rank=16, layers=None):
    base_config, specialist_config = local_config(base_model), local_config(specialist)
    fields = ("model_type", "hidden_size", "intermediate_size", "num_hidden_layers", "vocab_size",
              "num_attention_heads", "num_key_value_heads")
    if any(getattr(base_config, key) != getattr(specialist_config, key) for key in fields):
        raise ValueError("Base and specialist architectures must match")
    layers = list(range(base_config.num_hidden_layers)) if layers is None else sorted(layers)
    engine = layout_engine(base_config, rank, layers)
    base_root, base_map = tensor_map(base_model)
    specialist_root, specialist_map = tensor_map(specialist)
    errors = []
    for layer in layers:
        key = f"model.layers.{layer}.mlp.down_proj.weight"
        base = finite_matrix(read_tensor(base_root, base_map, key))
        delta = finite_matrix(read_tensor(specialist_root, specialist_map, key))
        if base.shape != delta.shape:
            raise ValueError("Specialist projection shapes must match the base")
        delta.sub_(base)
        del base
        a, b = half_factors(*svd_factors(delta, rank))
        norm = float(torch.linalg.vector_norm(delta))
        error = float(torch.linalg.vector_norm(b.float() @ a.float() - delta))
        errors.append(dict(layer=layer, relative_frobenius_error=error / norm if norm else 0.))
        engine.patch_bundle(0, [dict(target_layer=layer, a=a, b=b)], version=1, wait=True)
        del delta, a, b
    return dict(engine.save_checkpoint(output, ring_id=0), reconstruction=errors)


@torch.inference_mode()
def pack_council(bundles, output, *, intents=(), base_model=None):
    """Bundles maps destination ring IDs to files; unassigned Ring 0 stays unadapted."""
    if not bundles:
        raise ValueError("Supply at least one adapter bundle")
    states = {checkpoints.ring_id(ring): checkpoints.read_checkpoint(Path(path))["state"]
              for ring, path in bundles.items()}
    engine = engine_for_layout(next(iter(states.values()))["layout"])
    prepared = {}
    for ring, state in states.items():
        if state["kind"] != "adapter_bundle":
            raise ValueError("pack-council inputs must be single-ring adapter bundles")
        payloads, versions = checkpoints.validate_state(engine, state)
        old_ring = next(iter(payloads))
        prepared[ring] = (payloads[old_ring], { (ring, layer, proj): value
                         for (old, layer, proj), value in versions.items() })
    for ring, (payload, versions) in prepared.items():
        engine.acquire_ring(ring)
        engine._ring_pages[ring][:engine._total_adapter_numel].copy_(payload)
        engine._adapter_versions.update(versions)
    engine.control_plane._next_dynamic_ring_id = max(engine._ring_pages) + 1
    if any(row.get("seed_texts") is not None for row in intents):
        if base_model is None:
            raise ValueError("Text seeds require --base-model with local tokenizer and embeddings")
        root, mapping = tensor_map(base_model)
        embedding = read_tensor(root, mapping, "model.embed_tokens.weight")
        expected = (engine.model.config.vocab_size, engine.model.config.hidden_size)
        if tuple(embedding.shape) != expected or not embedding.isfinite().all():
            raise ValueError("Base token embedding table does not match the bundle")
        engine.model.set_input_embeddings(torch.nn.Embedding.from_pretrained(embedding, freeze=True))
        engine.tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    for row in intents:
        if row.get("ring_id") not in engine._ring_pages:
            raise ValueError("Intent must refer to a packed ring or Ring 0")
    if intents:
        engine.register_intents(list(intents))
    return engine.save_checkpoint(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("import-peft", "extract-svd"):
        child = commands.add_parser(command)
        child.add_argument("--base-model", type=Path, required=True)
        child.add_argument("--output", type=Path, required=True)
        child.add_argument("--rank", type=int, choices=RANKS, default=16)
        if command == "import-peft":
            child.add_argument("--source", type=Path, required=True)
        else:
            child.add_argument("--specialist", type=Path, required=True)
            child.add_argument("--layers", type=int, nargs="+")
    child = commands.add_parser("pack-council")
    child.add_argument("--bundle", action="append", required=True, metavar="RING=PATH")
    child.add_argument("--output", type=Path, required=True)
    child.add_argument("--intents", type=Path, help="JSON list of ring_id/label/seed_texts or embedding records")
    child.add_argument("--base-model", type=Path)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command == "pack-council":
        bundles = {}
        for value in args.pop("bundle"):
            ring, path = value.split("=", 1)
            ring = int(ring)
            if ring in bundles:
                parser.error("Duplicate destination ring")
            bundles[ring] = path
        args["bundles"] = bundles
        args["intents"] = json.loads(args["intents"].read_text(encoding="utf-8")) if args["intents"] else []
    result = {"import-peft": import_peft, "extract-svd": extract_svd, "pack-council": pack_council}[command](**args)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
