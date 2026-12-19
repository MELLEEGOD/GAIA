"""Profile BailingMoE experts and export a prompt-routed GAIA v8 bundle."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast

from core.atomic_io import atomic_write
from moe2council.bailing_backbone import BailingBackbone
from moe2council.council_router import DOMAIN_SEEDS
from moe2council.expert_sheet import ExpertSheet, SheetSpec
from moe2council.gaia_v8 import backbone_parts, bounded_device


MODEL = "inclusionAI/Ring-mini-2.0"
REVISION = "e807a1d16dc358dd7fcc46f0ad243a743adc2439"
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
CALIBRATION = {
    "math": ["A cyclist rides 30 km in 75 minutes. What is their average speed in km/h?",
             "Find the derivative of x² sin(x). Show the derivation.",
             "Solve the system 2x + y = 5 and x - y = 1."],
    "reasoning": ["If C must precede A, and A must precede B, give every valid ordering.",
                  "Infer the missing item: 1A, 2C, 3E, __. Explain the pattern.",
                  "Describe a forest in precisely two sentences. Use the word green exactly once."],
    "coding": ["Implement a Python function that groups anagrams using a dictionary.",
               "Why does modifying a Python list during iteration skip elements? Fix the loop.",
               "Write a stable merge of two sorted integer arrays. Output only code."],
    "biology": ["Why do cells produce fewer ATP molecules without oxygen?",
                "Explain how alleles segregate during meiosis using a simple example.",
                "Which organelles participate in packaging proteins for secretion?"],
    "physics": ["Calculate the horizontal range of a projectile fired at 30 degrees on level ground.",
                "Compare voltage and current in series and parallel circuits.",
                "What changes in entropy when an ideal gas expands isothermally?"],
    "computer_use": ["The accessibility tree contains <button id='save'>Save</button>. Propose a click as JSON.",
                     'Select one call for a weather tool given {"parameters":{"city":"string"}} and city Dubai.',
                     "What read-only PowerShell command shows the current working directory?"],
}


class Source:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.config = json.loads((self.directory / "config.json").read_text(encoding="utf-8"))
        index = (self.directory / "model.safetensors.index.json").read_bytes()
        self.weight_map = json.loads(index)["weight_map"]
        if any(Path(shard).name != shard or not shard.endswith(".safetensors")
               for shard in self.weight_map.values()):
            raise ValueError("Source index must refer to local safetensors shards")
        missing = sorted({shard for shard in self.weight_map.values() if not (self.directory / shard).is_file()})
        if missing:
            raise FileNotFoundError(f"Ring-mini snapshot is incomplete: {', '.join(missing)}")
        self.index_sha256 = hashlib.sha256(index).hexdigest()
        with torch.device("meta"):
            self.backbone = BailingBackbone(self.config)

    def read(self, names, device="cpu", dtype=torch.float16):
        groups, tensors = defaultdict(list), {}
        for name in names:
            groups[self.weight_map[name]].append(name)
        for shard, keys in groups.items():
            with safe_open(self.directory / shard, framework="pt") as weights:
                for key in keys:
                    tensors[key] = weights.get_tensor(key).to(device=device, dtype=dtype, copy=True)
        return tensors

    def part(self, name, module, device="cpu", dtype=torch.float16):
        prefix = {"embeddings": "model.word_embeddings", "norm": "model.norm", "head": "lm_head"}
        path = prefix.get(name)
        sparse_layer = False
        if path is None:
            index = int(name.removeprefix("layer-"))
            sparse_layer = index >= self.config["first_k_dense_replace"]
            path = f"model.layers.{index}"
        remap = {local: f"{path}.{local}" for local in module.state_dict()}
        if sparse_layer:
            remap = {local: source.replace(".mlp.", ".mlp.shared_experts.") for local, source in remap.items()}
        values = self.read(remap.values(), device, dtype)
        return {local: values[source] for local, source in remap.items()}


def expert_path(layer, expert):
    return f"model.layers.{layer}.mlp.experts.{expert}"


def route_tokens(cfg, hidden, gate, bias):
    """Original sigmoid, expert bias, group selection and normalized top-k."""
    scores = F.linear(hidden.float(), gate.float()).sigmoid()
    routed = scores + bias
    groups, selected_groups = cfg["n_group"], cfg["topk_group"]
    grouped = routed.reshape(-1, groups, cfg["num_experts"] // groups)
    best_groups = grouped.topk(2, dim=-1).values.sum(dim=-1).topk(selected_groups, dim=-1).indices
    mask = torch.zeros_like(grouped[:, :, 0], dtype=torch.bool).scatter_(1, best_groups, True)
    indices = grouped.masked_fill(~mask[..., None], -torch.inf).reshape_as(scores).topk(
        cfg["num_experts_per_tok"], dim=-1).indices
    weights = scores.gather(1, indices)
    if cfg["norm_topk_prob"] and weights.shape[1] > 1:
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    return scores, indices, weights * cfg["routed_scaling_factor"]


@torch.inference_mode()
def profile(source, tokenizer, calibration, *, device, max_prompt_tokens, batch_size=24,
            calibrate_scales=False, yarn_factor=4.):
    device = bounded_device(device)
    cfg, backbone = source.config, source.backbone
    dtype = torch.bfloat16 if device.type == "cpu" or torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    if cfg["score_function"] != "sigmoid" or not cfg["moe_router_enable_expert_bias"]:
        raise ValueError("Expected grouped, bias-corrected sigmoid routing")
    if calibrate_scales:
        with torch.device("meta"):
            backbone = BailingBackbone(export_config(cfg, yarn_factor))
    embed = source.part("embeddings", backbone.word_embeddings, dtype=dtype)["weight"]
    states = []
    for domain, prompts in calibration.items():
        for prompt in prompts:
            text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                 tokenize=False, add_generation_prompt=True)
            ids = tokenizer(text, max_length=max_prompt_tokens, truncation=True,
                            return_tensors="pt", add_special_tokens=False).input_ids
            states.append((domain, F.embedding(ids, embed)))
    del embed
    rows = []
    for index, skeleton in enumerate(backbone.layers):
        # The next layer receives only CPU hidden states from the just-finished block.
        with torch.device("meta"):
            layer = type(skeleton)(backbone.config, index)
        layer.load_state_dict(source.part(f"layer-{index:02d}", skeleton, device, dtype), assign=True)
        sparse = index >= cfg["first_k_dense_replace"]
        if sparse:
            gate_path = f"model.layers.{index}.mlp.gate"
            tensors = source.read((f"{gate_path}.weight", f"{gate_path}.expert_bias"), device, torch.float32)
            samples = []
            domains = {domain: dict(tokens=0, hits=torch.zeros(cfg["num_experts"], dtype=torch.int64),
                                    probabilities=torch.zeros(cfg["num_experts"], dtype=torch.float64))
                       for domain in calibration}
        for start in range(0, len(states), batch_size):
            group = states[start:start + batch_size]
            attended, inputs = [], []
            for _, hidden in group:
                hidden = hidden.to(device)
                position = torch.arange(hidden.shape[1], device=device)
                hidden = layer.attend(hidden, position, backbone.rope(position, dtype))
                attended.append(hidden)
                inputs.append(layer.post_attention_layernorm(hidden).squeeze(0))
            updates = [layer.mlp(x) for x in inputs]
            if sparse:
                deltas = profile_experts(source, index, group, inputs, domains,
                                         tensors[f"{gate_path}.weight"], tensors[f"{gate_path}.expert_bias"])
                if calibrate_scales:
                    samples.extend((domain, x.cpu(), ref.cpu())
                                   for (domain, _), x, ref in zip(group, inputs, deltas))
                updates = [shared + routed for shared, routed in zip(updates, deltas)]
            states[start:start + batch_size] = [(domain, (hidden + update).cpu())
                for (domain, _), hidden, update in zip(group, attended, updates)]
        if sparse:
            rows.append(dict(layer=index, domains={
                domain: dict(tokens=stats["tokens"], activation_count=stats["hits"].tolist(),
                             activation_frequency=(stats["hits"] / stats["tokens"]).tolist(),
                             mean_router_probability=(stats["probabilities"] / stats["tokens"]).tolist())
                for domain, stats in domains.items()}))
            if calibrate_scales:
                rows[-1]["calibration"] = calibrate_layer(
                    source, index, samples, rows[-1]["domains"], tensors[f"{gate_path}.weight"],
                    tensors[f"{gate_path}.expert_bias"])
        del layer, attended, inputs, updates
        print(f"Profiled layer {index + 1}/{cfg['num_hidden_layers']}", flush=True)
    return dict(index_sha256=source.index_sha256, config_sha256=config_digest(cfg),
                calibration=calibration, calibrated_yarn=yarn_factor if calibrate_scales else None, max_prompt_tokens=max_prompt_tokens, layers=rows)


def profile_experts(source, layer, group, inputs, domains, gate, bias):
    flat = torch.cat(inputs)
    scores, routed, weights = route_tokens(source.config, flat, gate, bias)
    lengths = [len(x) for x in inputs]
    for (domain, _), selected, probs in zip(group, routed.split(lengths), scores.split(lengths)):
        stats = domains[domain]
        stats["tokens"] += len(selected)
        stats["hits"] += torch.bincount(selected.cpu().flatten(), minlength=source.config["num_experts"])
        stats["probabilities"] += probs.sum(dim=0).cpu()
    residual = torch.zeros_like(flat, dtype=torch.float32)
    for expert in routed.unique().tolist():
        token, slot = (routed == expert).nonzero(as_tuple=True)
        delta = expert_output(source, layer, expert, flat[token]) * weights[token, slot, None]
        residual.index_add_(0, token, delta)
    return residual.to(flat.dtype).split(lengths)


def expert_output(source, layer, expert, x):
    names = [f"{expert_path(layer, expert)}.{proj}.weight" for proj in PROJECTIONS]
    weights = source.read(names, x.device, x.dtype)
    h = F.silu(F.linear(x, weights[names[0]])) * F.linear(x, weights[names[1]])
    return F.linear(h, weights[names[2]]).float()


def ranked_experts(stats):
    return sorted(range(len(stats["activation_count"])), reverse=True,
                  key=lambda i: (stats["activation_count"][i], stats["mean_router_probability"][i], -i))


def calibrate_layer(source, layer, samples, domains, gate, bias):
    """Fit on teacher activations. Keep sigmoid variability even with a single slot."""
    cfg = source.config
    # Center each gate on the calibration corpus. The source bias is in
    # probability units, so convert the corrected midpoint to logit space.
    logits = F.linear(torch.cat([x for _, x, _ in samples]).to(gate.device).float(), gate)
    offsets = torch.logit((.5 + bias).clamp(.2, .8)) - logits.median(dim=0).values
    observations = []
    for domain, stats in domains.items():
        picks = ranked_experts(stats)[:2]
        xs, refs = zip(*[(x, ref) for label, x, ref in samples if label == domain])
        x = torch.cat(xs).to(gate.device)
        outputs = torch.stack([expert_output(source, layer, expert, x) for expert in picks], dim=1)
        # Only the 2x2 Gram matrix is needed to evaluate mixture norms.
        gram = outputs @ outputs.transpose(1, 2)
        centered = F.linear(x.float(), gate[picks], offsets[picks])
        observations.append((centered.cpu(), gram.cpu(), torch.cat(refs).float().norm(dim=-1)))
    centered, gram, target = (torch.cat(parts).double() for parts in zip(*observations))
    result = {}
    for k in (1, 2):
        candidates = []
        for shift in (-1., -.5, 0., .5, 1.):
            scores = (centered[:, :k] + shift).sigmoid()
            if k > 1 and cfg["norm_topk_prob"]:
                scores /= scores.sum(-1, keepdim=True).clamp_min(1e-20)
            scores *= cfg["routed_scaling_factor"]
            norms = (scores[:, :, None] * gram[:, :k, :k] * scores[:, None, :]).sum((1, 2)).clamp_min(0).sqrt()
            if not torch.isfinite(norms).all() or norms.norm() == 0 or target.norm() == 0:
                raise ValueError(f"Degenerate routing calibration in layer {layer}")
            # Ring-mini has rare activation spikes thousands of times the
            # median. A specialist lacking that expert cannot reproduce them.
            # Fit RMS on ordinary tokens, then compare empirical quantiles.
            keep = (target <= 8 * target.median()) & (norms <= 8 * norms.median())
            reference, candidate = target[keep], norms[keep]
            if not reference.norm() or not candidate.norm():
                continue
            gain = (reference.norm() / candidate.norm()).item()
            error = (candidate.sort().values * gain - reference.sort().values).square().mean().item()
            candidates.append((error, abs(shift), shift, gain))
        if not candidates:
            raise ValueError(f"No usable calibration tokens in layer {layer}")
        _, _, shift, gain = min(candidates)
        result[str(k)] = dict(gain=gain, bias=(offsets + shift).cpu().tolist())
    return result


def export_config(cfg, yarn_factor):
    runtime = dict(cfg)
    if yarn_factor != 1:
        if cfg.get("rope_scaling") is not None:
            raise ValueError("Choose a YaRN factor only for a source with unscaled RoPE")
        runtime["rope_scaling"] = dict(rope_type="yarn", factor=yarn_factor)
    runtime["gaia_context_length"] = int(cfg["max_position_embeddings"] * yarn_factor)
    return runtime


def config_digest(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def export(source, tokenizer, measurements, output, *, experts_per_domain, yarn_factor):
    cfg = source.config
    layers = list(range(cfg["first_k_dense_replace"], cfg["num_hidden_layers"]))
    if (measurements["index_sha256"] != source.index_sha256 or measurements["config_sha256"] != config_digest(cfg)
            or [row["layer"] for row in measurements["layers"]] != layers):
        raise ValueError("Profile and source checkpoint differ")
    choices = {domain: [] for domain in DOMAIN_SEEDS}
    for row in measurements["layers"]:
        for domain in DOMAIN_SEEDS:
            stats = row["domains"][domain]
            ranked = ranked_experts(stats)
            choices[domain].append(ranked[:experts_per_domain])
    # Share a physical column when two domains have the same stitched selection.
    columns, stitched = {}, []
    for domain, picks in choices.items():
        columns[domain] = []
        for selection in zip(*picks):
            if selection not in stitched:
                stitched.append(selection)
            columns[domain].append(stitched.index(selection))
    sheet = ExpertSheet(SheetSpec(len(stitched), cfg["hidden_size"], cfg["moe_intermediate_size"], len(layers)),
                        pin_memory=False)
    for slot, layer in enumerate(layers):
        gate_key = f"model.layers.{layer}.mlp.gate.weight"
        gate = source.read((gate_key,))[gate_key]
        tensors = {}
        for column, experts in enumerate(stitched):
            expert = experts[slot]
            cell = sheet.cell(column, slot)
            if expert not in tensors:
                prefix = expert_path(layer, expert)
                names = [f"{prefix}.{proj}.weight" for proj in PROJECTIONS]
                tensors[expert] = source.read(names)
            for proj in PROJECTIONS:
                cell[proj].copy_(tensors[expert][f"{expert_path(layer, expert)}.{proj}.weight"])
            cell["router"].copy_(gate[expert])
    runtime_config = export_config(cfg, yarn_factor)
    manifest = dict(format="gaia-v8-fp16", config=runtime_config, columns=columns, original_expert_ids=stitched,
                    source_index_sha256=source.index_sha256, context_positions=runtime_config["gaia_context_length"])
    if measurements.get("calibrated_yarn") is not None:
        if measurements["calibrated_yarn"] != yarn_factor:
            raise ValueError("Calibrate and export with the same YaRN factor")
        manifest["calibration"] = {
            k: [dict(gain=row["calibration"][k]["gain"],
                     bias=[row["calibration"][k]["bias"][ids[i]] for ids in stitched])
                for i, row in enumerate(measurements["layers"])] for k in ("1", "2")}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".gaia-v8-") as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        backbone_parameters = 0
        for name, module in backbone_parts(source.backbone):
            values = source.part(name, module)
            if not all(value.isfinite().all() for value in values.values()):
                raise ValueError(f"Nonfinite FP16 tensor in {name}")
            backbone_parameters += sum(value.numel() for value in values.values())
            save_file(values, bundle / f"{name}.safetensors")
        del values
        sheet.validate_finite()
        sheet.save(bundle / "experts.sheet")
        tokenizer.save_pretrained(bundle)
        manifest["backbone_parameters"] = backbone_parameters
        expert_parameters = len(layers) * cfg["hidden_size"] * (3 * cfg["moe_intermediate_size"] + 1)
        manifest["total_parameters"] = backbone_parameters + expert_parameters * len(stitched)
        manifest["max_prompt_active_parameters"] = backbone_parameters + expert_parameters * min(2, len(stitched))
        atomic_write(bundle / "backbone.json", json.dumps(manifest, indent=2).encode())
        bundle.rename(output)
    print(f"Exported {manifest['total_parameters']:,} parameters to {output}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibrate-scales", action="store_true",
                        help="Profile and fit both slot counts at the exported YaRN factor")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--export-sheet", action="store_true")
    parser.add_argument("--source", type=Path, help="Local Ring-mini safetensors snapshot")
    parser.add_argument("--calibration", type=Path, help="JSON object with one list of prompts per domain")
    parser.add_argument("--profile-path", type=Path, default=ROOT / "local_outputs/gaia_v8_profile.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "local_checkpoints/gaia_v8")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-prompt-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--experts-per-domain", type=int, choices=(1, 2), default=2)
    parser.add_argument("--yarn-factor", type=float, default=4.)
    args = parser.parse_args(argv)
    args.profile = args.profile or args.calibrate_scales
    if not (args.profile or args.export_sheet):
        parser.error("Pass --profile, --export-sheet, or both")
    if args.export_sheet and args.output_dir.exists():
        parser.error("The export directory must not exist")
    if args.export_sheet and not args.profile and not args.profile_path.is_file():
        parser.error("Pass --profile or provide an existing --profile-path")
    if args.max_prompt_tokens < 1 or args.batch_size < 1 or args.yarn_factor < 1 or not math.isfinite(args.yarn_factor):
        parser.error("Use positive token and batch sizes and a finite YaRN factor >= 1")
    source = Source(args.source or snapshot_download(MODEL, revision=REVISION,
                    allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.model", "*.txt"]))
    tokenizer = PreTrainedTokenizerFast.from_pretrained(source.directory, local_files_only=True)
    if args.profile:
        calibration = json.loads(args.calibration.read_text(encoding="utf-8")) if args.calibration else CALIBRATION
        if (not isinstance(calibration, dict) or set(calibration) != set(DOMAIN_SEEDS)
                or any(not isinstance(rows, list) or not rows or
                       any(not isinstance(text, str) or not text.strip() for text in rows)
                       for rows in calibration.values())):
            parser.error("Calibration must supply nonempty prompt lists for all six domains")
        device = bounded_device(args.device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        measurements = profile(source, tokenizer, calibration, device=device, max_prompt_tokens=args.max_prompt_tokens,
                               batch_size=args.batch_size, calibrate_scales=args.calibrate_scales, yarn_factor=args.yarn_factor)
        measurements["device"] = str(device)
        measurements["peak_vram_bytes"] = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
        args.profile_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(args.profile_path, json.dumps(measurements, indent=2, allow_nan=False).encode())
    if args.export_sheet:
        measurements = json.loads(args.profile_path.read_text(encoding="utf-8"))
        export(source, tokenizer, measurements, args.output_dir, experts_per_domain=args.experts_per_domain,
               yarn_factor=args.yarn_factor)


if __name__ == "__main__":
    main()
