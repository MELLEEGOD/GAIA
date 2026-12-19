"""Forge rank-eight MLP residuals from paired Qwen3 activations."""
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors.torch import save, load_file

from core.atomic_io import atomic_write
from ..gaia_control.protocols import ExpertMetadata


# Each pair supplies domain context for the same suffix. The fit never sees
# the verification turns or their answers.
CORPUS = {
    "math": ("Use arithmetic and algebra to solve mathematical problems.", [
        "Solve the equation 7x + 9 = 37 for x.",
        "Find the derivative of x squared.",
        "What is the product of 17 and 4?",
        "Calculate 38 + 11 minus 6.",
        "Simplify the fraction 18/30.",
        "Factor the polynomial x^2 - 16.",
        "Find the area of a circle of radius 8.",
        "What is 12 times 13? Answer with a number."]),
    "code": ("Write correct, idiomatic source code and explain programming syntax.", [
        "Write a Python function to reverse a string.",
        "Implement a JavaScript function that sorts an array.",
        "What does print(len([1, 2])) output in Python?",
        "Return a list comprehension for even numbers.",
        "Show the syntax for a for loop in Python.",
        "Write SQL code to select rows from a table.",
        "How do I define a class in Java?",
        "Give a Python expression to convert text to uppercase."]),
    "systems": ("Analyze computer architecture, operating systems and networking.", [
        "How does an operating system schedule threads?",
        "Explain virtual memory and page faults.",
        "Which Linux command lists running processes?",
        "What is the role of a CPU cache?",
        "Which network protocol provides reliable delivery?",
        "Explain TCP versus UDP in networking.",
        "What does the Linux kernel do?",
        "Describe RAM and disk storage in a computer."]),
}


def chat(tokenizer, prompt):
    return tokenizer.apply_chat_template([dict(role="user", content=prompt)],
        add_generation_prompt=True, return_tensors="pt", enable_thinking=False).cuda()


class Activation:
    """Pool early contextual residuals. Ignore Qwen's chat framing."""
    def __init__(self, model, ids):
        self.layer = model.model.layers[1].input_layernorm
        self.ids = ids[0].tolist()
        tok = model.tokenizer
        user = tok.encode("<|im_start|>user\n", add_special_tokens=False)
        end = tok.convert_tokens_to_ids("<|im_end|>")
        self.start, self.stop = 0, len(self.ids)
        for i in reversed(range(len(self.ids))):
            if self.ids[i:i+len(user)] == user:
                self.start = i + len(user)
                break
        if end in self.ids[self.start:]:
            self.stop = self.ids.index(end, self.start)
        self.rows = []

    def __enter__(self):
        self.handle = self.layer.register_forward_hook(
            lambda m, args, out: self.rows.append(out[0]))
        return self

    def __exit__(self, *exc):
        self.handle.remove()

    def vector(self):
        # The paged predictor can probe the final <=32 positions before the
        # real append. Retain the actual tail exactly once.
        rows = self.rows
        if sum(map(len, rows)) > len(self.ids):
            rows = rows[:-2] + rows[-1:]
        if self.start >= self.stop:
            raise ValueError("Empty prompt body")
        # Pool in prefill-sized pieces, without a full 32K float workspace.
        offset, sums = 0, []
        for block in rows:
            end = offset + len(block)
            if end > self.start and offset < self.stop:
                body = block[max(0, self.start-offset):self.stop-offset]
                sums.append(F.normalize(body.float(), dim=-1).sum(0))
            offset = end
        return (torch.stack(sums).sum(0) / (self.stop-self.start)).cpu()


def ridge(inputs, deltas):
    """Dual ridge regression, one basis row per paired observation."""
    x, y = inputs.float(), deltas.float()
    gram = x @ x.T
    gram.diagonal().add_(0.05 * gram.diagonal().mean())
    a = torch.linalg.solve(gram, x)
    return a.half().contiguous(), y.T.half().contiguous()


@torch.inference_mode()
def forge(cache, directory):
    model = cache.model
    if cache.length or model.factors.any():
        raise ValueError("Forge with an empty session and detached experts")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    factors, means, records = {}, [], []
    for index, (domain, (instruction, samples)) in enumerate(CORPUS.items()):
        layer = 32 + index
        features, inputs, deltas = [], [], []
        mlp = model.model.layers[layer].mlp
        for prompt in samples:
            ids = chat(model.tokenizer, prompt)
            teacher = model.tokenizer.encode(instruction + "\n", return_tensors="pt").cuda()
            pairs = []

            def capture(m, args, out):
                pairs.append((args[0][0, -1], out[0, -1]))

            with mlp.register_forward_hook(capture):
                with Activation(model, ids) as activation:
                    cache.readout(ids)
                cache.readout(torch.cat((teacher, ids), dim=1))
            features.append(activation.vector())
            (x, base), (_, guided) = pairs
            inputs.append(x)
            deltas.append(guided - base)
        a, b = ridge(torch.stack(inputs), torch.stack(deltas))
        if not a.any() or not b.any() or not all(torch.isfinite(t).all() for t in (a, b)):
            raise ValueError("Degenerate expert fit")
        factors[domain + ".A"], factors[domain + ".B"] = a.cpu(), b.cpu()
        means.append(torch.stack(features).mean(0))
        records.append(dict(expert_id=domain, domain=domain, version="1.0", rank=len(a),
                            size_bytes=a.nbytes+b.nbytes, tags=["ridge", f"layer-{layer}"]))
    means = torch.stack(means)
    factors["center"] = means.mean(0)
    for record, vec in zip(records, F.normalize(means - factors["center"])):
        record["signature_vec"] = vec.tolist()
    metadata = ExpertMetadata(schema_version="1.0", experts=records)
    atomic_write(root / "experts.safetensors", save(factors))
    atomic_write(root / "ExpertMetadata.json", metadata.to_json().encode())
    return metadata


def install(store, directory):
    root = Path(directory)
    metadata = ExpertMetadata.from_json((root / "ExpertMetadata.json").read_text())
    tensors = load_file(root / "experts.safetensors")
    for e in metadata.experts:
        a, b = tensors[e.expert_id+".A"], tensors[e.expert_id+".B"]
        if len(a) != e.rank or a.nbytes + b.nbytes != e.size_bytes:
            raise ValueError("Inconsistent expert manifest")
        store.pin(e.expert_id, int(e.tags[-1].removeprefix("layer-")), a, b)
    # Keep external scouts resident at reduced gain until promotion.
    store.scout_gain = 0.1
    return metadata, tensors["center"]
