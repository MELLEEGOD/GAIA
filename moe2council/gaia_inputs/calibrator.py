"""Teacher-forced cross entropy through frozen, recomputed INT4 layers."""
import random
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .rings import parse


def boundary(tokenizer, ids):
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    return len(ids) - 1 - ids[::-1].index(end)


def prepare(tok, modality, examples):
    if not isinstance(examples, list) or not 1 <= len(examples) <= 32:
        raise ValueError("Expected 1..32 calibration examples")
    samples = []
    for row in examples:
        if not isinstance(row, dict) or row.keys() != {"data", "prompt", "target_text"}:
            raise ValueError("Expected data, prompt and target_text")
        prompt, text = row["prompt"], row["target_text"]
        if not all(isinstance(x, str) and 0 < len(x) <= 1024 and x.strip() for x in (prompt, text)):
            raise ValueError("Expected nonempty short prompt and target_text")
        ids = tok.apply_chat_template([dict(role="user", content=prompt)],
                                      add_generation_prompt=True, enable_thinking=False)
        target = tok.encode(text, add_special_tokens=False)
        if len(ids) > 96 or not 1 <= len(target) <= 16:
            raise ValueError("Limit formatted prompt to 96 tokens and target to 1..16 tokens")
        x, _ = parse(modality, row["data"])
        i = boundary(tok, ids)
        samples.append((x, ids[:i], ids[i:]+target[:-1], target))
    return samples


def frozen_layers(net, rows, device):
    # Right padding is causally invisible to every scored row.
    h = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
    rope = net.rotary_emb(h, torch.arange(h.size(1), device=device)[None])

    def block(x, layer):
        return layer(x, position_embeddings=rope, use_cache=False)[0]

    for layer in net.layers:
        if torch.is_grad_enabled():
            h = checkpoint(block, h, layer, use_reentrant=True, preserve_rng_state=False)
        else:
            h = block(h, layer)
    return h


def objective(model, ring, batch):
    net = model.model
    device = ring.norm.device
    rows, labels, positions = [], [], []
    for i, (x, left, right, target) in enumerate(batch):
        text = net.embed_tokens(torch.tensor(left+right, device=device))
        row = torch.cat((text[:len(left)], ring(x.to(device)), text[len(left):]))
        rows.append(row)
        positions.extend((i, t) for t in range(len(row)-len(target), len(row)))
        labels.extend(target)
    h = frozen_layers(net, rows, device)
    indices = torch.tensor(positions, device=device).T
    logits = model.lm_head(net.norm(h[indices[0], indices[1]]))
    return F.cross_entropy(logits.float(), torch.tensor(labels, device=device))


@torch.inference_mode(False)
def calibrate(model, ring, modality, examples, steps):
    if type(steps) is not int or not 1 <= steps <= 60:
        raise ValueError("Expected 1..60 calibration steps")
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("Calibration requires a frozen backbone")
    started = perf_counter()
    samples = prepare(model.tokenizer, modality, examples)
    width = max(len(a)+len(b)+ring.num_tokens for _, a, b, _ in samples)
    size = min(4, 192//width, 16//max(len(t) for _, _, _, t in samples), len(samples))
    if any(x.numel() > 4096 for x, *_ in samples):
        size = 1
    ring.cuda().train()
    optimizer = torch.optim.AdamW(ring.parameters(), lr=.002, foreach=False)
    batches = [samples[j:j+size] for j in range(0, len(samples), size)]

    @torch.no_grad()
    def evaluate():
        total = sum(len(t) for *_, t in samples)
        return sum(objective(model, ring, b).item()*sum(len(t) for *_, t in b)
                   for b in batches)/total

    start = evaluate()
    rng = random.Random(7)
    order = samples.copy()
    for j in range(steps):
        if j % len(batches) == 0:
            rng.shuffle(order)
        offset = (j % len(batches))*size
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model, ring, order[offset:offset+size])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ring.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    end = evaluate()
    ring.eval().cpu()
    return dict(loss_start=start, loss_end=end, steps=steps, elapsed_ms=(perf_counter()-started)*1000)
