"""Mean-pooled intent vectors from the existing embedding table, computed on CPU."""

from collections import Counter
import math
import re

import torch


STOPWORDS = frozenset("a an the and or of to in on at for from with by is are was were be been it its this that these those i you we they he she please can could would should do does did me my your our as about tell give write explain show how what why when which".split())


def intent_tokens(tokenizer, text):
    if tokenizer is None:
        raise ValueError("Text intents require a tokenizer")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Use nonempty intent text")
    words = [word for word in re.findall(r"\w+", text) if word.lower() not in STOPWORDS]
    # Preserve a usable vector for filler-only requests; thresholding can abstain.
    filtered = " ".join(words) if words else text
    encoded = tokenizer.encode(filtered, return_tensors="pt")
    return torch.as_tensor(encoded).reshape(-1).tolist()


def intent_idf(tokenizer, texts, labels=None):
    documents = [set(intent_tokens(tokenizer, text)) for text in texts]
    counts = Counter(token for document in documents for token in document)
    weights = {token: 1. + math.log((1 + len(documents)) / (1 + count)) for token, count in counts.items()}
    if labels is not None:
        if len(labels) != len(documents):
            raise ValueError('Intent labels must align with seed documents')
        by_label = {}
        for label, document in zip(labels, documents):
            by_label.setdefault(label, Counter()).update(document)
        # Repeated domain cues should survive pooling among unrelated names/numbers.
        for token, count in counts.items():
            strongest = max(group[token] for group in by_label.values())
            weights[token] *= 1. + math.log1p(strongest / (1 + count - strongest))
    return weights


@torch.inference_mode()
def encode_intent_text(model, tokenizer, text, idf=None):
    if tokenizer is None:
        raise ValueError("Text intents require a tokenizer")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Use nonempty intent text")
    return encode_intent_tokens(model, intent_tokens(tokenizer, text), idf)


@torch.inference_mode()
def encode_intent_tokens(model, ids, idf=None):
    if not ids:
        raise ValueError("Intent text must contain at least one token")
    weight = model.get_input_embeddings().weight.detach()
    pooled = torch.zeros(weight.shape[1], device="cpu", dtype=torch.float32)
    for token, count in Counter(ids).items():
        if not 0 <= token < weight.shape[0]:
            raise ValueError("Intent token is outside the embedding vocabulary")
        # Preserve dtype for D2H, then convert on CPU: combined device/dtype
        # conversion can allocate a temporary float32 tensor on the GPU.
        pooled.add_(weight[token].cpu().float(), alpha=(count if idf is None else math.sqrt(count) * idf.get(token, 1.)))
    norm = pooled.norm().item()
    if not torch.isfinite(pooled).all() or not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Intent embedding must be finite and nonzero")
    return pooled.div_(norm).tolist()


def encode_intent_seeds(model, tokenizer, seed_texts):
    if isinstance(seed_texts, str):
        seed_texts = [seed_texts]
    if not isinstance(seed_texts, (list, tuple)) or not seed_texts:
        raise ValueError("Use a nonempty list of seed texts")
    vectors = [encode_intent_text(model, tokenizer, text) for text in seed_texts]
    pooled = torch.tensor(vectors, device="cpu", dtype=torch.float32).mean(0)
    norm = pooled.norm().item()
    if not torch.isfinite(pooled).all() or not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Intent seeds must have a finite nonzero mean")
    return pooled.div_(norm).tolist()


def evaluate_router_confusion(engine, examples):
    """Evaluate held-out (text, expected_ring) pairs without allocating GPU state."""
    confusion, correct, rows = {}, 0, []
    for text, expected in examples:
        vector = encode_intent_text(engine.model, engine.tokenizer, text, engine._intent_idf)
        ring, similarity = engine.match_text_intent(vector)
        confusion.setdefault(str(expected), {}).setdefault(str(ring), 0)
        confusion[str(expected)][str(ring)] += 1
        correct += ring == expected
        rows.append(dict(text=text, expected=expected, predicted=ring, similarity=similarity))
    return dict(total=len(rows), correct=correct, accuracy=correct / len(rows) if rows else 0.,
                confusion=confusion, cases=rows)
