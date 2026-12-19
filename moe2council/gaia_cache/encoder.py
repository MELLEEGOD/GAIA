"""Offline cosine features. No torch imports on the fallback path."""
from collections import Counter
import math
import os
from pathlib import Path
import re
import unicodedata

PREFIX = re.compile(r"^(?:(?:please|could you|can you|would you|tell me|give me|kindly)\s+)+", re.I)
ALIASES = {"colour": "color", "calculate": "compute", "explain": "describe",
           "capital city": "capital", "what's": "what is", "how do i": "how can I",
           "who's": "who is", "restart": "reboot"}


def canonical(text):
    text = " ".join(unicodedata.normalize("NFC", text).split()).replace("’", "'")
    text = PREFIX.sub("", text).strip().rstrip("?.!")
    for phrase, replacement in ALIASES.items():
        text = re.sub(r"\b"+phrase+r"\b", replacement, text, flags=re.I)
    text = re.sub(r"^(?:name|identify) the capital of ", "what is the capital of ", text, flags=re.I)
    return re.sub(r"^who is (\w+)'s manager$", r"who does \1 report to", text, flags=re.I)


def compatible(a, b):
    # Preserve argument order, signs, numbers, negations and case-sensitive identifiers.
    if a == b:
        return True
    if any(c in a+b for c in '\n\x60"{}=<>+-*/'):
        return False
    a, b = canonical(a), canonical(b)
    return bool(a and b and a[0].lower()+a[1:] == b[0].lower()+b[1:])


def stem(word):
    for end in ("ing", "ed", "s"):
        if len(word) > len(end)+3 and word.endswith(end):
            return word[:-len(end)]
    return word


def local_model():
    root = Path(os.getenv("HF_HUB_CACHE") or Path(os.getenv("HF_HOME", "~/.cache/huggingface")).expanduser()/"hub")
    for name in ("sentence-transformers--all-MiniLM-L6-v2", "BAAI--bge-small-en-v1.5",
                 "sentence-transformers--paraphrase-MiniLM-L6-v2"):
        for path in sorted((root/("models--"+name)/"snapshots").glob("*")):
            if not (path/"model.safetensors").exists():
                continue
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer
                with torch.device("cpu"):
                    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
                    model = AutoModel.from_pretrained(path, local_files_only=True,
                                                      use_safetensors=True).cpu().eval()
                return tok, model
            except (ImportError, ValueError, RuntimeError, OSError):
                continue


class Encoder:
    def __init__(self, tokenizer=None, detect=True):
        self.tokenizer = tokenizer
        self.local = local_model() if detect else None

    def encode(self, prompt):
        text = canonical(prompt).casefold() or prompt.casefold()
        terms = re.findall(r"\w+|[^\w\s]", text)
        vector = {}

        def add(prefix, counts, weight):
            norm = math.sqrt(sum(x*x for x in counts.values())) or 1
            vector.update({prefix+str(k): weight*x/norm for k, x in counts.items()})

        # Fixed inverse-frequency prior keeps persisted and new vectors comparable.
        words = Counter(map(stem, terms))
        add("w", {k: (1+math.log(n))*(.25 if k in {"a","the","is","of","what","to","do"} else 1)
                  for k, n in words.items()}, .8)
        add("c", Counter(text[i:i+n] for n in (3, 4, 5) for i in range(len(text)-n+1)), .45)
        # Truth-testing HF tokenizers can materialize the entire vocabulary.
        if self.tokenizer is not None:
            add("t", Counter(self.tokenizer.encode(text, add_special_tokens=False)), .35)
        if self.local:
            import torch
            tok, model = self.local
            with torch.inference_mode(), torch.device("cpu"):
                batch = tok(text, truncation=True, max_length=128, return_tensors="pt")
                hidden = model(**batch).last_hidden_state[0]
                pooled = hidden[0] if "bge-" in tok.name_or_path else hidden.mean(0)
                add("d", dict(enumerate(pooled.tolist())), 1.)
        norm = math.sqrt(sum(x*x for x in vector.values())) or 1
        return {k: v/norm for k, v in vector.items()}
