"""Request-local token sampling and text stop holdback, outside CUDA capture."""

from dataclasses import dataclass, fields
import math

import torch


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    seed: int | None = None

    def __post_init__(self):
        for name in ("temperature", "top_p", "repetition_penalty"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.temperature < 0 or not 0 < self.top_p <= 1 or self.repetition_penalty <= 0:
            raise ValueError("Use temperature >= 0, 0 < top_p <= 1, repetition_penalty > 0")
        if type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**63):
            raise ValueError("seed must be an integer in [0, 2**63)")

    @classmethod
    def from_request(cls, request):
        return cls(**{item.name: getattr(request, item.name) for item in fields(cls)})

    @property
    def needs_sampler(self):
        return self.temperature != 0 or self.repetition_penalty != 1


class TokenSampler:
    """Queue tensor operations on the caller's stream; never read GPU values on host."""

    def __init__(self, config, input_ids, vocab_size, history=()):
        self.config = config
        self.generator = torch.Generator(device=input_ids.device)
        self.generator.manual_seed(config.seed) if config.seed is not None else self.generator.seed()
        self.seen = torch.zeros((1, vocab_size), dtype=torch.bool, device=input_ids.device)
        self.seen.scatter_(1, input_ids, True)
        if history:
            self.seen.scatter_(1, torch.tensor([history], device=input_ids.device, dtype=torch.long), True)

    def __call__(self, logits):
        config = self.config
        scores = logits.float().clone()
        if config.repetition_penalty != 1:
            penalized = torch.where(scores < 0, scores * config.repetition_penalty, scores / config.repetition_penalty)
            scores = torch.where(self.seen, penalized, scores)
        if config.temperature == 0:
            token = scores.argmax(-1)
        else:
            scores.sub_(scores.max(-1, keepdim=True).values)
            scores.div_(max(config.temperature, torch.finfo(scores.dtype).tiny))
            if config.top_k:
                cutoff = scores.topk(min(config.top_k, scores.shape[-1])).values[:, -1:]
                scores.masked_fill_(scores < cutoff, -float("inf"))
            if config.top_p < 1:
                ordered, indices = scores.sort(descending=True)
                probabilities = ordered.softmax(-1)
                cumulative = probabilities.cumsum(-1)
                # Retain the token that crosses the threshold, including the top token.
                remove = cumulative - probabilities >= config.top_p
                ordered.masked_fill_(remove, -float("inf"))
                scores.scatter_(1, indices, ordered)
            # Exponential races implement categorical sampling without multinomial's
            # host-visible probability validation or consuming the global RNG.
            noise = torch.empty_like(scores).exponential_(generator=self.generator)
            token = (scores - noise.log()).argmax(-1)
        self.seen.scatter_(1, token.view(1, 1), True)
        return token


def validate_stop(stop):
    if stop is None:
        return ()
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, (list, tuple)) or not stop or any(not isinstance(text, str) or not text for text in stop):
        raise ValueError("stop must be a nonempty string or list of nonempty strings")
    return tuple(stop)


class StopBuffer:
    """Emit only text that cannot become part of a stop string on the next feed."""

    def __init__(self, stops=()):
        self.stops = tuple(stops)
        self.pending = ""
        self.stopped = False

    def feed(self, text):
        if self.stopped:
            return ""
        self.pending += text
        positions = [self.pending.find(stop) for stop in self.stops if stop in self.pending]
        if positions:
            result = self.pending[:min(positions)]
            self.pending = ""
            self.stopped = True
            return result
        hold = max((length for stop in self.stops for length in range(1, min(len(stop), len(self.pending)) + 1)
                    if self.pending.endswith(stop[:length])), default=0)
        result = self.pending[:-hold] if hold else self.pending
        self.pending = self.pending[-hold:] if hold else ""
        return result

    def finish(self):
        result, self.pending = self.pending, ""
        return result


def stopped_text(tokenizer, tokens, stops):
    text = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    buffer = StopBuffer(stops)
    return buffer.feed(text) + buffer.finish(), buffer.stopped
