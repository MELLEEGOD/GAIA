"""Request-local token sampling and text stop holdback, outside CUDA capture."""

from dataclasses import dataclass, fields
import math
import re

import torch


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    seed: int | None = None
    logit_bias: dict | None = None
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    logprobs: bool = False
    top_logprobs: int = 0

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
        for name in ('frequency_penalty', 'presence_penalty'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not -2 <= value <= 2:
                raise ValueError(name + ' must be in [-2, 2]')
        if type(self.logprobs) is not bool or type(self.top_logprobs) is not int or not 0 <= self.top_logprobs <= 20:
            raise ValueError('Use boolean logprobs and top_logprobs in [0, 20]')
        if self.top_logprobs and not self.logprobs:
            raise ValueError('top_logprobs requires logprobs=true')
        if self.logit_bias is not None:
            if not isinstance(self.logit_bias, dict):
                raise ValueError('logit_bias must map token IDs to finite biases in [-100, 100]')
            biases = {}
            for key, bias in self.logit_bias.items():
                if not (type(key) is int and key >= 0 or isinstance(key, str) and re.fullmatch('[0-9]+', key)):
                    raise ValueError('logit_bias keys must be nonnegative token IDs')
                token = int(key)
                if token in biases or type(bias) not in (int, float) or not math.isfinite(bias) or not -100 <= bias <= 100:
                    raise ValueError('Duplicate logit_bias token or bias outside [-100, 100]')
                biases[token] = bias
            object.__setattr__(self, 'logit_bias', biases)

    @classmethod
    def from_request(cls, request):
        return cls(**{item.name: getattr(request, item.name) for item in fields(cls)})

    @property
    def needs_sampler(self):
        return bool(self.temperature != 0 or self.repetition_penalty != 1 or self.logit_bias
                    or self.frequency_penalty or self.presence_penalty or self.logprobs)


class TokenSampler:
    """Queue tensor operations on the caller's stream; never read GPU values on host."""

    def __init__(self, config, input_ids, vocab_size, history=(), *, constraint=None, vocabulary=None, records=None):
        self.config = config
        self.constraint, self.vocabulary, self.records = constraint, vocabulary, records
        self.last_logprobs = None
        if any(token >= vocab_size for token in config.logit_bias or {}):
            raise ValueError('logit_bias token ID is outside the model vocabulary')
        if config.logprobs and (vocabulary is None or records is None):
            raise ValueError('logprobs requires a tokenizer and result collector')
        self.generator = torch.Generator(device=input_ids.device)
        self.generator.manual_seed(config.seed) if config.seed is not None else self.generator.seed()
        self.seen = torch.zeros((1, vocab_size), dtype=torch.bool, device=input_ids.device)
        self.seen.scatter_(1, input_ids, True)
        self.counts = torch.zeros((1, vocab_size), device=input_ids.device) if config.frequency_penalty else None
        if self.counts is not None:
            self.counts.scatter_add_(1, input_ids, torch.ones_like(input_ids, dtype=self.counts.dtype))
        if history:
            previous = torch.tensor([history], device=input_ids.device, dtype=torch.long)
            self.seen.scatter_(1, previous, True)
            if self.counts is not None:
                self.counts.scatter_add_(1, previous, torch.ones_like(previous, dtype=self.counts.dtype))
        self.bias = None
        if config.logit_bias:
            bias = torch.zeros((1, vocab_size), device='cpu')
            for token, value in config.logit_bias.items():
                bias[0, token] = value
            self.bias = bias.to(input_ids.device)
        self.host_mask = self.mask = None
        if constraint is not None:
            self.host_mask = torch.zeros((1, vocab_size), dtype=torch.bool, device='cpu', pin_memory=input_ids.device.type == 'cuda')
            self.mask = torch.empty((1, vocab_size), dtype=torch.bool, device=input_ids.device)

    def __call__(self, logits, remaining=None):
        config = self.config
        scores = logits.float().clone()
        if config.repetition_penalty != 1:
            limit = torch.finfo(scores.dtype)
            penalty = min(max(config.repetition_penalty, limit.tiny), limit.max)
            penalized = torch.where(scores < 0, scores * penalty, scores / penalty).clamp_(-limit.max, limit.max)
            scores = torch.where(self.seen, penalized, scores)
        if self.counts is not None:
            scores.sub_(self.counts, alpha=config.frequency_penalty)
        if config.presence_penalty:
            scores.add_(self.seen, alpha=-config.presence_penalty)
        if self.bias is not None:
            scores.add_(self.bias)
        if self.constraint is not None:
            self.host_mask.zero_()
            self.host_mask[0, self.constraint.allowed(remaining)] = True
            self.mask.copy_(self.host_mask, non_blocking=True)
            scores.masked_fill_(~self.mask, -float('inf'))
        if config.temperature == 0:
            token = scores.argmax(-1)
        else:
            scores.sub_(scores.max(-1, keepdim=True).values)
            limit = torch.finfo(scores.dtype)
            scores.div_(min(max(config.temperature, limit.tiny), limit.max))
            if config.top_k:
                cutoff = scores.topk(min(config.top_k, scores.shape[-1])).values[:, -1:]
                scores.masked_fill_(scores < cutoff, -float("inf"))
            if config.top_p < 1:
                ordered, indices = scores.sort(descending=True)
                probabilities = ordered.softmax(-1)
                cumulative = probabilities.cumsum(-1)
                # Retain the token that crosses the threshold, including the top token.
                remove = cumulative - probabilities >= config.top_p
                remove[:, 0] = False
                ordered.masked_fill_(remove, -float("inf"))
                scores.scatter_(1, indices, ordered)
            # Exponential races implement categorical sampling without multinomial's
            # host-visible probability validation or consuming the global RNG.
            noise = torch.empty_like(scores).exponential_(generator=self.generator)
            token = (scores - noise.log()).argmax(-1)
        self.seen.scatter_(1, token.view(1, 1), True)
        if self.counts is not None:
            self.counts.scatter_add_(1, token.view(1, 1), torch.ones((1, 1), device=token.device))
        if config.logprobs:
            self.last_logprobs = scores.log_softmax(-1)
        return token

    def finish_step(self, value):
        """Called after token delivery has already synchronized, never during capture."""
        if self.constraint is not None:
            self.constraint.advance(value)
        if self.config.logprobs:
            values, indices = self.last_logprobs.topk(min(20, self.last_logprobs.shape[-1]))
            values, indices = values[0].tolist(), indices[0].tolist()
            chosen = self.last_logprobs[0, value].item() if value in indices else -9999.0
            row = dict(**self.vocabulary.token_info(value), logprob=max(-9999.0, chosen), top_logprobs=[])
            for token, score in zip(indices[:self.config.top_logprobs], values[:self.config.top_logprobs]):
                if math.isfinite(score):
                    row['top_logprobs'].append(dict(**self.vocabulary.token_info(token), logprob=max(-9999.0, score)))
            self.records.append(row)
            self.last_logprobs = None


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
