"""Prompt-lookup drafts verified by the target in its existing regional KV slot."""

import torch

from .sampling import SamplingConfig, TokenSampler


def validate_lookup(enabled, k):
    if type(enabled) is not bool or type(k) is not int or not 1 <= k <= 8:
        raise ValueError('speculative_lookup must be boolean and speculative_k an integer in 1..8')


def lookup_draft(history, k):
    """Prefer a longer matching suffix, then a full continuation over a short one."""
    for size in range(min(4, len(history) - 1), 1, -1):
        suffix, best = history[-size:], []
        for start in range(len(history) - size):
            if history[start:start + size] == suffix:
                proposal = history[start + size:start + size + k]
                if len(proposal) > len(best):
                    best = proposal
                    if len(best) == k:
                        return best
        if best:
            return best
    return []


def block_limit(kernel, k):
    # One adapter route per eager forward, matching the one-token graph route.
    position = kernel.cache.get_seq_length()
    limit = min(k, kernel.page_size - position % kernel.page_size)
    for adapter in kernel.adapters:
        trigger = adapter.trigger
        if trigger is None or adapter.trigger_mode in ('always', 'disabled'):
            continue
        boundaries = (trigger, trigger + 1) if adapter.trigger_mode == 'exact' else (
            (trigger,) if adapter.trigger_mode == 'ge' else (trigger + 1,))
        for boundary in boundaries:
            if boundary > position:
                limit = min(limit, boundary - position)
    return limit


@torch.inference_mode()
def lookup_generate_stream(model, input_ids, kernel, *, max_new_tokens, eos_token_ids=(),
                           sampling=None, sampling_history=(), constraint=None, vocabulary=None,
                           logprob_records=None, k=4, stats=None, revision=lambda: 0):
    """Verify deterministic drafts by drawing each target distribution once.

    A target draw equal to the draft accepts it. A different draw is already a
    sample from the target conditioned on rejection, so no second RNG draw or
    draft probability tensor is needed. Call and close on the kernel's stream.
    """
    validate_lookup(True, k)
    if kernel is None or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
        raise ValueError('Prompt lookup requires a single prompt and regional KV owner')
    start = kernel.cache.get_seq_length()
    if start + input_ids.shape[1] + max_new_tokens > kernel.cache.capacity:
        raise ValueError('Prompt plus generation exceeds the cache capacity')
    config = sampling or SamplingConfig()
    sampler = (TokenSampler(config, input_ids, model.config.vocab_size, sampling_history,
        constraint=constraint, vocabulary=vocabulary, records=logprob_records)
        if config.needs_sampler or constraint is not None else None)
    stats = stats if stats is not None else dict(drafted=0, accepted=0, target_steps=0, generated=0)
    history = list(sampling_history) + input_ids[0].tolist()
    current, delivered, keep = input_ids, 0, start
    try:
        kernel.prepare_lookup_graph(k)
        while delivered < max_new_tokens:
            limit = min(block_limit(kernel, k), max_new_tokens - delivered)
            draft = lookup_draft(history, limit) if delivered and limit > 1 else []
            if len(draft) < 2:
                draft = []
            if kernel._lookup_graphs and len(draft) not in kernel._lookup_graphs:
                draft = []
            count = len(draft) if draft else 1
            before = kernel.cache.get_seq_length()
            version = revision()
            if draft:
                current = torch.tensor([[history[-1]] + draft[:-1]], device=input_ids.device, dtype=torch.long)
            graph_step = bool(delivered and not draft and kernel.decode_graphs is not None)
            if graph_step:
                kernel.replay_decode(current)
                logits = kernel.last_decode_logits.unsqueeze(1)
            elif draft and count in kernel._lookup_graphs:
                logits = kernel.replay_lookup(current)
            else:
                output = model(input_ids=current, use_cache=True, return_dict=True,
                    past_key_values=kernel.cache, cache_position=kernel.cache.step_positions(current.shape[1]),
                    num_logits_to_keep=count)
                logits = output.logits
                del output
            stats['target_steps'] += 1
            stats['drafted'] += len(draft)
            greedy = logits.argmax(-1)[0].tolist() if sampler is None else None
            for row in range(count):
                # A live NREM publication invalidates only the unconsumed rows.
                if row and revision() != version:
                    break
                scores = logits[:, row]
                value = (greedy[row] if sampler is None else
                         int(sampler(scores, remaining=max_new_tokens - delivered).item()))
                if sampler is not None:
                    sampler.finish_step(value)
                kernel.retain_logits(scores)
                kernel.last_was_graph = graph_step
                delivered += 1
                stats['generated'] += 1
                matched = bool(draft) and value == draft[row]
                stats['accepted'] += int(matched)
                keep = before + (input_ids.shape[1] if delivered == 1 else row + 1)
                history.append(value)
                terminal = ((constraint is None and value in eos_token_ids) or
                            constraint is not None and constraint.complete or delivered == max_new_tokens)
                if (not matched or terminal) and kernel.cache.get_seq_length() > keep:
                    kernel.truncate(keep)
                yield value
                if terminal:
                    return
                if not matched:
                    break
            if kernel.cache.get_seq_length() > keep:
                kernel.truncate(keep)
            del logits
            current = torch.tensor([[history[-1]]], device=input_ids.device, dtype=torch.long)
    finally:
        if kernel.cache.get_seq_length() > keep:
            kernel.truncate(keep)


def lookup_status(stats):
    return dict(stats, acceptance_rate=stats['accepted'] / max(1, stats['drafted']),
                tokens_per_step=stats['generated'] / max(1, stats['target_steps']))
