"""Score raw prompts before allocating or attaching a ring."""

from dataclasses import dataclass
import math
import re

import torch
from torch.nn.functional import normalize

from .text_intents import encode_intent_text, intent_idf


DOMAIN_SEEDS = {
    "math": ("arithmetic word problem money distance ages time units how many total",
             "algebra solve equations calculus derivative integral symbolic derivation",
             "geometry probability fraction percentage ratios numbers AIME"),
    "reasoning": ("deductive logic puzzle constraints infer ordering and eliminate possibilities",
                  "abstract grid transformation pattern ARC analogy",
                  "follow instructions exactly use a specified format length headings words"),
    "coding": ("Python function implement solution code return list assert tests",
               "debug software error stack trace exception refactor program",
               "algorithm data structure array graph complexity compile JavaScript"),
    "biology": ("molecular biology cell organelle mitochondria ATP protein",
                "Mendelian inheritance chromosomes genetics alleles meiosis",
                "physiology respiratory circulatory nervous systems muscle metabolism"),
    "physics": ("mechanics force acceleration momentum projectile Newton",
                "electromagnetism voltage magnetic field circuit waves",
                "thermodynamics entropy ideal gas heat quantum energy photon"),
    "computer_use": ("JSON tool call function schema arguments invoke API",
                     "browser DOM accessibility tree Windows UI Automation click node type text",
                     "PowerShell bash command shell terminal run_shell working directory"),
}

STRUCTURE = {
    "math": r"#{4}\s*(?:and|[-+]?\d)|\\(?:frac|int)\b|\\\(|\bsolve (?:for|the equation)\b",
    "reasoning": r"\b(?:arc-agi|ifeval|deduce|logic puzzle)\b|(?:exactly|at least)\s+(?:\d+|one|two|three)\s+(?:words|sentences|paragraphs|headings)",
    "coding": r"^[ \t]*(?:async )?def \w+\s*\(|\x60{3}(?:python|javascript|cpp|rust)\b|\b(?:python code|python function|python solution|stack trace)\b",
    "biology": r"\b(?:meiosis|mitochondri\w*|alleles?|phenotype|genotype|ribosomes?)\b",
    "physics": r"\b(?:electromagnet\w*|thermodynam\w*|quantum|newtons?|momentum|entropy|voltage)\b",
    "computer_use": r'<(?:dom|ax(?:tree)?|node|button|tool_call)\b|"(?:tool_calls|arguments|tools|parameters)"|\b(?:accessibility tree|ui automation|powershell|run_shell|type_text|click|node_id|tool schema)\b',
}


@dataclass(frozen=True)
class CouncilSelection:
    domains: tuple[str, ...]
    plan_spec: tuple
    scores: dict[str, float]


class PromptCouncilRouter:
    def __init__(self, model, tokenizer, expert_by_domain=None, *, multi_expert_margin=.04,
                 probe=None, probe_weight=.15, abstain_unavailable=False, original_expert_ids=None):
        if expert_by_domain is None:
            expert_by_domain = {domain: i for i, domain in enumerate(DOMAIN_SEEDS)}
        self.columns = {domain: tuple(value) if isinstance(value, (tuple, list)) else (value,)
                        for domain, value in expert_by_domain.items()}
        self.original_expert_ids = original_expert_ids
        if (not self.columns or any(domain not in DOMAIN_SEEDS or not values or
                any(type(i) is not int or i < 0 for i in values) for domain, values in self.columns.items())):
            raise ValueError("Map known domains to nonnegative expert columns")
        if any(not math.isfinite(value) or value < 0 for value in (multi_expert_margin, probe_weight)):
            raise ValueError("Use finite nonnegative routing weights")
        self.expert_by_domain = {d: cols[0] for d, cols in self.columns.items()}
        self.model, self.tokenizer = model, tokenizer
        self.multi_expert_margin = multi_expert_margin
        self.probe, self.probe_weight = probe, probe_weight
        self.domains = tuple(DOMAIN_SEEDS if abstain_unavailable else self.expert_by_domain)
        seeds = [text for domain in self.domains for text in DOMAIN_SEEDS[domain]]
        labels = [domain for domain in self.domains for _ in DOMAIN_SEEDS[domain]]
        self.idf = intent_idf(tokenizer, seeds, labels)
        self.prototypes = normalize(torch.stack([
            torch.tensor([encode_intent_text(model, tokenizer, seed, self.idf)
                          for seed in DOMAIN_SEEDS[domain]]).mean(0)
            for domain in self.domains
        ]))

    def _plan(self, domains, slots_per_domain):
        choices = [self.columns[d] for d in domains if d in self.columns]
        if len(choices) == 1:
            return "columns", tuple(dict.fromkeys(choices[0][:slots_per_domain]))
        primary = tuple(dict.fromkeys(cols[0] for cols in choices))
        ids = self.original_expert_ids
        if not choices or ids is None:
            return "columns", primary
        # Two different columns can contain the same original expert at a layer.
        # Prefer the second domain's runner-up there, then the first domain's.
        a, b = choices
        rows = []
        for layer, first in enumerate(ids[a[0]]):
            second = next((i for i in (*b, *a[1:]) if ids[i][layer] != first), None)
            if second is None:
                return "columns", (a[0],)
            rows.append((a[0], second))
        return ("columns", rows[0]) if len(set(rows)) == 1 else ("stitched", tuple(rows))

    def select(self, prompt, *, domain_override=None, top_k=None, slots_per_domain=1):
        """Select one primary expert, with an optional second expert for mixed prompts."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Route nonempty prompt text")
        if top_k not in (None, 1, 2) or slots_per_domain not in (1, 2):
            raise ValueError("Select one or two domains")
        if domain_override is not None:
            domains = (domain_override,) if isinstance(domain_override, str) else tuple(domain_override)
            if (not 1 <= len(domains) <= (top_k or 2) or len(set(domains)) != len(domains)
                    or any(domain not in self.expert_by_domain for domain in domains)):
                raise ValueError("Override must name one or two available domains")
            scores = {}
        else:
            vector = torch.tensor(encode_intent_text(self.model, self.tokenizer, prompt, self.idf))
            scores = dict(zip(self.domains, (self.prototypes @ vector).tolist()))
            cues = {domain for domain in self.domains if re.search(STRUCTURE[domain], prompt, re.I | re.M)}
            probe_logits = self.probe(prompt) if self.probe is not None else {}
            for domain in self.domains:
                logit = float(probe_logits.get(domain, 0.))
                if not math.isfinite(logit):
                    raise ValueError("Probe logits must be finite")
                scores[domain] += (.55 if domain in cues else 0.) + self.probe_weight * math.tanh(logit)
            ranked = sorted(self.domains, key=scores.__getitem__, reverse=True)
            mixed = len(cues) >= 2 and set(ranked[:2]) <= cues
            close = len(ranked) > 1 and scores[ranked[0]] - scores[ranked[1]] < self.multi_expert_margin
            domains = tuple(ranked[:top_k or (2 if mixed or close else 1)])
        return CouncilSelection(domains, self._plan(domains, slots_per_domain), scores)
