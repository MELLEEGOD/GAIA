"""One cancellable, activation-checkpointed optimizer step per GPU owner tick."""
from io import BytesIO
import math
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from core.atomic_io import atomic_write

ANCHOR = "What is 6 times 7?"
MAX_STEPS = 40


def cache_generation(memory):
    """Include pending canonical edits as well as the published adapter."""
    return [memory.active, sorted([t["id"], t["content_hash"], t["tier"]]
                                  for t in memory.store.active.values())]


def examples(traces):
    """Generate direct QA and compose two directed relations from active facts."""
    reports = {t["subject"].casefold(): t["value"] for t in traces if t["predicate"] == "reports to"}
    for t in traces:
        subject, relation, value = t["subject"], t["predicate"], t["value"]
        if relation == "reports to":
            yield f"Who does {subject} report to?", value
            manager = reports.get(value.casefold())
            if manager:
                yield f"Who is {subject}'s manager's manager?", manager
        elif relation == "prefers":
            yield f"What does {subject} prefer?" if subject != "I" else "What do I prefer?", value
        elif relation == "uses":
            yield f"What does {subject} use?", value
        elif relation == "text":
            yield f"Complete this note: {subject}", value
        else:
            yield f"What is {subject}?", value


def batches(tok, traces):
    def prompt(text):
        return tok.apply_chat_template([dict(role="user", content=text)],
                                       add_generation_prompt=True, enable_thinking=False)

    anchor = prompt(ANCHOR)
    def segments():
        for question, answer in examples(traces):
            context = prompt(question)
            tokens = tok.encode(answer, add_special_tokens=False) + [tok.convert_tokens_to_ids("<|im_end|>")]
            for offset in range(0, len(tokens), 12):
                yield context[-80:], tokens[offset:offset+12]
                context.extend(tokens[offset:offset+12])

    rows, positions, labels = [], [], []
    for ids, target in segments():
        if rows and (len(labels)+len(target) > 16 or len(rows) == 4 or
                     (len(rows)+2)*max(len(ids)+len(target), max(map(len, rows))) > 224):
            yield rows+[anchor], positions, labels
            rows, positions, labels = [], [], []
        positions.extend((len(rows), len(ids)-1+j) for j in range(len(target)))
        rows.append(ids+target[:-1])
        labels.extend(target)
    if rows:
        yield rows+[anchor], positions, labels


def forward(model, batch, pair, interrupted):
    net = model.model
    rows, positions, _ = batch
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in rows], batch_first=True).cuda()
    h = net.embed_tokens(ids)
    rope = net.rotary_emb(h, torch.arange(h.size(1), device=h.device)[None])

    def block(x, layer):
        if interrupted.is_set():
            raise InterruptedError
        return layer(x, position_embeddings=rope, use_cache=False)[0]

    # The graph's fixed inference slots are never used for partial updates.
    model.deep_training = pair
    if torch.is_grad_enabled():
        h.requires_grad_()
    for layer in net.layers:
        if torch.is_grad_enabled():
            h = checkpoint(block, h, layer, use_reentrant=True, preserve_rng_state=False)
        else:
            h = block(h, layer)
    indices = torch.tensor(positions+[(len(rows)-1, len(rows[-1])-1)], device=h.device).T
    return model.lm_head(net.norm(h[indices[0], indices[1]])).float()


class DeepJob:
    def __init__(self, model, traces, version, directory):
        self.model = model
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError("Expected a frozen backbone")
        self.version = version
        self.path = directory / "resume.pt"
        self.batches = list(batches(model.tokenizer, traces))
        self.steps = MAX_STEPS * len(self.batches)
        self.curve = []
        self.elapsed = 0.
        self.preemptions = 0
        self.base = None
        rng = torch.Generator().manual_seed(73)
        self.a = torch.randn(model.deep_a.shape, generator=rng) / model.config.intermediate_size**.5
        self.b = torch.zeros(model.deep_b.shape)
        self.state = None
        if self.path.exists():
            data = torch.load(self.path, weights_only=True, map_location="cpu")
            if data["version"] == version:
                for key in ("a", "b", "state", "curve", "elapsed", "preemptions"):
                    setattr(self, key, data[key])

    def save(self):
        stream = BytesIO()
        torch.save({k: getattr(self, k) for k in
                    ("version", "a", "b", "state", "curve", "elapsed", "preemptions")}, stream)
        atomic_write(self.path, stream.getbuffer())

    @property
    def done(self):
        n = len(self.batches)
        return len(self.curve) >= self.steps or (len(self.curve) >= n and max(self.curve[-n:]) < .025)

    def info(self):
        return dict(step=len(self.curve), total_steps=self.steps, loss_curve=self.curve.copy(),
                    seconds=self.elapsed, preemptions=self.preemptions)

    @torch.inference_mode(False)
    @torch.enable_grad()
    def tick(self, interrupted):
        start = perf_counter()
        try:
            self.step(interrupted)
        except InterruptedError:
            self.preemptions += 1
        finally:
            self.model.deep_training = None
            self.elapsed += perf_counter()-start

    def step(self, interrupted):
        batch = self.batches[len(self.curve) % len(self.batches)]
        if self.base is None:
            with torch.no_grad():
                self.base = forward(self.model, ([batch[0][-1]], [], []), (None, None),
                                    interrupted).log_softmax(-1).cpu()
        pair = self.a.cuda().requires_grad_(), self.b.cuda().requires_grad_()
        optimizer = torch.optim.AdamW(pair, lr=.0008, foreach=False)
        if self.state:
            optimizer.load_state_dict(self.state)
        logits = forward(self.model, batch, pair, interrupted)
        ce = F.cross_entropy(logits[:-1], torch.tensor(batch[-1], device="cuda"))
        kl = F.kl_div(logits[-1:].log_softmax(-1), self.base.cuda(), log_target=True, reduction="sum")
        loss = ce + .2*kl
        # Publish the evaluated weights, never an unmeasured last update.
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite Deep NREM objective")
        n = len(self.batches)
        if len(self.curve)+1 == self.steps or (len(self.curve)+1 >= n and
                max((self.curve+[value])[-n:]) < .025):
            self.curve.append(value)
            return
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pair, 1., error_if_nonfinite=True)
        if interrupted.is_set():
            raise InterruptedError
        optimizer.step()
        self.a, self.b = (x.detach().cpu() for x in pair)
        self.state = optimizer.state_dict()
        for moments in self.state["state"].values():
            for k, v in moments.items():
                moments[k] = v.cpu()
        self.curve.append(value)

