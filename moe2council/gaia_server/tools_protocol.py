"""Qwen3 emits atomic Hermes markers. End speculative batches at mode changes."""
from ..structured_output import response_schema
from ..tool_calls import OPEN, CLOSE, ToolCallStream
from .constrained import grammar, restrict


class Hermes:
    def __init__(self, model, plan, schema, thinking, limit, emit):
        self.model, self.plan, self.schema = model, plan, schema
        self.emit, self.remaining = emit, limit
        self.parser = ToolCallStream(plan)
        tok = model.tokenizer
        self.open, self.close, self.response, self.think, self.end = map(
            tok.convert_tokens_to_ids, (OPEN, CLOSE, "<tool_response>", "<think>", "</think>"))
        self.barriers = (self.open, self.response, self.think, self.end)
        self.newline, = tok.encode("\n", add_special_tokens=False)
        self.done = self.aborted = self.started_json = False
        self.pending = ""
        self.constraint = None
        self.mode = "prose"
        if not thinking:
            self.answer()

    def answer(self):
        if self.plan.forced:
            self.mode = "open"
        elif self.schema is not None:
            self.mode = "json"
            self.constraint = grammar(self.model, self.schema, self.remaining)
        else:
            self.mode = "prose"

    @property
    def mask(self):
        return None if self.mode in ("prose", "think") else self.apply

    def apply(self, logits):
        if self.constraint is not None:
            allowed = self.constraint.allowed(self.remaining - (2 if self.mode == "call" else 0))
            if self.constraint.can_stop:
                allowed = [*allowed, self.model.tokenizer.eos_token_id]
            if self.mode == "json" and self.plan.active and not self.started_json:
                allowed = [*allowed, self.open]
        else:
            allowed = [{"open": self.open, "line": self.newline,
                        "tail": self.newline, "close": self.close}[self.mode]]
        return restrict(logits, allowed)

    def feed(self, token, text):
        self.remaining -= 1
        if self.done:
            return
        if token == self.response and self.constraint is None:
            self.done = self.aborted = True
            return
        if self.mode == "think":
            if token == self.end:
                self.answer()
            elif token != self.think and text:
                self.visible("reasoning_content", text)
            return
        if self.mode == "prose" and token == self.think:
            self.mode = "think"
            return
        if token == self.open and self.mode in ("prose", "open", "json") and not self.started_json:
            if not self.plan.active:
                self.done = self.aborted = True
                return
            self.mode = "line"
            self.constraint = None
            if not self.plan.forced:
                self.parser.feed(OPEN)
        elif self.mode == "line":
            self.mode = "call"
            self.constraint = grammar(self.model, response_schema(self.plan.response_format()), self.remaining-2)
        elif self.constraint is not None:
            self.started_json = True
            self.constraint.advance(token)
            if self.mode == "call":
                for delta in self.parser.feed(text):
                    self.emit(delta)
            elif text:
                self.emit(dict(content=text))
            if self.constraint.complete:
                self.constraint = None
                if self.mode == "json":
                    self.done = True
                else:
                    self.mode = "tail"
        elif self.mode == "tail":
            self.mode = "close"
        elif self.mode == "close":
            for delta in self.parser.finish() if self.plan.forced else self.parser.feed(CLOSE):
                self.emit(delta)
            self.done = True
        elif text and token != self.end:
            self.visible("content", text)

    def visible(self, field, text):
        # Also guard ordinary BPE pieces spelling a fabricated response.
        marker = "<tool_response>"
        text = self.pending + text
        self.pending = ""
        if marker in text:
            text = text.split(marker, 1)[0]
            self.done = self.aborted = True
        else:
            for n in range(min(len(text), len(marker)-1), 0, -1):
                if text.endswith(marker[:n]):
                    text, self.pending = text[:-n], text[-n:]
                    break
        if text:
            self.emit({field: text})

    def finish(self, reason):
        if self.aborted:
            return "stop"
        if self.pending:
            self.emit({"reasoning_content" if self.mode == "think" else "content": self.pending})
        if self.constraint and self.constraint.can_stop:
            return "stop"
        if self.done:
            return "tool_calls" if self.parser.calls else "stop"
        if self.plan.forced or self.schema is not None or self.mode not in ("prose", "think"):
            raise ValueError("Completion ended before structured output. Increase max_tokens.")
        return reason
