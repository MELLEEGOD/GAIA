"""Conversation state, accessed only on the server's GPU owner thread."""
from dataclasses import dataclass, field
from time import time
from uuid import uuid4

import torch

from ..gaia_control.confidence import Confidence


@dataclass
class Session:
    session_id: str
    title: str
    ring_id: str
    confidence: Confidence
    messages: list = field(default_factory=list)
    docs: list = field(default_factory=list)
    last_active: float = field(default_factory=time)
    token_count: int = 0
    hits: int = 0
    misses: int = 0
    hit_tokens: int = 0
    key: tuple = None
    thinking: bool = False
    reset: bool = False

    def turns(self):
        return [i+1 for i, m in enumerate(self.messages)
                if m["role"] == "assistant" and not m.get("tool_calls")]

    def info(self):
        return dict(session_id=self.session_id, title=self.title, turn_count=len(self.turns()),
                    token_count=self.token_count, last_active=self.last_active, ring_id=self.ring_id,
                    active_doc_rings=self.docs, messages=self.messages,
                    radix=dict(hits=self.hits, misses=self.misses, hit_tokens=self.hit_tokens,
                               hit_rate=self.hits/max(1, self.hits+self.misses)))


class Sessions:
    def __init__(self, runtime):
        self.r = runtime
        c = runtime.control
        self.active = Session("default", "Default", c.ring_id, c.confidence)
        self.tabs = {"default": self.active}

    def get(self, sid):
        if not isinstance(sid, str) or sid not in self.tabs:
            raise ValueError("Unknown session_id")
        return self.tabs[sid]

    def listing(self):
        return dict(sessions=[s.info() for s in self.tabs.values()], active=self.active.session_id)

    def create(self, body, source=None):
        base = self.get(source) if source else self.active
        title = body.get("title", "Branch" if source else "New chat")
        system = body.get("system_prompt", "")
        if not isinstance(title, str) or not 1 <= len(title.strip()) <= 100 or not isinstance(system, str):
            raise ValueError("Expected a short title and text system_prompt")
        tab = Session(uuid4().hex, title.strip(), base.ring_id, Confidence(base.confidence.patch, None))
        if source:
            index = body.get("turn_index")
            ends = base.turns()
            if type(index) is not int or not 0 <= index < len(ends) or "system_prompt" in body:
                raise ValueError("Expected a zero-based completed turn_index")
            tab.messages = base.messages[:ends[index]]
            tab.docs = base.docs.copy()
            tab.key, tab.thinking = base.key, base.thinking
        elif system:
            tab.messages = [dict(role="system", content=system)]
        if tab.messages:
            ids = self.r.model.tokenizer.apply_chat_template(tab.messages, enable_thinking=tab.thinking)
            tab.token_count = len(ids)
            if tab.key:
                self.r.radix.hold(tab.session_id, tab.key, ids)
        self.tabs[tab.session_id] = tab
        return tab.info()

    def activate(self, sid):
        tab = self.get(sid)
        if tab is self.active:
            return tab
        r = self.r
        r.boundary()
        c = r.control
        if tab.ring_id not in r.rings:
            raise ValueError("Session ring is no longer available")
        if (tab.ring_id, tab.confidence.patch) != (c.ring_id, c.confidence.patch):
            r.model.attach_ring(c.factors(tab.ring_id, tab.confidence.patch))
        c.ring_id, c.confidence = tab.ring_id, tab.confidence
        c.decision = c.manifest = None
        r.topic = r.context = r.system = None
        # A rejected request must not leave the previous tab eligible for sleep.
        if r.paged:
            r.store.rewind(0)
        else:
            r.decoder.cache.lengths = [0]*r.store.layers
        r.cached_generation = None
        r.dirty = False
        self.active = tab
        return tab

    @torch.inference_mode()
    def close(self, sid):
        tab = self.get(sid)
        if sid == "default":
            raise ValueError("Reset the default session instead")
        if tab is self.active:
            self.activate("default")
            self.r.clear_kv()
        self.r.radix.release(sid)
        del self.tabs[sid]
        self.r.publish()
        return dict(session_id=sid, closed=True)
