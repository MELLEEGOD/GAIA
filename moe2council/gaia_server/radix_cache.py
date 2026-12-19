"""Single-owner compressed trie over a fixed FP16 host arena."""
from dataclasses import dataclass, field
from time import perf_counter_ns

import torch


@dataclass(eq=False)
class Node:
    parent: object
    tokens: tuple
    start: int
    children: dict = field(default_factory=dict)
    ref_count: int = 0
    last_access_ns: int = field(default_factory=perf_counter_ns)
    pinned: bool = False


class RadixPrefixCache:
    def __init__(self, ram_mb=512):
        if type(ram_mb) is not int or ram_mb < 0:
            raise ValueError("Expected nonnegative integer radix RAM MiB")
        self.budget = ram_mb << 20
        self.draft_indices = ()
        self.hits = self.misses = self.evictions = 0
        self.clear()

    def clear(self):
        self.root = Node(None, (), 0)
        self.nodes = set()
        self.refs = {}
        self.pool = []
        self.free = []
        self.used = self.row_bytes = 0

    def configure(self, banks):
        # Each bank is [heads, positions, width]. All banks share slot numbers.
        if any(b.dtype != torch.float16 or b.ndim != 3 for b in banks):
            raise ValueError("Expected FP16 banks")
        self.row_bytes = sum(b.size(0)*b.size(2)*2 for b in banks)
        capacity = self.budget // self.row_bytes
        self.pool = [torch.empty((b.size(0), capacity, b.size(2)), dtype=torch.half,
                                 device="cpu") for b in banks]
        self.free = [(0, capacity)] if capacity else []

    def _walk(self, key, ids, split=False):
        parent = self.root
        pos = 0
        while pos < len(ids):
            edge = (key, ids[pos]) if parent is self.root else ids[pos]
            node = parent.children.get(edge)
            if node is None:
                break
            n = 1
            while n < len(node.tokens) and pos+n < len(ids) and node.tokens[n] == ids[pos+n]:
                n += 1
            if n < len(node.tokens) and split:
                trunk = Node(parent, node.tokens[:n], node.start, ref_count=node.ref_count)
                self.nodes.add(trunk)
                parent.children[edge] = node.parent = trunk
                node.start += n
                node.tokens = node.tokens[n:]
                trunk.children[node.tokens[0]] = node
                node = trunk
            node.last_access_ns = perf_counter_ns()
            yield node, pos, n
            if n < len(node.tokens):
                break
            pos += n
            parent = node

    def restore(self, key, ids, banks, tail=1, resident=0):
        end = 0
        for node, pos, n in self._walk(key, ids[:max(0, len(ids)-max(1, tail))]):
            end = pos+n
            if end > resident:
                for i, (dst, src) in enumerate(zip(banks, self.pool, strict=True)):
                    # Draft row t belongs to the edge for token t+1. Its first
                    # slot has no predecessor, and seed() refreshes the boundary.
                    shift = int(i in self.draft_indices)
                    skip = int(shift and pos == 0)
                    dst[:, pos+skip-shift:end-shift].copy_(
                        src[:, node.start+skip:node.start+n], non_blocking=True)
        self.hits += bool(end)
        self.misses += not end
        return end

    def release(self, owner):
        node = self.refs.pop(owner, self.root)
        while node is not self.root:
            node.ref_count -= 1
            node = node.parent

    def hold(self, owner, key, ids):
        self.release(owner)
        for node, _, _ in self._walk(key, ids, split=True):
            node.ref_count += 1
            self.refs[owner] = node

    def _evict(self, protected):
        leaf = min((x for x in self.nodes if not x.children and not x.ref_count
                    and not x.pinned and x is not protected),
                   key=lambda x: x.last_access_ns, default=None)
        if leaf is None:
            return False
        children = leaf.parent.children
        del children[next(k for k, v in children.items() if v is leaf)]
        self.nodes.remove(leaf)
        self.evictions += 1
        self.used -= len(leaf.tokens)
        self.free.append((leaf.start, len(leaf.tokens)))
        return True

    def insert(self, owner, key, ids, banks, pin=0):
        if not self.pool:
            self.configure(banks)
        self.release(owner)
        parent, pos = self.root, 0
        for parent, offset, n in self._walk(key, ids, split=True):
            pos = offset+n
        while pos < len(ids):
            if not self.free and not self._evict(parent):
                break  # All remaining slots are live. Admit only the fitting prefix.
            start, available = self.free[-1]
            n = min(available, len(ids)-pos)
            for i, (dst, src) in enumerate(zip(self.pool, banks, strict=True)):
                shift = int(i in self.draft_indices)
                skip = int(shift and pos == 0)
                dst[:, start+skip:start+n].copy_(src[:, pos+skip-shift:pos+n-shift], non_blocking=True)
            self.free.pop()
            if available > n:
                self.free.append((start+n, available-n))
            node = Node(parent, tuple(ids[pos:pos+n]), start)
            edge = (key, ids[pos]) if parent is self.root else ids[pos]
            parent.children[edge] = node
            self.nodes.add(node)
            self.used += n
            parent = node
            pos += n
        if pin and pin <= pos:
            for node, _, _ in self._walk(key, ids[:pin], split=True):
                node.pinned = True
        self.hold(owner, key, ids[:pos])
        return pos

    def stats(self):
        return dict(nodes=len(self.nodes), leaves=sum(not n.children for n in self.nodes),
                    pinned_nodes=sum(n.pinned for n in self.nodes), cached_tokens=self.used,
                    pool_used_mb=self.used*self.row_bytes/2**20, pool_budget_mb=self.budget/2**20,
                    hits=self.hits, misses=self.misses, hit_rate=self.hits/max(1, self.hits+self.misses),
                    evictions=self.evictions)
