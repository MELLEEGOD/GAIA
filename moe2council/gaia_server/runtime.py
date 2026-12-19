"""Single GPU owner. The HTTP threads only read published snapshots."""
from collections import deque
import gc
import json
from pathlib import Path
from threading import Lock
from time import perf_counter, time
from uuid import uuid4

import torch

from ..gaia_control.confidence import ExpertPatch, Confidence
from ..gaia_control.interfaces import LocalCouncil
from ..gaia_control.orchestrator import ControlledBackbone, Orchestrator
from ..gaia_control.ring_graph import RingGraph
from ..gaia_qwen3 import Qwen3Engine
from ..gaia_slabs import SlabConfig
from ..gaia_sleep.experts import Activation, chat, forge, install
from ..gaia_sleep.telemetry import LiveTelemetry
from ..gaia_sleep.nrem import MODES, NREM, practice
from ..gaia_sleep.rem import closest_expert, dream_pair, tick
from ..gaia_slabs.backlink import BacklinkPrefetch
from .state import State
from .radix_cache import RadixPrefixCache
from .sessions import Sessions
from ..gaia_spec.decoder import SpeculativeDecoder
from ..gaia_inputs.registry import Registry
from ..gaia_inputs.calibrator import boundary
from ..gaia_memory.controller import Memory

ARENA = 576 << 20
LIMIT = 9 << 29
# Five MiB per FP16 bank packs four banks per 20 MiB allocator segment.
# Leave room for contiguous prefill projections after paged → static switches.
STATIC = 2560
CAPACITY = 32768


class Runtime:
    def __init__(self, broadcast, state_dir, fresh_state, radix_ram_mb=512):
        self.radix = RadixPrefixCache(radix_ram_mb)
        self.disk = State(state_dir, fresh_state)
        pending = self.disk.path.parent / "rehydrate.json"
        queued = pending.exists() and not fresh_state and self.disk.data is None
        torch.cuda.set_per_process_memory_fraction(
            (LIMIT-ARENA)/torch.cuda.get_device_properties(0).total_memory)
        self.broadcast = broadcast
        self.model = m = ControlledBackbone(None)
        m.reserve_deep()
        layout = SlabConfig(arena_bytes=ARENA, window=1024, spotlight=2944,
                            refresh=8, fetch="mapped", swap_dir=str(self.disk.swap))
        engine = Qwen3Engine(m, CAPACITY, slabs=layout)
        kernel = engine.session_cache.acquire(None)
        self.store = store = kernel.cache
        root = Path("local_checkpoints/gaia_phase3b")
        if not (root / "ExpertMetadata.json").exists():
            forge(store, root)
        metadata, center = install(store, root)
        m.council = LocalCouncil(metadata)
        primary, *scouts = metadata.experts
        self.backlink = BacklinkPrefetch(store)
        graph = RingGraph()
        user = str(uuid4())
        graph.record(user, primary.domain, primary.signature_vec)
        patch = ExpertPatch((primary.expert_id,), {e.domain: (e.expert_id,) for e in scouts})
        active = primary.domain
        if self.disk.data:
            graph, user, active, patch = self.disk.restore(store)
        self.control = Orchestrator(engine, kernel, graph, store, user, active,
                                    metadata, patch, None, telemetry=LiveTelemetry(metadata, center))
        self.rings = graph.users[user]
        self.inputs = Registry(self)
        self.sleep = NREM(self.control, self.disk.path.parent / "adapters")
        self.sleep.hypernet_path = self.disk.hypernet
        self.auto = self.dirty = False
        self.rem_due = True
        self.system = None
        self.job_lock = Lock()
        self.job = self.fit = self.last_nrem = self.last_sleep = None
        self.topic = self.context = None
        self.decoder = None
        self.recaptures = 0
        self.accepted = deque(maxlen=64)
        self.sessions = Sessions(self)
        self.generation = 0
        self.select(False, True)
        self.warmup()
        from ..gaia_harness.store import Store
        self.harness = Store(self.disk.path.parent, m.tokenizer.encode, fresh_state)
        from ..gaia_gui.agent import GuiAgent
        self.gui = GuiAgent(self, fresh_state)
        self.memory = Memory(self, fresh_state)
        self.publish()
        if queued:
            from ..gaia_memory.portable import restore
            restore(self, json.loads(pending.read_bytes()), staged=True)
        else:
            self.commit()
        if pending.exists():
            pending.unlink()

    @torch.inference_mode()
    def warmup(self):
        d = self.decoder
        d.prefill(chat(self.model.tokenizer, "2+2"))
        d.step(remaining=4)
        d.step(remaining=1)
        d.cache.lengths = [0]*len(d.cache.lengths)
        d.history.clear()
        d.gate = type(d.gate)()
        self.model.stream.synchronize()

    def commit(self):
        c = self.control
        self.backlink.schedule(c.graph.get_prefetch_candidates(c.ring_id, user_id=c.user_id))
        self.disk.save(c)

    def invalidate(self, *, adapters=True):
        if adapters:
            self.radix.clear()
            self.generation += 1
        self.system = None
        self.cached_token_ids = []
        self.cached_generation = None
        self.route_rows = None

    @torch.inference_mode()
    def select(self, paged, eagle):
        if self.decoder is not None:
            if (paged, eagle) == (self.paged, bool(self.decoder.draft)):
                return
            self.model.stream.synchronize()
            self.features = None
            self.decoder.close()
            self.decoder = None
            gc.collect()
            torch.cuda.empty_cache()
            self.recaptures += 1
        self.invalidate()
        self.store.rewind(0)
        self.decoder = SpeculativeDecoder(self.model, CAPACITY if paged else STATIC,
            speculative=eagle, paged_cache=self.store if paged else None)
        self.paged = paged
        self.use_draft = eagle
        first = 2*self.store.layers
        self.radix.draft_indices = (first, first+1) if eagle else ()
        self.features = torch.empty((1, self.decoder.cache.capacity, self.model.config.hidden_size),
                                    device="cpu" if paged else "cuda", dtype=torch.half) if eagle else None
        self.accepted.clear()

    def radix_info(self):
        tab = self.sessions.active
        return dict(session_id=tab.session_id, radix_hit_tokens=tab.hit_tokens,
                    radix_total_nodes=len(self.radix.nodes))

    def banks(self):
        d = self.decoder
        banks = [self.store.chart[i, k] if self.paged else d.cache.bank_view(i, k)
                 for i in range(self.store.layers) for k in (0, 1)]
        if d.draft:
            banks.extend(d.draft.kv.unbind())
            banks.append(self.features)
        banks.append(self.route_rows.unsqueeze(0))
        return banks

    def publish(self, event="telemetry", **detail):
        c, d = self.control, self.decoder
        decision = c.decision
        p = self.store.predictor
        n = d.cache.get_seq_length() if d else 0
        visible = 0 if p.visible is None else p.visible.size(3)
        transfers = p.transfers[-64:] if self.paged else []
        total = sum(t for t, _ in transfers)
        nodes = [dict(id=k, distilled=r.distilled, ring_type=r.ring_type,
                      name=r.source["name"] if r.source else k,
                      backlinks=[a for a, v in self.rings.items() if k in v.outgoing])
                 for k, r in self.rings.items()]
        edges = [dict(source=k, target=b, weight=e.weight, visits=e.visits)
                 for k, r in self.rings.items() for b, e in r.outgoing.items()]
        vram = {name+"_gib": (fn()+ARENA)/2**30 for name, fn in (
            ("allocated", torch.cuda.memory_allocated), ("reserved", torch.cuda.memory_reserved),
            ("peak_allocated", torch.cuda.max_memory_allocated),
            ("peak_reserved", torch.cuda.max_memory_reserved))}
        for name, peak in zip(("peak_allocated_gib", "peak_reserved_gib"), getattr(self, "sidecar_peaks", ())):
            vram[name] = max(vram[name], (peak+ARENA)/2**30)
        if vram["peak_reserved_gib"] > 4.5:
            raise MemoryError("GAIA VRAM ceiling exceeded")
        self.state = dict(**self.radix_info(), gui=self.gui.status(), radix=self.radix.stats(), vram=dict(vram, ceiling_gib=4.5), ring_id=c.ring_id,
            domain=c.confidence.patch.primary[0], nodes=nodes, edges=edges, input_rings=self.inputs.listing(),
            regime=decision.regime.value if decision else "STAY_PUT",
            primary=decision.c_primary if decision else None,
            scouts=decision.c_scout if decision else {},
            memory=dict(tier="Zero-Copy Paged" if self.paged else "Static",
                total_tokens=n, illuminated_tokens=min(n, self.store.local.size(3)+visible)
                if self.paged else n, graph_recaptures=self.recaptures,
                spotlight_hit_rate=1-sum(m for _, m in transfers)/total if total else None),
            eagle3=dict(active=bool(d and d.draft and self.use_draft), alpha=d.gate.alpha if d and d.draft else None,
                mean_accepted=sum(self.accepted)/len(self.accepted) if self.accepted else None),
            adapters=[k for k, ring in self.rings.items() if ring.ring_type != "input" and self.sleep.path(
                ring.source["adapter"] if ring.source else k).exists()],
            last_nrem=self.last_nrem, sleep=self.last_sleep)
        self.broadcast(event, dict(self.state, **detail))

    @torch.inference_mode()
    def close(self):
        self.backlink.close()
        try:
            self.disk.save(self.control)
        finally:
            for file, _ in self.store.cold.values():
                file.close()
            self.sleep.close()
            if self.decoder:
                self.decoder.close()
            self.store.predictor.close()
            self.model.council.close()

    def stage_static(self, n):
        """Mirror only the required FP16 prefix for eviction or teacher probes."""
        if self.paged:
            return
        for i in range(self.store.layers):
            for kind in (0, 1):
                bank = self.decoder.cache.bank_view(i, kind)
                self.store.chart[i, kind, :, :n].copy_(bank[:, :n], non_blocking=True)
        self.store.length = n

    def clear_kv(self, keep=0):
        system = self.system
        self.invalidate(adapters=False)
        if keep:
            self.system = system
        self.dirty = False
        self.store.flush(self.control.ring_id, keep=keep if self.paged else 0)
        if self.decoder and not self.paged:
            cache = self.decoder.cache
            for i in range(self.store.layers):
                for kind in (0, 1):
                    cache.bank_view(i, kind)[:, keep:].zero_()
            cache.lengths = [0]*len(cache.lengths)
        if self.decoder and self.decoder.draft:
            self.decoder.draft.kv[:, :, keep:].zero_()
        self.topic = self.context = None

    @torch.inference_mode()
    def reset(self, session_id="default"):
        tab = self.sessions.activate(session_id)
        self.radix.release(session_id)
        tab.messages, tab.docs, tab.key = [], [], None
        tab.token_count = tab.hits = tab.misses = tab.hit_tokens = 0
        tab.reset = True
        self.clear_kv(len(self.system[1]) if self.system else 0)
        self.backlink.reset()
        for key in list(self.store.evicted):
            self.store.discard(key)
        c = self.control
        tab.confidence = c.confidence = Confidence(c.confidence.patch, None)
        c.decision = c.manifest = None
        self.commit()
        self.publish()
        return self.state

    def request_sleep(self, kind, topic, mode="gd_only"):
        if mode not in MODES or (kind != "nrem" and mode != "gd_only"):
            raise ValueError("Invalid sleep mode")
        with self.job_lock:
            if self.job:
                raise ValueError("Sleep already queued or running")
            self.job = kind, topic, mode

    def idle(self, elapsed, nrem, rem, mode, interrupted):
        if interrupted.is_set() or self.job:
            return
        memory = self.memory
        if elapsed >= nrem and any(p["status"] == "active" for p in self.harness.active):
            from ..gaia_harness.handoff import submit
            try:
                submit(self)
            except (OSError, ValueError) as exc:
                # Keep Phase 8 running even if a wake journal needs repair.
                self.harness.error = str(exc)
        if elapsed >= nrem and not memory.error and (memory.queue or memory.fast_queue()):
            try:
                if memory.queue:
                    memory.tick(interrupted)
                else:
                    with memory.isolated():
                        memory.fast(interrupted, mode)
            except Exception as exc:
                memory.error = str(exc)
                memory.snapshot("deep_nrem")
            return
        elif elapsed >= rem and self.rem_due:
            self.rem_due = False
            domains = {k: closest_expert(self.control, k).domain for k in self.rings}
            if not dream_pair(self.rings, domains):
                return
            kind, mode = "rem", "gd_only"
        else:
            return

        def checkpoint():
            if interrupted.is_set():
                raise InterruptedError("Foreground request")

        with self.job_lock:
            if self.job or interrupted.is_set():
                return
            self.job = kind, None, mode
        self.auto = True
        self.sleep.checkpoint = checkpoint
        try:
            self.boundary()
        finally:
            self.sleep.checkpoint = None
            self.auto = False

    def status(self, status, **details):
        if self.auto:
            details["source"] = "auto_idle"
        self.last_sleep = dict(kind=self.job[0], status=status, **details)
        self.publish("sleep", source=details.get("source", "manual"))

    @torch.inference_mode()
    def boundary(self, idle=True, canonical=None):
        if not self.job:
            return
        kind, topic, mode = self.job
        try:
            if self.auto:
                self.sleep.checkpoint()
            if kind == "rem":
                if not idle:
                    return
                self.status("dreaming")
                before = set(self.rings)
                self.invalidate()
                preserve = {t.ring_id for t in self.sessions.tabs.values()}
                preserve.update(t["ring_id"] for t in self.memory.store.active.values())
                result = tick(self.sleep, preserve=preserve)
                info = {}
                if result:
                    pair, text, path, fit = result
                    info = dict(pair=pair, dream=text, adapter=path.name,
                                initial=fit.initial, final=fit.final)
                self.commit()
                self.status("complete", pruned=sorted(before-set(self.rings)), **info)
            else:
                if self.fit is None:
                    self.status("emitting" if mode != "gd_only" else "teacher", mode=mode)
                    n = self.store.length if canonical else self.decoder.cache.get_seq_length()
                    if not n:
                        raise ValueError("Send a turn before running NREM")
                    if mode != "hypernet_only" and not canonical:
                        self.stage_static(n)
                    anchors = ["What is 6 times 7?", "Name a city in Spain.",
                               "Write a Python function to reverse a list.", "Why does ice float?"]
                    context = None
                    if mode != "gd_only":
                        prompt, generated = self.context
                        if (prompt < 0).any():
                            raise ValueError("Use gd_only sleep for continuous input turns")
                        context = torch.cat((prompt, prompt.new_tensor([generated])), 1)[:, :n]
                    seed, self.stats = self.sleep.emit(mode, context)
                    states = teacher = self.probe = None
                    if mode != "hypernet_only":
                        topics = [t["subject"][:64] for t in canonical] if canonical else [topic or self.topic]
                        questions, answers, states, teacher = practice(
                            self.store, topics, anchors, self.sleep.checkpoint)
                        self.probe = questions[0], answers[0]
                    self.sleep.training.wait_stream(self.model.stream)

                    def train():
                        with torch.cuda.stream(self.sleep.training):
                            return self.sleep.refine(mode, seed, states, teacher, len(canonical) if canonical else 1)

                    self.fit = self.sleep.worker.submit(train)
                    self.status("training" if mode != "hypernet_only" else "staging", **self.stats)
                if not self.fit.done() and not idle:
                    return
                if self.last_sleep["status"] in ("training", "staging"):
                    initial, final, kl, steps, a, b, ms = self.fit.result()
                    if self.auto:
                        self.sleep.checkpoint()
                    self.invalidate()
                    self.sleep.publish_down(a, b)
                    if hasattr(self, 'semantic'):
                        self.semantic.invalidate()
                    self.last_nrem = dict(self.stats, initial=initial, final=final, anchor_kl=kl,
                                          steps=steps, rank=len(a), refine_ms=ms)
                    self.status("published")
                if not idle:
                    return
                self.clear_kv()
                self.rings[self.control.ring_id].distilled = True
                if self.probe is not None:
                    self.last_nrem = dict(self.last_nrem, retention=self.retained(*self.probe))
                if not canonical:
                    self.commit()
                self.status("complete")
        except InterruptedError:
            self.sleep.training.synchronize()
            self.status("preempted")
        except Exception as exc:
            if self.auto and kind == "nrem":
                self.dirty = False
            self.status("failed", error=str(exc))
        with self.job_lock:
            self.job = self.fit = None

    def retained(self, question, answer):
        ids = chat(self.model.tokenizer, question)
        tokens = []
        for _ in range(5):
            x, skip, base = self.store.readout(ids, down=True)
            delta = (x[-1:] @ self.model.down_a.T) @ self.model.factors[-1, 1]
            logits = self.model.lm_head(self.model.model.norm(skip[-1:]+(base[-1:]+delta)))
            token = int(logits.argmax())
            if token in self.decoder.eos:
                break
            tokens.append(token)
            ids = torch.cat((ids, ids.new_tensor([[token]])), 1)
        return self.model.tokenizer.decode(tokens).strip() == answer

    @torch.inference_mode()
    def generate(self, messages, limit, thinking, eagle, temperature, emit, started, stream=False, protocol=None,
                 reference=None, soft=None):
        tok = self.model.tokenizer
        tools = protocol.plan.tools if protocol and protocol.plan.active else None
        ids = tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
            enable_thinking=thinking, return_tensors="pt")
        if soft is not None:
            injection = boundary(tok, ids[0].tolist())
            # Placeholder positions exist only for routing offsets. Neither
            # the transformer nor the text trie sees a surrogate token ID.
            ids = torch.cat((ids[:, :injection], ids.new_full((1, len(soft)), -1),
                             ids[:, injection:]), 1)
        size = ids.size(1)
        if size+limit > CAPACITY:
            raise ValueError("Prompt and completion exceed 32768 tokens")
        paged = size+limit > STATIC
        use_draft = not paged if eagle == "auto" else eagle
        # A resident speculative decoder already has an M=1 graph.
        keep_draft = soft is not None and self.paged == paged and bool(self.decoder.draft)
        self.select(paged, use_draft or keep_draft)
        self.use_draft = use_draft
        d, c = self.decoder, self.control
        if not paged:
            self.store.length = 0
        self.store.predictor.transfers.clear()
        self.store.predictor.scans.clear()
        body = messages[-1]["content"]
        if body.lower().startswith("remember that "):
            body = body[14:].split(" is ", 1)[0] or body
        self.topic = tok.decode(tok.encode(body)[:14])
        prompt_ids = ids[0].tolist()
        tab = self.sessions.active
        generation = (c.ring_id, self.generation, self.model.revision, thinking, tuple(tab.docs))
        prefix = 0
        # Qwen3 has no implicit system message. Its stable default is the user header.
        explicit = messages[0]["role"] == "system"
        header = (tok.apply_chat_template(messages[:1], tools=tools, enable_thinking=thinking)
                  if explicit else tok.encode("<|im_start|>user\n", add_special_tokens=False))
        key = (c.ring_id, self.model.revision, thinking)
        reusable = (prompt_ids[:len(header)] == header and
                    (not paged or len(header) <= size-32))
        system = (key, header) if reusable else None
        if self.context is None and system and system == self.system and (explicit or len(messages) == 1):
            prefix = len(header)
            if paged:
                self.store.length = prefix
            else:
                d.cache.lengths = [prefix]*len(d.cache.lengths)
        self.system = None
        if self.cached_generation == generation and len(self.cached_token_ids) == d.cache.get_seq_length():
            for a, b in zip(self.cached_token_ids, prompt_ids[:-1]):
                if a != b:
                    break
                prefix += 1
            if paged:
                # Spotlight selection depends on the final 32 prompt rows.
                prefix = min(prefix, self.paged_stable, max(0, size-32))
        if self.route_rows is None:
            self.route_rows = torch.zeros((d.cache.capacity, self.model.config.hidden_size),
                                          dtype=torch.half, device="cpu" if paged else "cuda")
        tab.hit_tokens = 0
        if not reference and not tab.reset:
            if paged:
                self.store.rewind(0)
                self.model.stream.synchronize()
            tab.hit_tokens = self.radix.restore(generation, prompt_ids, self.banks(),
                                                32 if paged else 1, prefix)
            prefix = max(prefix, tab.hit_tokens)
            if paged:
                self.store.length = prefix
            else:
                d.cache.lengths = [prefix]*self.store.layers
        if reference and not paged:
            from ..gaia_ingest.pipeline import restore_prefix
            prefix = restore_prefix(self, reference, prompt_ids)
        self.cached_token_ids = []  # A failed/aborted append cannot be resumed.
        ids = ids.cuda()
        suffix = ids[:, prefix:]
        tokens, pending = [], []
        self.context = ids, tokens
        if soft is not None:
            offset = injection-prefix
            suffix = self.model.model.embed_tokens(suffix.clamp_min(0))
            suffix[0, offset:offset+len(soft)].copy_(soft)
        field = "content"
        first_at = None
        handoff = []

        def output(token):
            nonlocal first_at, field
            tokens.append(token)
            if token in d.eos:
                return
            pending.append(token)
            text = tok.decode(pending, clean_up_tokenization_spaces=False)
            if protocol:
                if text.endswith("\ufffd"):
                    text = ""
                else:
                    pending.clear()
                protocol.feed(token, text)
                if first_at is None:
                    first_at = perf_counter()
                return
            if text.endswith("\ufffd"):
                return
            pending.clear()
            if text in ("<think>", "</think>"):
                field = "reasoning_content" if text == "<think>" else "content"
                return
            emit({field: text})
            if first_at is None:
                first_at = perf_counter()

        def step(remaining):
            start = d.cache.get_seq_length()
            if protocol:
                result = d.step(temperature, remaining=remaining, mask=protocol.mask,
                                barriers=protocol.barriers)
            else:
                result = d.step(temperature, remaining=remaining, speculate=use_draft)
            if self.features is not None and not paged:
                width, _, _, n = d.history[-1]
                self.features[:, start:start+n].copy_(d.graphs[width].fused[:, :n])
            return result

        # Routing pools the entire latest user body, even on a one-token retry.
        with Activation(self.model, ids) as capture:
            prefill_start = perf_counter()
            prefill = d.prefill if soft is None else d.prefill_embeds
            token = prefill(suffix, prefix=prefix, temperature=temperature, features=self.features,
                            mask=protocol.mask if protocol else None)
            del suffix
            ready = perf_counter()
            output(token)
        rows = capture.rows
        if sum(map(len, rows)) > size-prefix:
            del rows[-2]  # Discard the paged spotlight probe.
        offset = prefix
        for block in rows:
            self.route_rows[offset:offset+len(block)].copy_(block)
            offset += len(block)
        if reference:
            capture.start = max(capture.start, prefix)
        if capture.start < prefix:
            rows.insert(0, self.route_rows[capture.start:prefix].to(ids.device))
        shift = min(prefix, capture.start)
        capture.start -= shift
        capture.stop -= shift
        telemetry = c.telemetry
        intent = torch.nn.functional.normalize(capture.vector() - telemetry.center, dim=0)
        alignment = telemetry.matrix @ intent
        confidence = ((alignment - telemetry.midpoint) * telemetry.gain).sigmoid()
        scores = dict(zip(telemetry.ids, confidence.tolist()))
        intent = intent.tolist()
        probs = d.last_decode_logits[0].double().softmax(-1).tolist()
        self.prefill_probability = probs[tokens[0]]
        del rows, capture

        def cushion():
            if len(tokens) < limit and tokens[-1] not in d.eos and not (protocol and protocol.done):
                output(step(1)[0])

        def trace(stage):
            if stage == "complete":
                stage = "hot_attach"
            handoff.append(stage)

        history = 0
        if len(messages) > 1:
            history = len(tok.apply_chat_template(messages[:-1], tools=tools, enable_thinking=thinking))
            history = min(history, size)
            if c.confidence.window:
                self.stage_static(history)
        old = c.ring_id
        if not reference:
            c.route(intent, scores, probs, size-history, history, cushion, trace)
        if old != c.ring_id:
            self.backlink.release()
            promoted = self.backlink.promote(c.ring_id)
            if self.store.snapshots.get(old) is not None:
                self.store.swap_out(old)
            trace("unload")
            # The router commits the new ring ID and edge only after hot attach.
            weight = self.rings[old].outgoing[c.ring_id].weight
            for stage in handoff:
                self.publish("handoff", stage=stage, from_ring=old, to_ring=c.ring_id,
                             edge_weight=weight, prefetched=promoted)
        if not reference:
            self.rings[c.ring_id].distilled = False
        if old != c.ring_id:
            self.commit()
        self.publish()
        decode_start = last = perf_counter()
        offset = len(tokens)
        sampled_at, sampled_count = decode_start, offset
        next_tick = decode_start + .04
        while len(tokens) < limit and tokens[-1] not in d.eos and not (protocol and protocol.done):
            self.boundary(idle=False)
            for token in step(limit-len(tokens)):
                output(token)
            width, accepted, _, _ = d.history[-1]
            if width == 4:
                self.accepted.append(accepted)
            now = perf_counter()
            if stream and now >= next_tick:
                decision = c.decision
                self.broadcast("tick", dict(**self.radix_info(), radix=self.radix.stats(),
                    ts_ms=int(time()*1000), tok_s=(len(tokens)-sampled_count)/(now-sampled_at),
                    vram_alloc_gib=(torch.cuda.memory_allocated()+ARENA)/2**30,
                    vram_res_gib=(torch.cuda.memory_reserved()+ARENA)/2**30,
                    eagle_alpha=d.gate.alpha if d.draft else None, eagle_active=use_draft,
                    active_ring=c.ring_id, regime=self.state["regime"],
                    c_primary=self.state["primary"], c_scouts=self.state["scouts"],
                    kl_div=decision.kl if decision else None))
                sampled_at, sampled_count = now, len(tokens)
                # Keep cadence across uneven speculative steps, skipping missed slots.
                next_tick += .04
                if next_tick <= now:
                    next_tick = now + .04
            if now-last > .1:
                self.publish()
                last = perf_counter()
        reason = "stop" if tokens[-1] in d.eos else "length"
        if protocol:
            reason = protocol.finish(reason)
        elif pending:
            emit({field: tok.decode(pending)})
        end = perf_counter()
        self.dirty = self.rem_due = True
        tab.hits += bool(tab.hit_tokens)
        tab.misses += not tab.hit_tokens
        tab.reset = False
        tab.key = None
        self.radix.release(tab.session_id)
        if not reference and generation[:3] == (c.ring_id, self.generation, self.model.revision):
            self.system = system
            # The last sampled token is pending, including EOS.
            self.cached_token_ids = prompt_ids + tokens[:-1]
            if soft is not None:
                self.cached_token_ids = prompt_ids[:injection]
            self.cached_generation = generation
            self.paged_stable = max(0, size-32)
            if soft is not None:
                self.paged_stable = min(injection, self.paged_stable)
            tab.key = generation
            stable = prompt_ids[:self.paged_stable] if paged else self.cached_token_ids
            if paged:
                self.model.stream.synchronize()
            pin = len(header) if system and tab.session_id == "default" and not any(
                node.pinned for node in self.radix.nodes) else 0
            self.radix.insert(tab.session_id, generation, stable, self.banks(), pin)
            self.model.stream.synchronize()
        breakdown = dict(**self.radix_info(), route_ms=round((prefill_start-started)*1000, 2),
                         prefill_ms=round((ready-prefill_start)*1000, 2),
                         first_tok_ms=round(((first_at or ready)-ready)*1000, 2),
                         cached_prefix_tokens=prefix, prefilled_tokens=size-prefix)
        timings = {**self.radix_info(), "ttft_breakdown_ms": breakdown, "ttft_ms": round(((first_at or end)-started)*1000, 2),
                   "tok/s": round((len(tokens)-1)/max(end-(first_at or end), 1e-9), 2),
                   "decode_tok_s": round((len(tokens)-offset)/max(end-decode_start, 1e-9), 2)}
        self.publish()
        return dict(timings=timings, usage=dict(prompt_tokens=size, completion_tokens=len(tokens),
            total_tokens=size+len(tokens)), x_gaia_telemetry=dict(self.state, handoff=handoff)), reason

