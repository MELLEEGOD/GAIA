"""One active conversation per Qwen3 kernel, one shared graph per host."""
import time
from uuid import uuid4

import torch

from ..gaia_qwen3 import Qwen3Backbone, sampling_defaults
from ..generation_kernel import greedy_generate_stream
from ..sampling import SamplingConfig
from .confidence import Confidence, ExpertPatch
from .interfaces import CouncilClient, SlabStore
from .protocols import HandoffManifest
from .ring_graph import cosine


class ControlledBackbone(Qwen3Backbone):
    # The original alias detaches *all* factors. Council has its own residency.
    @torch.inference_mode(False)
    def __init__(self, council: CouncilClient):
        # Frozen norm/head must still be usable for adapter input gradients
        # when the caller constructs the engine inside inference_mode.
        super().__init__()
        self.council = council

    def unload_council(self):
        self.council.unload_council()


class Orchestrator:
    def __init__(self, engine, kernel, graph, store: SlabStore, user_id, ring_id,
                 metadata, patch, anchor, *, telemetry=None):
        self.engine, self.kernel = engine, kernel
        self.model = engine.model
        self.graph, self.store = graph, store
        self.user_id, self.ring_id = user_id, ring_id
        self.metadata = metadata
        self.telemetry = telemetry
        self.decision = self.sleep = None
        self.confidence = Confidence(patch, anchor)
        self.manifest = None
        self.model.attach_ring(self.factors(ring_id, patch))

    def factors(self, ring_id, patch):
        spec = self.store.prefetch(patch)
        if self.sleep is not None:
            self.sleep.restore(ring_id, spec)
        return spec

    def _manifest(self, intent, decision, probabilities, target, prompt_length, start):
        experts = self.metadata.experts
        scores = [cosine(intent, e.signature_vec) for e in experts]
        best = max(range(len(scores)), key=lambda i: (
            experts[i].domain == decision.bias, scores[i]))
        core = ExpertPatch((experts[best].expert_id,), {})
        parent = self.graph.users[self.user_id][self.ring_id].centroid
        manifest = HandoffManifest(
            schema_version="1.0", handoff_uuid=str(uuid4()), timestamp=time.time(),
            user_id=self.user_id, source_ring_id=self.ring_id, target_ring_id=target,
            context_window_mapping={"history": [0, start], "prompt": [start, start + prompt_length]},
            parent_summary_embedding=parent, council_prob_vectors={
                "active": self.confidence.anchor, "incoming": probabilities,
                "core": [float(i == best) for i in range(len(scores))]},
            novelty_score=min(1., max(0., 1 - cosine(intent, parent))),
            backlinks=[self.ring_id], expert_metadata=self.metadata, project_file_refs=[])
        return core, HandoffManifest.from_json(manifest.to_json())

    @torch.inference_mode()
    def generate(self, input_ids, intent=None, scores=None, probabilities=None, *,
                 max_tokens=128, trace=None):
        """One observation per turn. Resume the same sampler after two cushion tokens."""
        if self.sleep is not None:
            self.sleep.finish()
        cache = self.kernel.cache
        start = cache.get_seq_length()
        if start + input_ids.size(1) + max_tokens > cache.capacity:
            raise ValueError("Context capacity exceeded")
        eos = self.engine.config.eos_token_ids
        stream = greedy_generate_stream(self.model, input_ids, self.kernel,
            max_new_tokens=max_tokens, eos_token_ids=eos,
            sampling=SamplingConfig(seed=42, **sampling_defaults(False)))
        tokens = []
        if self.telemetry is not None:
            if any(x is not None for x in (intent, scores, probabilities)):
                raise ValueError("Live sessions take token IDs only")
            try:
                first, intent, scores, probabilities = self.telemetry.prefill(
                    self.kernel, input_ids, stream)
                tokens.append(first)
            except BaseException:
                stream.close()
                self.kernel.truncate(start)
                raise
        def cushion():
            for token in stream:
                tokens.append(token)
                if len(tokens) == 2 or token in eos or len(tokens) == max_tokens:
                    break

        try:
            self.route(intent, scores, probabilities, input_ids.size(1), start, cushion, trace)
        except BaseException:
            stream.close()
            self.kernel.truncate(start)
            raise
        if self.sleep is None:
            tokens.extend(stream)
        else:
            self.graph.users[self.user_id][self.ring_id].distilled = False
            for token in stream:
                tokens.append(token)
                self.sleep.boundary(input_ids)
            self.sleep.boundary(input_ids)
            self.sleep.finish()
        return tokens

    def route(self, intent, scores, probabilities, prompt_length, start, cushion, trace=None):
        """Run the same observation and two-token handoff for either decoder."""
        decision = self.decision = self.confidence.observe(scores, probabilities)
        target = self.graph.match(self.user_id, intent) if decision.confirmed else self.ring_id
        novelty = 0.
        if target != self.ring_id:
            target = target or str(uuid4())
            core, manifest = self._manifest(intent, decision, probabilities, target,
                                            prompt_length, start)
            previous = self.confidence.patch
            if self.telemetry is None:
                self.store.evict_to_ram(self.ring_id, previous)
            else:
                self.store.evict_to_ram(self.ring_id, previous, length=start)
            try:
                if trace:
                    trace("evicted")
                self.model.attach_ring(self.factors(target, core))
                future = self.model.council.select_completion(manifest, intent)
                try:
                    cushion()
                    if trace:
                        trace("cushion")
                    complete = future.result()
                    if not set(core.ids) <= set(complete.ids):
                        raise ValueError("Council dropped core")
                    self.model.hot_attach_experts(self.factors(target, complete))
                finally:
                    self.model.unload_council()
                if trace:
                    trace("complete")
            except BaseException:
                self.model.attach_ring(self.factors(self.ring_id, previous))
                raise
            self.graph.record(self.user_id, target, intent, self.ring_id)
            self.ring_id = target
            self.manifest = manifest
            self.metadata = manifest.expert_metadata
            self.confidence = Confidence(complete, probabilities)
            novelty = manifest.novelty_score
        self.graph.macro_step(self.user_id, self.ring_id, novelty)
