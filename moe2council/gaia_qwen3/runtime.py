"""Static FP16 cache and single-token graph for the Council generation loop."""
import torch

from ..council_runtime import CouncilEngine, CouncilEngineConfig
from ..generation_kernel import RegionalKVCache, RegionalQwenKernel
from ..native_slab import RingPageManager
from .decode import prepare_decode


class StaticKV(RegionalKVCache):
    capturing = False

    def update(self, key_states, value_states, layer_idx, cache_kwargs):
        pos = cache_kwargs["cache_position"]
        banks = [self.bank_view(layer_idx, kind) for kind in (0, 1)]
        for bank, states in zip(banks, (key_states, value_states)):
            bank.index_copy_(1, pos, states[0])
        end = self.capacity
        if not self.capturing:
            self.lengths[layer_idx] += len(pos)
            self.update_calls += 1
            end = self.lengths[layer_idx]
        return tuple(bank[None, :, :end] for bank in banks)


class Qwen3Kernel:
    # Share the existing snapshot, rewind and logit retention conventions.
    reset_session_state = RegionalQwenKernel.reset_session_state
    truncate = RegionalQwenKernel.truncate
    retain_logits = RegionalQwenKernel.retain_logits
    adapters = ()
    page_size = 16
    _logit_buffer = None

    @torch.inference_mode()
    def __init__(self, model, capacity=4096):
        if type(capacity) is not int or not 0 < capacity <= 32768 or capacity % self.page_size:
            raise ValueError("Use a multiple of 16 up to 32768 tokens")
        self.model = model
        c = model.config
        kv_bytes = 4 * c.num_hidden_layers * capacity * c.num_key_value_heads * c.head_dim
        if model.weight_bytes + kv_bytes + 512 * 2**20 > 4.5 * 2**30:
            raise MemoryError("Insufficient workspace within 4.5 GiB for this static context")
        options = dict(device="cuda", dtype=torch.float16, backend="torch")
        self.cache = StaticKV(c, capacity, self.page_size, **options)
        self.context = RingPageManager(capacity // self.page_size, self.page_size, c.hidden_size, **options)
        self.handoffs = []
        self._lookup_graphs = {}
        self._graph_input = torch.zeros((1, 1), device="cuda", dtype=torch.long)
        self._graph_pos = torch.zeros(1, device="cuda", dtype=torch.long)
        self.cache.capturing = True
        self.native_decode = prepare_decode(model, self.cache, self._graph_input, self._graph_pos)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        def step():
            if self.native_decode:
                logits = self.native_decode()[0][:, -1]
            else:
                logits = model(self._graph_input, self.cache, self._graph_pos).logits[:, -1]
            return logits, logits.argmax(-1)

        with torch.cuda.stream(stream):
            for _ in range(3):
                step()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self._intent_decode_logits, token = step()
        self.decode_graphs = [(graph, token)]
        self.cache.capturing = False
        self.reset_session_state()

    def __enter__(self):
        if torch.cuda.current_stream() != self.model.stream:
            raise RuntimeError("Use the backbone's compute stream")
        return self

    def __exit__(self, *exc):
        return False

    def select_intent(self, ring_id):
        if ring_id not in (None, 0):
            raise ValueError("Only the base route is available in Phase 1")
        self.intent_ring = ring_id

    def prepare_lookup_graph(self, count):
        # Variable-length drafts use the same cache with eager block verification.
        return

    @torch.inference_mode()
    def replay_decode(self, current):
        pos = self.cache.step_positions(1)
        self._graph_input.copy_(current)
        self._graph_pos.copy_(pos)
        graph, token = self.decode_graphs[0]
        graph.replay()
        self.position = self.cache.get_seq_length()
        self.cache.lengths = [self.position + 1] * len(self.cache.keys)
        self.cache.update_calls += len(self.cache.keys)
        self.last_decode_logits = self._intent_decode_logits
        self.last_was_graph = True
        return token

    def verify(self):
        if len(set(self.cache.lengths)) != 1:
            raise RuntimeError("KV layer lengths diverged")
        return dict(kv_engine="qwen3_static_fp16", tokens=self.cache.get_seq_length())


class PagedQwen3Kernel(Qwen3Kernel):
    """Eager decode. CPU prediction and variable visibility preclude graph replay."""
    decode_graphs = _intent_decode_logits = None

    @torch.inference_mode()
    def __init__(self, model, capacity, layout):
        from ..gaia_slabs.paged import PagedKV
        self.model = model
        self.cache = PagedKV(model, capacity, layout)
        # SessionCacheManager uses context dtype/device for its empty snapshot pool.
        self.context = self.cache.local
        self.handoffs = []
        self.reset_session_state()

    def reset_session_state(self):
        self.cache.rewind(0)
        self.handoffs.clear()
        self.position = 0
        self.active_ring = self.intent_ring = self.last_decode_logits = None
        self.last_was_graph = False

    def truncate(self, length):
        if type(length) is not int or not 0 <= length <= self.cache.length:
            raise ValueError("Invalid cache rewind")
        self.cache.rewind(length)
        self.position = max(0, length-1)

    def verify(self):
        return dict(kv_engine="qwen3_paged_fp16", tokens=self.cache.length)


class Qwen3Engine(CouncilEngine):
    def __init__(self, model, capacity=4096, *, slabs=None):
        self.slabs = slabs
        super().__init__(model, model.tokenizer, CouncilEngineConfig(
            capacity=capacity, device="cuda", backend="torch", regions=1,
            eos_token_ids=model.generation_config.eos_token_id))
        if slabs is not None:
            # The chart and mmap tier own offload. Never create a second KV pool.
            self.config.max_host_bytes = self.config.max_offloaded_sessions = 0

    def create_kernel(self, trigger=None):
        if self.slabs is not None:
            return PagedQwen3Kernel(self.model, self.config.capacity, self.slabs)
        return Qwen3Kernel(self.model, self.config.capacity)

    def _lookup_options(self, request):
        options = super()._lookup_options(request)
        options["revision"] = lambda: self.model.revision
        return options
