"""Hardware inference for the formal harness, one model/configuration per worker."""

import gc
from contextlib import closing
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks.benchmark_streaming_sessions import memory, drift
from benchmarks.eval_formal_suite import ROOT, row_result, summarize
from benchmarks.formal_fixtures import DOMAIN_SEEDS
from moe2council import CouncilEngine, CouncilEngineConfig, GenerationRequest
from moe2council.checkpoints import read_checkpoint
from moe2council.native_slab import load_native
from moe2council.speculative import lookup_status
from moe2council.tool_calls import ToolPlan
from moe2council.text_intents import encode_intent_text


def release_cuda_caches():
    gc.collect()
    torch.cuda.synchronize()
    # This isolated worker has released every graph/model. cuBLAS keeps a workspace
    # per native compute stream even after its allocator dies; include it in teardown.
    clear_workspaces = getattr(torch._C, '_cuda_clearCublasWorkspaces', None)
    if clear_workspaces is not None:
        clear_workspaces()
    torch.cuda.empty_cache()


def prepare_cases(tokenizer, cases):
    prepared = []
    for suite, entries in cases.items():
        for case in entries:
            messages = [dict(role='user', content=case['prompt'])]
            options = dict(tools=case['tools']) if 'tools' in case else {}
            ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors='pt', **options)
            prepared.append((suite, case, ids))
    return prepared


def constraints(suite, case):
    if suite == 'tools' and 'tools' in case:
        plan = ToolPlan(case['tools'], case.get('tool_choice', 'required'))
        return plan.response_format() if plan.forced else None
    if 'schema' in case:
        return dict(type='json_schema', json_schema=dict(name='evaluation', strict=True, schema=case['schema']))
    return None


class TokenArrivals:
    """HF generate streamer: one host timestamp per newly emitted token."""
    def __init__(self):
        self.skip_prompt = True
        self.arrivals = []
        self.started = perf_counter()

    def put(self, values):
        if self.skip_prompt:
            self.skip_prompt = False
            return
        # generate supplies CPU token IDs to its streamer.
        for _ in values.reshape(-1).tolist():
            self.arrivals.append(perf_counter() - self.started)

    def end(self):
        pass


def make_engine(model, tokenizer, name, args, capacity):
    checkpoint = read_checkpoint(args.checkpoint)['state'] if args.checkpoint is not None and name == 'gaia_council' else None
    layout = checkpoint['layout'] if checkpoint else None
    layers = tuple(row['layer'] for row in layout['adapters']) if layout else tuple(range(len(model.model.layers)))
    engine = CouncilEngine(model, tokenizer, CouncilEngineConfig(device='cuda', backend='native', capacity=capacity,
        regions=checkpoint['routing']['regions'] if checkpoint and checkpoint['routing'] else 1,
        target_layers=layers, rank=layout['rank'] if layout else 16,
        scaling=layout['scaling'] if layout else 1., trigger_mode=layout['trigger_mode'] if layout else 'always',
        speculative_lookup=True, kv_offload_dtype='int8', max_active_sessions=1,
        auto_intent=name == 'gaia_council', min_similarity=.1, min_margin=.01))
    if engine.backend != 'native':
        raise RuntimeError('Formal GPU comparison requires the native backend')
    provenance = None
    if name == 'gaia_council':
        if checkpoint:
            engine.load_checkpoint(args.checkpoint)
            provenance = dict(kind='supplied_checkpoint', sha256=read_checkpoint(args.checkpoint)['sha256'])
        else:
            # Small deterministic nonzero factors exercise all layers, not specialist quality.
            for ring in (1, 2, 3):
                engine.acquire_ring(ring)
                patches = []
                for (layer, projection), row in engine._adapter_layouts.items():
                    rank = engine.config.rank
                    a = torch.linspace(-.001, .001, rank * row['in_features']).view(rank, -1)
                    b = torch.linspace(-.001, .001, rank * row['out_features']).view(-1, rank) * (ring / rank)
                    patches.append(dict(target_layer=layer, target_proj=projection, a=a, b=b))
                engine.patch_bundle(ring, patches, version=1, wait=True)
            engine.register_intents([dict(label=str(ring), ring_id=ring, seed_texts=texts) for ring, texts in DOMAIN_SEEDS.items()])
            # Exercise the exact checkpoint path consumed by the serving CLI.
            import tempfile
            with tempfile.TemporaryDirectory(prefix='gaia_formal_council_') as directory:
                path = Path(directory) / 'council.json'
                metadata = engine.save_checkpoint(path)
                engine.load_checkpoint(path)
            provenance = dict(kind='synthetic_nonzero_factors', rank=16, layers=list(layers),
                              rings=4, sha256=metadata['sha256'], trained_specialists=False)
        if engine.config.min_similarity is None:
            engine.config.min_similarity = .1
        if engine.config.min_margin is None:
            engine.config.min_margin = .01
    return engine, provenance


@torch.inference_mode()
def configuration_pass(name, cases, args, *, warm_only=False):
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.model, cache_dir=ROOT / '.model-cache/hub',
        local_files_only=True, torch_dtype=torch.float16, device_map='cuda', attn_implementation='sdpa').eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, cache_dir=ROOT / '.model-cache/hub', local_files_only=True)
    prepared = prepare_cases(tokenizer, cases)
    prompt_digest = hashlib.sha256(json.dumps([ids.tolist() for _, _, ids in prepared]).encode()).hexdigest()
    capacity = ((max(ids.shape[1] for _, _, ids in prepared) + args.max_tokens + 31) // 16) * 16
    eos = model.generation_config.eos_token_id
    eos = tuple(eos) if isinstance(eos, list) else () if eos is None else (eos,)
    engine, provenance = make_engine(model, tokenizer, name, args, capacity) if name != 'vanilla_hf' else (None, None)

    def generate(suite, case, ids, prefix=False, max_tokens=None):
        max_tokens = args.max_tokens if max_tokens is None else max_tokens
        if engine is None:
            gpu_ids = ids.to('cuda')
            past = model(input_ids=gpu_ids[:, :ids.shape[1] // 2], use_cache=True).past_key_values if prefix else None
            torch.cuda.synchronize()
            streamer = TokenArrivals()
            output = model.generate(input_ids=gpu_ids, attention_mask=torch.ones_like(gpu_ids), past_key_values=past,
                max_new_tokens=max_tokens, do_sample=False, pad_token_id=getattr(tokenizer, 'pad_token_id', None) or 0,
                repetition_penalty=1., temperature=0., top_p=1., top_k=0,
                eos_token_id=list(eos) if eos else None, streamer=streamer, use_cache=True)
            tokens = output[0, ids.shape[1]:].cpu().tolist()
            return tokenizer.decode(tokens, skip_special_tokens=True), streamer.arrivals, None, None
        response_format = constraints(suite, case) if name == 'gaia_council' else None
        schema_probe = prefix and max_tokens == 1 and response_format is not None
        request = GenerationRequest(input_ids=ids, intent_text=case['prompt'] if name == 'gaia_council' else None,
            max_new_tokens=args.max_tokens if schema_probe else max_tokens,
            eos_token_ids=eos, session_id='formal', seed=args.seed,
            shared_prefix=ids[0, :ids.shape[1] // 2].tolist() if prefix else (),
            response_format=response_format)
        torch.cuda.synchronize()
        started = perf_counter()
        arrivals, tokens = [], []
        try:
            with closing(engine.generate_stream(request)) as stream:
                for token in stream:
                    tokens.append(token)
                    arrivals.append(perf_counter() - started)
                    if schema_probe:
                        break
            routed = engine._sessions['formal']['ring_id'] if name == 'gaia_council' else None
            decision = engine.intent_decision(encode_intent_text(model, tokenizer, case['prompt'], engine._intent_idf)) if name == 'gaia_council' else None
            return tokenizer.decode(tokens, skip_special_tokens=True), arrivals, routed, decision['abstained'] if decision else None
        finally:
            engine.close_session('formal')

    rows = []
    dev_only = getattr(args, 'dev_only', False)
    try:
        # All prompt/prefix/constraint shapes are warmed before raw drift sampling.
        for index, (suite, case, ids) in enumerate(prepared):
            generate(suite, case, ids, max_tokens=1 if dev_only else args.max_tokens)
            if not dev_only:
                generate(suite, case, ids, prefix=True, max_tokens=1)
                generate(suite, case, ids, prefix=True, max_tokens=1)
            print(f"{name} {'library' if warm_only else 'measurement'} warmup {index + 1}/{len(prepared)} {suite} {case['id']}", flush=True)
        if dev_only:
            # Exercise full decode capacity without repeating every dev answer.
            generate(*max(prepared, key=lambda row: row[2].shape[1]))
        gc.collect()
        if warm_only:
            return None
        before = memory()
        torch.cuda.reset_peak_memory_stats()
        if engine:
            engine.speculative_stats.update(drafted=0, accepted=0, target_steps=0, generated=0)
        observed_peak = before['device_used']
        for suite, case, ids in prepared:
            text, arrivals, routed, abstained = generate(suite, case, ids)
            # Populate this prefix even when the bounded prefix LRU evicted it.
            prefix_arrivals = []
            if not dev_only:
                generate(suite, case, ids, prefix=True, max_tokens=1)
                _, prefix_arrivals, _, _ = generate(suite, case, ids, prefix=True, max_tokens=1)
            rows.append(row_result(suite, case, text, arrivals=arrivals, routed=routed,
                abstained=abstained,
                prefix_ttft=prefix_arrivals[0] * 1000 if prefix_arrivals else None, timeout=args.code_timeout))
            observed_peak = max(observed_peak, memory()['device_used'])
            print(f"{name} {suite} {case['id']}: {rows[-1]['scores']}", flush=True)
        close_drift = drift(before, memory())
        native_bytes = engine.allocator.pool_bytes if engine else 0
        owned_peak = torch.cuda.max_memory_reserved() + native_bytes
        capacity_bytes = torch.cuda.get_device_properties(0).total_memory
        return dict(summary=summarize(rows), cases=rows, prompt_token_sha256=prompt_digest,
            eos_token_ids=list(eos), primary_max_new_tokens=args.max_tokens, prefix_probe_max_new_tokens=1,
            peak_vram_bytes=owned_peak, peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
            sampled_peak_device_used_bytes=observed_peak, device_capacity_bytes=capacity_bytes,
            under_device_ceiling=owned_peak < capacity_bytes and observed_peak <= capacity_bytes,
            device_used_saturated=observed_peak == capacity_bytes,
            ceiling_scope='Tracked owned peak is strictly below physical capacity. WDDM device-used can saturate; saturation alone does not establish available physical headroom.',
            post_close_drift_bytes=close_drift, speculative_acceptance_rate=lookup_status(engine.speculative_stats)['acceptance_rate'] if engine else None,
            adapter_provenance=provenance, gpu_slots=len(engine.session_cache.slots) if engine else None,
            measurement_scope=('Dev sanity check; prefix timings omitted.' if dev_only else
                'Client token arrivals; model load and graph capture excluded. Prefix TTFT probes generate one token: HF retained FP16 KV; GAIA restored INT8 host prefix in one GPU slot.'))
    finally:
        if engine:
            for sid in tuple(engine._sessions):
                engine.close_session(sid)
            for ring in tuple(engine._ring_pages):
                engine.evict_ring(ring)
        del generate, engine, model, tokenizer, prepared
        gc.collect()
        torch.cuda.empty_cache()


def real_run(name, cases, args):
    if not torch.cuda.is_available():
        raise RuntimeError('Real comparison requires CUDA; use --mock for CPU CI')
    if name != 'vanilla_hf':
        load_native()
    # Warm CUDA libraries and then release all owned resources before teardown baseline.
    configuration_pass(name, cases, args, warm_only=True)
    release_cuda_caches()
    before = memory()
    result = configuration_pass(name, cases, args)
    release_cuda_caches()
    result['teardown_drift_bytes'] = drift(before, memory())
    result['zero_drift'] = all(value == 0 for values in (result['post_close_drift_bytes'], result['teardown_drift_bytes']) for value in values.values())
    result['gpu'] = torch.cuda.get_device_name()
    result['teardown_cleanup'] = 'Models/graphs/slabs released; GC, CUDA synchronization, cuBLAS workspace cache clear when available, empty_cache. Post-close drift is raw before this teardown cleanup.'
    return result
