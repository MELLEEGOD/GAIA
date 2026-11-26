"""Versioned, checksummed JSON/FP16 checkpoints; never deserialize executable code."""

import base64
import hashlib
import json
import math
import os
from pathlib import Path

import torch

from core.atomic_io import atomic_write


FORMAT = "moe2council.checkpoint"
VERSION = 1
MAX_FILE_BYTES = 128 * 1024 * 1024


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def checkpoint_path(path, directory=None):
    if not isinstance(path, (str, os.PathLike)) or not str(path):
        raise ValueError("Use a nonempty checkpoint path")
    if directory is None:
        return Path(path).resolve()
    root = Path(directory).resolve(strict=True)
    candidate = Path(path)
    if (candidate.is_absolute() or candidate.drive or ".." in candidate.parts or candidate.is_reserved()
            or any(":" in part for part in candidate.parts)):
        raise ValueError("Checkpoint path must be relative to the checkpoint directory")
    candidate = (root / candidate).resolve()
    if candidate == root or root not in candidate.parents:
        raise ValueError("Checkpoint path escapes the checkpoint directory")
    return candidate


def write_checkpoint(path, state):
    document = dict(format=FORMAT, version=VERSION, sha256=hashlib.sha256(canonical(state)).hexdigest(), state=state)
    encoded = canonical(document)
    if len(encoded) > MAX_FILE_BYTES:
        raise ValueError("Checkpoint exceeds the 128 MiB size limit")
    atomic_write(path, encoded)
    return document["sha256"]


def read_checkpoint(path):
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("Checkpoint exceeds the 128 MiB size limit")

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate checkpoint JSON key")
            result[key] = value
        return result

    def invalid_number(value):
        raise ValueError("Non-finite checkpoint JSON number")

    with path.open("rb") as stream:
        encoded = stream.read(MAX_FILE_BYTES + 1)
    if len(encoded) > MAX_FILE_BYTES:
        raise ValueError("Checkpoint exceeds the 128 MiB size limit")
    document = json.loads(encoded, object_pairs_hook=unique_object, parse_constant=invalid_number)
    if (not isinstance(document, dict) or set(document) != {"format", "version", "sha256", "state"}
            or document["format"] != FORMAT or type(document["version"]) is not int or document["version"] != VERSION):
        raise ValueError("Unsupported checkpoint format or schema version")
    checksum = document["sha256"]
    if not isinstance(checksum, str) or checksum != hashlib.sha256(canonical(document["state"])).hexdigest():
        raise ValueError("Checkpoint SHA-256 checksum mismatch")
    return document


def layout_descriptor(engine):
    config = engine.model.config
    names = ("model_type", "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
             "num_attention_heads", "num_key_value_heads")
    return dict(model={name: getattr(config, name) for name in names}, rank=engine.config.rank,
                scaling=float(engine.config.scaling), dtype="float16-le",
                target_submodule=engine.config.target_submodule, trigger_mode=engine.config.trigger_mode,
                adapters=[dict(layer=layer % config.num_hidden_layers, projection=projection, **layout)
                          for (layer, projection), layout in engine._adapter_layouts.items()])


def encode_payload(payload):
    return base64.b64encode(bytes(payload.contiguous().view(torch.uint8).tolist())).decode("ascii")


def ring_id(value):
    if type(value) is not int or not 0 <= value < 2**31:
        raise ValueError("Checkpoint ring IDs must be nonnegative signed 32-bit integers")
    return value


def finite_number(value):
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("Checkpoint numbers must be finite")
    return float(value)


@torch.inference_mode()
def snapshot_state(engine, selected_ring=None):
    rings = sorted(engine._ring_pages) if selected_ring is None else [ring_id(selected_ring)]
    records = []
    for ring in rings:
        if ring not in engine._ring_pages:
            raise ValueError("Checkpoint ring has no resident adapter slab")
        payload = engine._ring_pages[ring][:engine._total_adapter_numel].cpu().clone()
        versions = [engine._adapter_versions.get((ring, *key), payload[layout["offset"] + layout["numel"] - 1].item())
                    for key, layout in engine._adapter_layouts.items()]
        records.append(dict(ring_id=ring, payload=encode_payload(payload), versions=versions))
    full = selected_ring is None
    subprototypes = engine.intent_matcher.subprototype_snapshot() if full else {}
    return dict(kind="council" if full else "adapter_bundle", layout=layout_descriptor(engine), rings=records,
                prototypes=[dict(ring_id=ring, embedding=vector,
                                 embeddings=subprototypes[ring]) for ring, vector in
                            sorted(engine.intent_matcher.prototype_snapshot().items())] if full else [],
                labels=[dict(label=label, ring_id=ring,
                             seed_texts=list(engine._intent_seed_texts[label]) if label in engine._intent_seed_texts else None)
                        for label, ring in sorted(engine._intent_labels.items())] if full else [],
                routing=dict(regions=engine.config.regions, next_ring_id=engine.control_plane._next_dynamic_ring_id,
                             match_threshold=engine.intent_matcher.match_threshold,
                             min_similarity=engine.config.min_similarity, min_margin=engine.config.min_margin,
                             intent_idf={str(token): weight for token, weight in engine._intent_idf.items()}) if full else None)


@torch.inference_mode()
def validate_state(engine, state):
    if (not isinstance(state, dict) or set(state) != {"kind", "layout", "rings", "prototypes", "labels", "routing"}
            or state["kind"] not in ("council", "adapter_bundle")):
        raise ValueError("Invalid checkpoint state schema")
    if canonical(state["layout"]) != canonical(layout_descriptor(engine)):
        raise ValueError("Checkpoint model, rank, layers, scaling or adapter layout does not match this engine")
    records = state["rings"]
    if not isinstance(records, list) or not records or len(records) > 4096:
        raise ValueError("Invalid checkpoint ring list")
    payloads, versions = {}, {}
    expected_bytes = engine._total_adapter_numel * 2
    page_bytes = getattr(engine.allocator, "page_bytes", expected_bytes)
    if expected_bytes > page_bytes:
        raise ValueError("Checkpoint adapter layout exceeds slab bounds")
    for record in records:
        if not isinstance(record, dict) or set(record) != {"ring_id", "payload", "versions"}:
            raise ValueError("Invalid checkpoint ring schema")
        ring = ring_id(record["ring_id"])
        if ring in payloads:
            raise ValueError("Duplicate checkpoint ring")
        encoded, counters = record["payload"], record["versions"]
        if not isinstance(encoded, str) or len(encoded) != 4 * ((expected_bytes + 2) // 3):
            raise ValueError("Checkpoint FP16 payload size does not match the layout")
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) != expected_bytes:
            raise ValueError("Checkpoint FP16 payload shape mismatch")
        payload = torch.frombuffer(bytearray(raw), dtype=torch.float16).clone()
        if not torch.isfinite(payload).all():
            raise ValueError("Checkpoint adapter payload contains NaN or Inf")
        if not isinstance(counters, list) or len(counters) != len(engine._adapter_layouts):
            raise ValueError("Missing checkpoint adapter versions")
        for (key, layout), counter in zip(engine._adapter_layouts.items(), counters):
            counter = finite_number(counter)
            marker = torch.tensor(counter, dtype=torch.float16)
            if not marker.isfinite() or marker.item() != payload[layout["offset"] + layout["numel"] - 1].item():
                raise ValueError("Checkpoint version does not match its FP16 marker")
            versions[(ring, *key)] = counter
        payloads[ring] = payload
    if state["kind"] == "adapter_bundle":
        if len(payloads) != 1 or state["prototypes"] != [] or state["labels"] != [] or state["routing"] is not None:
            raise ValueError("An adapter bundle must contain exactly one ring and no council catalog")
        return payloads, versions
    routing = state["routing"]
    required_routing = {"regions", "next_ring_id", "match_threshold"}
    if (not isinstance(routing, dict) or not required_routing <= set(routing)
            or set(routing) - required_routing - {"min_similarity", "min_margin", "intent_idf"}
            or type(routing["regions"]) is not int or routing["regions"] != engine.config.regions
            or not set(range(engine.config.regions)) <= set(payloads)):
        raise ValueError("Checkpoint base regions do not match this engine")
    cursor = routing["next_ring_id"]
    if type(cursor) is not int or not max(payloads) < cursor <= 2**31:
        raise ValueError("Invalid checkpoint dynamic ring cursor")
    if not 0 < finite_number(routing["match_threshold"]) <= 1:
        raise ValueError("Invalid checkpoint intent match threshold")
    for name, minimum, maximum in (("min_similarity", -1., 1.), ("min_margin", 0., 2.)):
        if routing.get(name) is not None and not minimum <= finite_number(routing[name]) <= maximum:
            raise ValueError("Invalid checkpoint abstention threshold")
    weights = routing.get("intent_idf", {})
    if not isinstance(weights, dict):
        raise ValueError("Invalid checkpoint token weights")
    for token, weight in weights.items():
        if (not isinstance(token, str) or not token.isascii() or not token.isdigit()
                or str(int(token)) != token or not 0 <= int(token) < engine.model.config.vocab_size
                or not 0 < finite_number(weight) <= 100):
            raise ValueError("Invalid checkpoint token weights")
    if not isinstance(state["prototypes"], list) or not isinstance(state["labels"], list):
        raise ValueError("Invalid checkpoint intent catalog")
    prototypes, dimensions, labels = set(), set(), set()
    for prototype in state["prototypes"]:
        if not isinstance(prototype, dict) or set(prototype) not in ({"ring_id", "embedding"}, {"ring_id", "embedding", "embeddings"}):
            raise ValueError("Invalid checkpoint prototype schema")
        ring = ring_id(prototype["ring_id"])
        if ring not in payloads or ring in prototypes:
            raise ValueError("Invalid checkpoint prototype ring")
        values = prototype["embedding"]
        if not isinstance(values, list) or not values:
            raise ValueError("Invalid checkpoint prototype vector")
        vector = [finite_number(value) for value in values]
        norm = math.sqrt(sum(value * value for value in vector))
        if not math.isfinite(norm) or norm != 0 and abs(norm - 1) > 1e-6:
            raise ValueError("Checkpoint prototypes must be normalized")
        prototypes.add(ring)
        dimensions.add(len(vector))
    from core.neural_os_control import IntentMatcher
    IntentMatcher().replace_prototypes({row['ring_id']: row['embedding'] for row in state['prototypes']},
        {row['ring_id']: row.get('embeddings', [row['embedding']]) for row in state['prototypes']})
    if len(dimensions) > 1:
        raise ValueError("Checkpoint prototype dimensions disagree")
    for entry in state["labels"]:
        if not isinstance(entry, dict) or set(entry) != {"label", "ring_id", "seed_texts"}:
            raise ValueError("Invalid checkpoint label schema")
        label = entry["label"]
        if not isinstance(label, str) or not label or label in labels or ring_id(entry["ring_id"]) not in prototypes:
            raise ValueError("Invalid checkpoint intent label")
        seeds = entry["seed_texts"]
        if seeds is not None and (not isinstance(seeds, list) or not seeds or
                                  any(not isinstance(seed, str) or not seed.strip() for seed in seeds)):
            raise ValueError("Invalid checkpoint intent seed texts")
        labels.add(label)
    return payloads, versions


def preflight(engine, state, payloads):
    full = state["kind"] == "council"
    removed = set(engine._ring_pages) - set(payloads) if full else set()
    borrowed = {ring for session in engine._sessions.values() for ring in session.get("rings", set())}
    if removed & borrowed:
        raise ValueError("Checkpoint would remove a ring leased by a retained session; close that session first")
    for ring in set(payloads) & set(engine._ring_pages):
        if engine._ring_pages[ring].numel() < engine._total_adapter_numel:
            raise ValueError("Checkpoint adapter payload exceeds the live slab")
    capacity = getattr(engine.allocator, "page_count", None)
    required = len(payloads) if full else len(set(engine._ring_pages) | set(payloads))
    if capacity is not None and required > capacity:
        raise BufferError("Checkpoint rings exceed the allocator capacity")


@torch.inference_mode()
def publish_state(engine, state, payloads, versions):
    full = state["kind"] == "council"
    if full:
        for ring in sorted(set(engine._ring_pages) - set(payloads)):
            engine.evict_ring(ring)
    for ring, payload in payloads.items():
        if ring not in engine._ring_pages and engine.acquire_ring(ring) is None:
            raise BufferError("No slab available for checkpoint ring")
        # Inference and NREM publication are excluded by the engine transaction.
        # Matching CPU FP16 -> slab copies need no temporary GPU staging tensor.
        engine._ring_pages[ring][:engine._total_adapter_numel].copy_(payload)
    if engine.device.type == "cuda":
        torch.cuda.current_stream(engine.device).synchronize()
    if full:
        engine._adapter_versions.clear()
        engine.intent_matcher.replace_prototypes({row["ring_id"]: row["embedding"] for row in state["prototypes"]},
            {row["ring_id"]: row.get("embeddings", [row["embedding"]]) for row in state["prototypes"]})
        engine.intent_matcher.match_threshold = float(state["routing"]["match_threshold"])
        engine.config.min_similarity = state['routing'].get('min_similarity')
        engine.config.min_margin = state['routing'].get('min_margin')
        engine._intent_idf = {int(token): weight for token, weight in state['routing'].get('intent_idf', {}).items()}
        engine._intent_labels = {row["label"]: row["ring_id"] for row in state["labels"]}
        engine._intent_seed_texts = {row["label"]: list(row["seed_texts"]) for row in state["labels"] if row["seed_texts"] is not None}
        engine.control_plane._next_dynamic_ring_id = state["routing"]["next_ring_id"]
    engine._adapter_versions.update(versions)
    for ring in payloads:
        engine.adapter_history.drop(ring)
        engine.adapter_history.record(ring, engine.adapter_history.prepare(payloads[ring]), 'checkpoint')
        entry = engine.control_plane.slab_entry(ring)
        if entry is not None:
            engine.hot_patch_bridge.set_version(entry.page_id, max(versions[(ring, *key)] for key in engine._adapter_layouts))


def result_metadata(path, directory, document):
    reported = str(path) if directory is None else path.relative_to(Path(directory).resolve()).as_posix()
    return dict(path=reported, sha256=document["sha256"], schema_version=VERSION,
                kind=document["state"]["kind"], rings=[row["ring_id"] for row in document["state"]["rings"]])


@torch.inference_mode()
def save_engine_checkpoint(engine, path, *, ring_id=None, directory=None):
    path = checkpoint_path(path, directory)
    with engine._checkpoint_context():
        state = snapshot_state(engine, ring_id)
        validate_state(engine, state)
    checksum = write_checkpoint(path, state)
    return result_metadata(path, directory, dict(sha256=checksum, state=state))


@torch.inference_mode()
def load_engine_checkpoint(engine, path, *, directory=None):
    path = checkpoint_path(path, directory)
    document = read_checkpoint(path)
    state = document["state"]
    payloads, versions = validate_state(engine, state)
    with engine._checkpoint_context():
        preflight(engine, state, payloads)
        backup = snapshot_state(engine)
        old_payloads, old_versions = validate_state(engine, backup)
        # Reject already-queued NREM writes that refer to the superseded state.
        engine._publication_epoch += 1
        try:
            publish_state(engine, state, payloads, versions)
        except BaseException:
            engine._publication_epoch += 1
            publish_state(engine, backup, old_payloads, old_versions)
            raise
    return result_metadata(path, directory, document)
