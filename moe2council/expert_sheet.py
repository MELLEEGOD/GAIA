"""Checksummed, aligned FP16 residual FFN cells in an expert/layer host sheet.

All offsets are bytes. A cell contains gate/up/down matrices and a router vector;
the production expert-major layout permits one DMA for a whole expert column.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
import sys

import torch

from core.atomic_io import atomic_write_chunks


MAGIC = b"GAIASHT1"
PREFIX = struct.Struct("<8sI32s")
MAX_HEADER = 1024 * 1024
MAX_PAYLOAD = 8 * 1024**3


def is_expert_sheet(path):
    if path is None:
        return False
    with Path(path).open("rb") as stream:
        return stream.read(len(MAGIC)) == MAGIC


def aligned(size):
    return (size + 63) // 64 * 64


@dataclass(frozen=True)
class SheetSpec:
    experts: int
    hidden_size: int
    intermediate_size: int = 256
    layers: int = 28
    layout: str = "expert_major"

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in
               (self.experts, self.hidden_size, self.intermediate_size, self.layers)):
            raise ValueError("Sheet dimensions must be positive integers")
        if self.layout not in ("expert_major", "layer_major"):
            raise ValueError("Unsupported sheet layout")
        if self.payload_bytes > MAX_PAYLOAD:
            raise ValueError("Sheet exceeds the 8 GiB payload limit")

    @property
    def shapes(self):
        h, w = self.hidden_size, self.intermediate_size
        return dict(gate_proj=(w, h), up_proj=(w, h), down_proj=(h, w), router=(h,))

    @property
    def cell_bytes(self):
        return aligned(2 * (3 * self.hidden_size * self.intermediate_size + self.hidden_size))

    @property
    def payload_bytes(self):
        return self.experts * self.layers * self.cell_bytes

    def offset(self, expert, layer):
        if (type(expert) is not int or not 0 <= expert < self.experts
                or type(layer) is not int or not 0 <= layer < self.layers):
            raise ValueError("Cell index outside sheet")
        index = expert * self.layers + layer if self.layout == "expert_major" else layer * self.experts + expert
        return index * self.cell_bytes


@dataclass(frozen=True)
class SheetSlicePlan:
    """Immutable source byte spans: (source offset, destination offset, length)."""

    selection: tuple[int, ...]
    spans: tuple[tuple[int, int, int], ...]
    spec: SheetSpec

    @classmethod
    def column(cls, spec, expert):
        return cls.stitched(spec, (expert,) * spec.layers)

    @classmethod
    def stitched(cls, spec, selection):
        selection = tuple(selection)
        if len(selection) != spec.layers:
            raise ValueError("Select exactly one expert per layer")
        spans = []
        for layer, expert in enumerate(selection):
            source, dest, size = spec.offset(expert, layer), layer * spec.cell_bytes, spec.cell_bytes
            if spans and spans[-1][0] + spans[-1][2] == source and spans[-1][1] + spans[-1][2] == dest:
                old_source, old_dest, old_size = spans.pop()
                spans.append((old_source, old_dest, old_size + size))
            else:
                spans.append((source, dest, size))
        return cls(selection, tuple(spans), spec)


class ExpertSheet:
    def __init__(self, spec, *, pin_memory=None):
        if sys.byteorder != "little":
            raise ValueError("Sheet FP16 storage requires a little-endian host")
        self.spec = spec
        pinned = torch.cuda.is_available() if pin_memory is None else pin_memory
        # Keep a version counter even when the caller constructs under inference.
        with torch.inference_mode(False):
            self.storage = torch.zeros(spec.payload_bytes, dtype=torch.uint8, device="cpu", pin_memory=pinned)

    def cell(self, expert, layer):
        offset = self.spec.offset(expert, layer)
        # dtype reinterpretation inside inference mode would detach versioning.
        with torch.inference_mode(False):
            return self.views(self.storage[offset:offset + self.spec.cell_bytes], self.spec)

    @staticmethod
    def views(cell, spec):
        values, offset = {}, 0
        for name, shape in spec.shapes.items():
            count = 1
            for dimension in shape:
                count *= dimension
            values[name] = cell[offset:offset + count * 2].view(torch.float16).view(shape)
            offset += count * 2
        return values

    def initialize(self, seed=0):
        generator = torch.Generator().manual_seed(seed)
        for expert in range(self.spec.experts):
            for layer in range(self.spec.layers):
                cell = self.cell(expert, layer)
                for name in ("gate_proj", "up_proj"):
                    cell[name].normal_(std=self.spec.hidden_size ** -.5, generator=generator)
                cell["down_proj"].zero_()
                cell["router"].zero_()
        return self

    def validate_finite(self):
        for chunk in self.storage.split(64 * 1024**2):
            if not chunk.view(torch.float16).isfinite().all():
                raise ValueError("Sheet cells must contain finite FP16 values")

    def save(self, path):
        payload = memoryview(self.storage.numpy())
        header = dict(version=1, dtype="float16-le", **vars(self.spec),
                      cell_bytes=self.spec.cell_bytes, payload_bytes=len(payload),
                      sha256=hashlib.sha256(payload).hexdigest())
        encoded = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
        prefix = PREFIX.pack(MAGIC, len(encoded), hashlib.sha256(encoded).digest())
        padding = b"\0" * (aligned(len(prefix) + len(encoded)) - len(prefix) - len(encoded))
        atomic_write_chunks(path, (prefix, encoded, padding, payload))

    @classmethod
    def load(cls, path, *, pin_memory=None):
        with Path(path).open("rb") as stream:
            prefix = stream.read(PREFIX.size)
            if len(prefix) != PREFIX.size:
                raise ValueError("Truncated sheet prefix")
            magic, length, digest = PREFIX.unpack(prefix)
            if magic != MAGIC or not 1 <= length <= MAX_HEADER:
                raise ValueError("Unsupported sheet prefix")
            encoded = stream.read(length)
            if hashlib.sha256(encoded).digest() != digest:
                raise ValueError("Sheet header checksum mismatch")
            header = json.loads(encoded)
            expected = {"version", "dtype", "experts", "hidden_size", "intermediate_size", "layers",
                        "layout", "cell_bytes", "payload_bytes", "sha256"}
            if not isinstance(header, dict) or set(header) != expected or header["version"] != 1 or header["dtype"] != "float16-le":
                raise ValueError("Unsupported sheet header")
            spec = SheetSpec(**{name: header[name] for name in SheetSpec.__dataclass_fields__})
            if header["cell_bytes"] != spec.cell_bytes or header["payload_bytes"] != spec.payload_bytes:
                raise ValueError("Inconsistent sheet strides or size")
            offset = aligned(PREFIX.size + length)
            if stream.read(offset - PREFIX.size - length) != b"\0" * (offset - PREFIX.size - length):
                raise ValueError("Corrupt sheet alignment padding")
            stream.seek(0, 2)
            if stream.tell() != offset + spec.payload_bytes:
                raise ValueError("Truncated sheet or trailing bytes")
            stream.seek(offset)
            sheet = cls(spec, pin_memory=pin_memory)
            target = memoryview(sheet.storage.numpy())
            if stream.readinto(target) != len(target) or hashlib.sha256(target).hexdigest() != header["sha256"]:
                raise ValueError("Sheet payload checksum mismatch")
            sheet.validate_finite()
        return sheet
