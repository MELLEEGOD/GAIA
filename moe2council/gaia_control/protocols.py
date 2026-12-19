"""Version 1 wire types. Context ranges are half-open token offsets."""
import json
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, PositiveInt, model_validator


def _number(value):
    # Strict float also accepts objects implementing __float__, including tensors.
    if type(value) not in (int, float):
        raise ValueError("Expected a JSON number")
    return value


Name = Annotated[str, Field(min_length=1, pattern=r"\S")]
Number = Annotated[float, BeforeValidator(_number)]
Vector = Annotated[list[Number], Field(min_length=1)]
Probability = Annotated[Number, Field(ge=0, le=1)]


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


class Wire(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False,
                              revalidate_instances="always", frozen=True)
    schema_version: Literal["1.0"]

    def to_json(self) -> str:
        validated = type(self).model_validate(self)
        return json.dumps(validated.model_dump(), allow_nan=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, payload: str):
        if type(payload) is not str:
            raise ValueError("Expected JSON text")
        return cls.model_validate(json.loads(payload, object_pairs_hook=_unique))


class Expert(BaseModel):
    model_config = Wire.model_config
    expert_id: Name
    domain: Name
    signature_vec: Vector
    rank: PositiveInt
    size_bytes: PositiveInt
    tags: list[Name]
    version: Name


class ExpertMetadata(Wire):
    experts: list[Expert] = Field(min_length=1)

    @model_validator(mode="after")
    def consistent(self):
        if len({e.expert_id for e in self.experts}) != len(self.experts):
            raise ValueError("Duplicate expert ID")
        if len({len(e.signature_vec) for e in self.experts}) != 1 or any(
                not any(e.signature_vec) for e in self.experts):
            raise ValueError("Expected nonzero signatures of equal dimension")
        return self


class HandoffManifest(Wire):
    handoff_uuid: Name
    timestamp: Number = Field(ge=0)
    user_id: Name
    source_ring_id: Name
    target_ring_id: Name
    context_window_mapping: dict[Name, list[Annotated[int, Field(ge=0)]]] = Field(min_length=1)
    parent_summary_embedding: Vector
    council_prob_vectors: dict[Name, list[Probability]] = Field(min_length=1)
    novelty_score: Probability
    backlinks: list[Name]
    expert_metadata: ExpertMetadata
    project_file_refs: list[Name]

    @model_validator(mode="after")
    def consistent(self):
        if str(UUID(self.handoff_uuid)) != self.handoff_uuid:
            raise ValueError("Use canonical UUID")
        if self.source_ring_id == self.target_ring_id:
            raise ValueError("Self handoff")
        if any(len(r) != 2 or r[1] < r[0] for r in self.context_window_mapping.values()):
            raise ValueError("Invalid window")
        if any(abs(sum(p) - 1) > 1e-6 for p in self.council_prob_vectors.values()):
            raise ValueError("Invalid distribution")
        if len(self.parent_summary_embedding) != len(self.expert_metadata.experts[0].signature_vec):
            raise ValueError("Embedding dimension mismatch")
        return self
