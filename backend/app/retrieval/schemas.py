"""Pydantic schemas and domain constants for multimodal retrieval."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

QUARANTINE_CATEGORIES: frozenset[str] = frozenset(
    {"ID Card", "Wallet", "Financial", "Medical"}
)

ItemStatus = Literal["OPEN", "QUARANTINED_REVIEW", "CLAIMED", "ARCHIVED"]
SearchStatus = Literal[
    "MATCHES_FOUND",
    "NEEDS_ATTRIBUTE_DIFFERENTIATION",
    "NO_MATCHES",
]


def to_utc_timestamp(value: datetime | float | int) -> float:
    """Normalize a datetime or numeric epoch value to UTC seconds."""
    if isinstance(value, (int, float)):
        return float(value)
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC).timestamp()
    return value.astimezone(UTC).timestamp()


class GeoPoint(BaseModel):
    """Geographic coordinates in WGS84 decimal degrees."""

    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)


class ExtractedAttributes(BaseModel):
    """Structured item attributes extracted by the local Ollama VLM."""

    category: str = Field(..., min_length=1)
    color: str = Field(..., min_length=1)
    brand: str | None = Field(default=None)
    distinguishing_marks: list[str] = Field(default_factory=list)
    ocr_text_hints: list[str] = Field(default_factory=list)


class CutoutResult(BaseModel):
    """Result of isolating the primary lost/found object from background clutter."""

    image_bytes: bytes
    backend_used: Literal["groundingdino_sam2", "rembg_cpu"]
    bbox: tuple[int, int, int, int] | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class IngestionRecord(BaseModel):
    """Normalized found-item record ready for Qdrant hybrid indexing."""

    item_id: str = Field(..., min_length=1)
    campus_id: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    status: ItemStatus = "OPEN"
    event_timestamp_utc: float
    geo_point: GeoPoint
    building_id: str = Field(..., min_length=1)
    is_pii_redacted: bool = True
    description: str = Field(..., min_length=1)
    attributes: ExtractedAttributes

    @field_validator("event_timestamp_utc", mode="before")
    @classmethod
    def _normalize_ts(cls, v: datetime | float | int) -> float:
        return to_utc_timestamp(v)


class SearchRequest(BaseModel):
    """Claimant search request for the three-stage Qdrant retrieval pipeline."""

    query_text: str = Field(..., min_length=1)
    image_bytes: bytes | None = None
    category: str = Field(..., min_length=1)
    campus_id: str = Field(..., min_length=1)
    lost_timestamp_utc: float
    geo_point: GeoPoint
    geofence_radius_meters: float = Field(default=2000.0, gt=0.0)
    limit: int = Field(default=15, ge=1, le=50)

    @field_validator("lost_timestamp_utc", mode="before")
    @classmethod
    def _normalize_lost_ts(cls, v: datetime | float | int) -> float:
        return to_utc_timestamp(v)


class SearchCandidate(BaseModel):
    """A ranked candidate item returned after Stage 3 VLM + Haversine reranking."""

    item_id: str
    score: float
    rrf_score: float
    vlm_score: float
    geo_boost: float
    distance_meters: float
    payload: dict[str, Any]


class SearchResponse(BaseModel):
    """Final response from the three-stage search pipeline."""

    status: SearchStatus
    candidates: list[SearchCandidate] = Field(default_factory=list)
    tie_group_ids: list[str] = Field(default_factory=list)
    differentiation_prompt: str | None = None
