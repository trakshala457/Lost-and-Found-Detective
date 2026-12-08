"""Pydantic schemas for the local privacy, OCR, masking, and quarantine pipeline."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

QuarantineStatus = Literal[
    "READY_FOR_INDEX",
    "QUARANTINED_REVIEW",
    "APPROVED",
    "REJECTED",
]


class OCRBox(BaseModel):
    """Single OCR word/line detection with pixel bounding box."""

    text: str
    bbox: tuple[int, int, int, int] = Field(
        ..., description="Pixel coordinates (x1, y1, x2, y2)."
    )
    confidence: float = Field(..., ge=0.0, le=1.0)


class FaceBox(BaseModel):
    """Detected face bounding box to be Gaussian-blurred."""

    bbox: tuple[int, int, int, int]
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class PIIEntityMatch(BaseModel):
    """PII entity detected by Presidio / fuzzy OCR-tolerant recognizers."""

    entity_type: str
    text: str
    start: int = Field(..., ge=0)
    end: int = Field(..., ge=0)
    score: float = Field(..., ge=0.0, le=1.0)


class RedactionResult(BaseModel):
    """Outcome of local preprocessing, OCR, PII redaction, and isolated storage."""

    item_id: str
    category: str
    status: QuarantineStatus
    quarantined: bool
    quarantine_reasons: list[str] = Field(default_factory=list)
    ocr_backend_used: str
    mean_ocr_confidence: float = Field(..., ge=0.0, le=1.0)
    redacted_text: str
    detected_entities: list[PIIEntityMatch] = Field(default_factory=list)
    masked_boxes: list[tuple[int, int, int, int]] = Field(default_factory=list)
    blurred_face_boxes: list[tuple[int, int, int, int]] = Field(default_factory=list)
    public_preview_path: str
    staff_vault_path: str


class StaffReviewAction(BaseModel):
    """Staff HITL action for inspecting, re-masking, or approving quarantined items."""

    staff_id: str = Field(..., min_length=1)
    decision: Literal["APPROVE", "REMASK", "REJECT"]
    extra_mask_boxes: list[tuple[int, int, int, int]] = Field(default_factory=list)
    notes: str = ""


class QuarantineQueueItem(BaseModel):
    """Staff-facing quarantine queue summary (never exposes raw unredacted vault paths)."""

    item_id: str
    category: str
    status: QuarantineStatus
    quarantine_reasons: list[str]
    redacted_text: str
    mean_ocr_confidence: float
    public_preview_path: str
    masked_boxes: list[tuple[int, int, int, int]]
    staff_notes: str = ""
