"""Pydantic schemas and LangGraph state for the multi-agent claim & recovery engine."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

CustodyEventType = Literal[
    "SUBMITTED",
    "RECEIVED_AT_DESK",
    "CLAIM_VERIFIED",
    "HANDED_OVER",
]

TicketStatus = Literal[
    "OPEN",
    "QUARANTINED_REVIEW",
    "AWAITING_CLAIMANT_PROOF",
    "VERIFIED",
    "FAILED_VERIFICATION",
    "RECOVERED",
    "REJECTED",
]


class VaultSecrets(BaseModel):
    """Ground-truth hidden vault attributes stored strictly in PostgreSQL."""

    item_id: str
    sticker_motif: str | None = None
    card_last4: str | None = None
    lockscreen_description: str | None = None
    serial_last4: str | None = None


class ParsedClaimantAnswers(BaseModel):
    """Structured parse of a claimant's natural-language verification reply."""

    answers: dict[str, str] = Field(default_factory=dict)
    injection_detected: bool = False
    notes: str = ""


class BlindGradeResult(BaseModel):
    """Isolated tool-less grader output (never echoes ground-truth vault secrets)."""

    passed: bool
    score: float = Field(..., ge=0.0, le=1.0)
    matched_fields: list[str] = Field(default_factory=list)
    injection_detected: bool = False
    verdict_reason: str


class CustodyLedgerEntry(BaseModel):
    """Immutable append-only lifecycle event in `custody_ledger`."""

    event_id: str
    ticket_id: str
    item_id: str
    event_type: CustodyEventType
    actor_id: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ScanQRRequest(BaseModel):
    """Request payload for `POST /api/recovery/scan-qr`."""

    token: str = Field(..., min_length=10)
    staff_id: str = Field(..., min_length=1)


class ScanQRResponse(BaseModel):
    """Atomic recovery response from `POST /api/recovery/scan-qr`."""

    ticket_id: str
    item_id: str
    status: Literal["RECOVERED"]
    ledger_event: CustodyLedgerEntry


class ClaimState(TypedDict, total=False):
    """LangGraph state persisted by PostgresSaver across multi-day claims."""

    thread_id: str
    ticket_id: str
    item_id: str
    claimant_id: str
    claimant_email: str
    category: str
    intake_note: str
    redacted_summary: str
    quarantined: bool
    status: str
    matched_item_ids: list[str]
    challenge_questions: list[str]
    challenge_field_keys: list[str]
    claimant_chat_prompt: str
    claimant_reply: str
    verification_passed: bool
    verification_score: float
    injection_detected: bool
    qr_token: str
    notification_sent: bool
    error: str | None
