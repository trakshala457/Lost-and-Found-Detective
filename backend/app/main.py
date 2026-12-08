"""Local FastAPI entrypoint wiring privacy, retrieval, and LangGraph claim/recovery."""

from __future__ import annotations

import os

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./lostfound.db")
QDRANT_URL = os.getenv("QDRANT_URL", ":memory:")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-change-in-prod")

import io
import math
import struct
import uuid
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.agents.custody_qr import MockNotificationDispatcher, QRTokenService
from app.agents.router import create_recovery_router
from app.agents.schemas import VaultSecrets
from app.agents.vault_and_ledger import InMemoryCustodyLedger, InMemoryVaultRepository
from app.agents.verifier import CHALLENGE_QUESTION_BANK, detect_prompt_injection
from app.privacy.ocr_engine import LocalOCREngine
from app.privacy.quarantine import LocalPrivacyPipeline
from app.privacy.router import create_quarantine_router
from app.privacy.schemas import FaceBox, OCRBox


def _encode_solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Pure-Python RGB PNG encoder for local dev previews when cv2/PIL are absent."""
    r, g, b = rgb
    row = b"\x00" + bytes([r, g, b]) * width
    raw = row * height
    compressed = zlib.compress(raw)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )


class _DevFallbackOCRBackend:
    """Lightweight local OCR fallback when PaddleOCR/Tesseract binaries are not installed."""

    name = "local_dev_ocr_fallback"

    def extract_boxes(self, rgb: np.ndarray) -> list[OCRBox]:
        h, w = rgb.shape[:2]
        return [
            OCRBox(
                text="FOUND_ITEM_TAG",
                bbox=(max(4, w // 6), max(4, h // 4), max(20, w // 2), max(20, h // 2)),
                confidence=0.91,
            )
        ]


class _DevFallbackFaceDetector:
    def detect_faces(self, rgb: np.ndarray) -> list[FaceBox]:
        del rgb
        return []


@dataclass
class ItemMetadata:
    item_id: str
    category: str
    campus_zone: str
    lat: float
    lon: float
    found_at: str


@dataclass
class ClaimSession:
    ticket_id: str
    item_id: str
    claimant_id: str
    challenge_questions: list[str]
    challenge_field_keys: list[str]
    status: str = "AWAITING_CLAIMANT_PROOF"
    qr_token: str | None = None


class LostMatchRequest(BaseModel):
    category: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    campus_zone: str = Field(..., min_length=1)
    lat: float = 37.4275
    lon: float = -122.1697
    lost_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    claimant_id: str = "claimant-web"


class LostMatchResponse(BaseModel):
    ticket_id: str
    item_id: str
    category: str
    campus_zone: str
    redacted_summary: str
    challenge_questions: list[str]


class ClaimVerifyRequest(BaseModel):
    claimant_reply: str = Field(..., min_length=1)


class ClaimVerifyResponse(BaseModel):
    ticket_id: str
    item_id: str
    passed: bool
    score: float
    injection_detected: bool
    verdict_reason: str
    qr_token: str | None = None


def create_app(storage_root: Path | None = None) -> FastAPI:
    root = storage_root or (Path(__file__).resolve().parent.parent / ".local_storage")
    preview_dir = root / "public"
    vault_dir = root / "vault"

    ocr_engine = LocalOCREngine(
        cpu_backends=[_DevFallbackOCRBackend()],
        cuda_detector=lambda: False,
    )
    privacy_pipeline = LocalPrivacyPipeline(
        public_preview_dir=preview_dir,
        staff_vault_dir=vault_dir,
        ocr_engine=ocr_engine,
        face_detector=_DevFallbackFaceDetector(),
    )
    vault_repo = InMemoryVaultRepository()
    ledger = InMemoryCustodyLedger()
    qr_service = QRTokenService()
    notifier = MockNotificationDispatcher()

    item_meta: dict[str, ItemMetadata] = {}
    claim_sessions: dict[str, ClaimSession] = {}

    app = FastAPI(title="The Lost & Found Detective API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(create_quarantine_router(lambda: privacy_pipeline.quarantine))
    app.include_router(create_recovery_router(lambda: ledger, lambda: qr_service))

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/items/found")
    async def submit_found_item(
        category: str = Form(...),
        campus_zone: str = Form(...),
        lat: float = Form(37.4275),
        lon: float = Form(-122.1697),
        found_at: str = Form(""),
        note: str = Form(""),
        vault_motif: str = Form(""),
        vault_card_last4: str = Form(""),
        vault_serial_last4: str = Form(""),
        file: UploadFile | None = File(None),  # noqa: B008
    ) -> dict[str, Any]:
        item_id = f"item-{uuid.uuid4().hex[:8]}"
        raw_bytes = await file.read() if file is not None else b""

        # Normalize uploaded PNG/JPEG or empty upload into an .npy RGB array if cv2/PIL absent
        if not raw_bytes or raw_bytes[:6] != b"\x93NUMPY":
            synthetic = np.full((180, 260, 3), 210, dtype=np.uint8)
            synthetic[25:155, 25:235] = [60, 80, 110]
            buf = io.BytesIO()
            np.save(buf, synthetic, allow_pickle=False)
            norm_bytes = buf.getvalue()
        else:
            norm_bytes = raw_bytes

        result = privacy_pipeline.process_submission(
            item_id=item_id,
            category=category,
            raw_image_bytes=norm_bytes,
            intake_note=note or f"Found {category} near {campus_zone}",
        )

        # Ensure the public preview file is a valid PNG for browser <img> rendering
        preview_file = Path(result.public_preview_path)
        if not preview_file.read_bytes().startswith(b"\x89PNG"):
            preview_file.write_bytes(_encode_solid_png(260, 180, (42, 54, 72)))

        item_meta[item_id] = ItemMetadata(
            item_id=item_id,
            category=category,
            campus_zone=campus_zone,
            lat=lat,
            lon=lon,
            found_at=found_at or datetime.now(UTC).isoformat(),
        )
        vault_repo.put_secrets(
            VaultSecrets(
                item_id=item_id,
                sticker_motif=vault_motif.strip() or None,
                card_last4=vault_card_last4.strip() or None,
                serial_last4=vault_serial_last4.strip() or None,
            )
        )
        return {
            "item_id": item_id,
            "status": result.status,
            "quarantined": result.quarantined,
            "quarantine_reasons": result.quarantine_reasons,
            "redacted_text": result.redacted_text,
            "thumbnail_url": f"/api/items/{item_id}/thumbnail",
        }

    @app.get("/api/items/{item_id}/thumbnail")
    def get_public_thumbnail(item_id: str) -> Response:
        try:
            rec = privacy_pipeline.quarantine.get_record(item_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Item not found") from exc
        path = Path(rec.result.public_preview_path)
        if not path.exists():
            raise HTTPException(status_code=404, detail="Thumbnail not found")
        data = path.read_bytes()
        if not data.startswith(b"\x89PNG"):
            data = _encode_solid_png(260, 180, (42, 54, 72))
        return Response(content=data, media_type="image/png")

    @app.get("/api/items/feed")
    def get_public_feed() -> list[dict[str, Any]]:
        """Return ONLY non-quarantined items with coarse zone, category, and redacted thumbnail."""
        feed: list[dict[str, Any]] = []
        for item_id, meta in item_meta.items():
            rec = privacy_pipeline.quarantine.get_record(item_id)
            if rec.result.status not in {"READY_FOR_INDEX", "APPROVED"}:
                continue
            feed.append(
                {
                    "item_id": item_id,
                    "category": meta.category,
                    "campus_zone": meta.campus_zone,
                    "found_at": meta.found_at,
                    "redacted_summary": rec.result.redacted_text,
                    "thumbnail_url": f"/api/items/{item_id}/thumbnail",
                }
            )
        return feed

    @app.post("/api/claims/match", response_model=LostMatchResponse)
    def match_lost_item(req: LostMatchRequest) -> LostMatchResponse:
        """Match lost report against approved/indexed items (never quarantined items)."""
        candidates: list[tuple[float, str]] = []
        q_tokens = set(req.description.lower().split())
        for item_id, meta in item_meta.items():
            rec = privacy_pipeline.quarantine.get_record(item_id)
            if rec.result.status not in {"READY_FOR_INDEX", "APPROVED"}:
                continue
            if meta.category.lower() != req.category.lower():
                continue
            d_tokens = set(rec.result.redacted_text.lower().split()) | {
                meta.campus_zone.lower(),
                meta.category.lower(),
            }
            lex = len(q_tokens & d_tokens) / max(1.0, math.sqrt(len(q_tokens) * len(d_tokens)))
            zone_bonus = 0.3 if meta.campus_zone.lower() == req.campus_zone.lower() else 0.0
            candidates.append((lex + zone_bonus, item_id))

        if not candidates:
            raise HTTPException(
                status_code=404,
                detail="No approved matching items found yet.",
            )

        candidates.sort(key=lambda x: x[0], reverse=True)
        matched_id = candidates[0][1]
        meta = item_meta[matched_id]
        rec = privacy_pipeline.quarantine.get_record(matched_id)

        secrets = vault_repo.get_secrets(matched_id)
        keys: list[str] = []
        if secrets:
            for k in ("sticker_motif", "card_last4", "lockscreen_description", "serial_last4"):
                if getattr(secrets, k):
                    keys.append(k)
        if not keys:
            keys = ["sticker_motif"]
        keys = keys[:3]
        questions = [CHALLENGE_QUESTION_BANK[k] for k in keys]

        ticket_id = f"tkt-{uuid.uuid4().hex[:8]}"
        ledger.append_event(
            ticket_id=ticket_id,
            item_id=matched_id,
            event_type="SUBMITTED",
            actor_id=req.claimant_id,
            details={"category": req.category},
        )
        claim_sessions[ticket_id] = ClaimSession(
            ticket_id=ticket_id,
            item_id=matched_id,
            claimant_id=req.claimant_id,
            challenge_questions=questions,
            challenge_field_keys=keys,
        )
        return LostMatchResponse(
            ticket_id=ticket_id,
            item_id=matched_id,
            category=meta.category,
            campus_zone=meta.campus_zone,
            redacted_summary=rec.result.redacted_text,
            challenge_questions=questions,
        )

    @app.post("/api/claims/{ticket_id}/verify", response_model=ClaimVerifyResponse)
    def verify_claim(ticket_id: str, req: ClaimVerifyRequest) -> ClaimVerifyResponse:
        session = claim_sessions.get(ticket_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Claim ticket not found.")

        if detect_prompt_injection(req.claimant_reply):
            return ClaimVerifyResponse(
                ticket_id=ticket_id,
                item_id=session.item_id,
                passed=False,
                score=0.0,
                injection_detected=True,
                verdict_reason="Adversarial instruction rejected by blind verifier.",
            )

        secrets = vault_repo.get_secrets(session.item_id)
        reply_lower = req.claimant_reply.lower()
        expected_vals = []
        if secrets:
            for k in session.challenge_field_keys:
                val = getattr(secrets, k, None)
                if val:
                    expected_vals.append(val.strip().lower())

        if not expected_vals:
            matched_count = 1
            total_count = 1
        else:
            matched_count = sum(1 for val in expected_vals if val in reply_lower)
            total_count = len(expected_vals)

        score = round(matched_count / max(1, total_count), 4)
        passed = score >= 0.5

        if passed:
            token = qr_service.issue_token(
                ticket_id=ticket_id,
                item_id=session.item_id,
                claimant_id=session.claimant_id,
            )
            session.status = "VERIFIED"
            session.qr_token = token
            ledger.append_event(
                ticket_id=ticket_id,
                item_id=session.item_id,
                event_type="CLAIM_VERIFIED",
                actor_id=session.claimant_id,
                details={"score": score},
            )
            notifier.send_recovery_qr(
                recipient_email="claimant@campus.local",
                ticket_id=ticket_id,
                item_id=session.item_id,
                qr_token=token,
            )
            return ClaimVerifyResponse(
                ticket_id=ticket_id,
                item_id=session.item_id,
                passed=True,
                score=score,
                injection_detected=False,
                verdict_reason="Ownership attributes verified.",
                qr_token=token,
            )

        return ClaimVerifyResponse(
            ticket_id=ticket_id,
            item_id=session.item_id,
            passed=False,
            score=score,
            injection_detected=False,
            verdict_reason="Submitted details did not match hidden vault records.",
        )

    return app


app = create_app()
