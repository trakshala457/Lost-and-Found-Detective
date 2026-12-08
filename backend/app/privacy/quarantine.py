"""Quarantine state machine and end-to-end local privacy redaction orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from app.privacy.masker_storage import (
    FaceDetector,
    OpenCVHaarFaceDetector,
    VisualMaskerAndStorage,
)
from app.privacy.ocr_engine import LocalOCREngine
from app.privacy.preprocessor import OpenCVPreprocessor
from app.privacy.presidio_redactor import LocalPresidioRedactor
from app.privacy.schemas import (
    QuarantineQueueItem,
    RedactionResult,
    StaffReviewAction,
)

MANDATORY_QUARANTINE_CATEGORIES: frozenset[str] = frozenset(
    {"ID Card", "Wallet", "Financial", "Medical"}
)


@dataclass
class QuarantineRecord:
    """Internal state record for a processed item in the quarantine queue."""

    result: RedactionResult
    staff_notes: str = ""
    reviewed_by: str | None = None
    audit_log: list[str] = field(default_factory=list)


class QuarantineStateMachine:
    """Tracks QUARANTINED_REVIEW items and staff HITL approval/re-masking transitions."""

    def __init__(self, masker_storage: VisualMaskerAndStorage) -> None:
        self.masker_storage = masker_storage
        self._records: dict[str, QuarantineRecord] = {}

    def register(self, result: RedactionResult) -> RedactionResult:
        self._records[result.item_id] = QuarantineRecord(result=result)
        return result

    def list_quarantined(self) -> list[QuarantineQueueItem]:
        """Return all items currently in QUARANTINED_REVIEW (without raw vault paths)."""
        items: list[QuarantineQueueItem] = []
        for rec in self._records.values():
            if rec.result.status == "QUARANTINED_REVIEW":
                items.append(
                    QuarantineQueueItem(
                        item_id=rec.result.item_id,
                        category=rec.result.category,
                        status=rec.result.status,
                        quarantine_reasons=rec.result.quarantine_reasons,
                        redacted_text=rec.result.redacted_text,
                        mean_ocr_confidence=rec.result.mean_ocr_confidence,
                        public_preview_path=rec.result.public_preview_path,
                        masked_boxes=rec.result.masked_boxes,
                        staff_notes=rec.staff_notes,
                    )
                )
        return items

    def get_record(self, item_id: str) -> QuarantineRecord:
        if item_id not in self._records:
            raise KeyError(f"Item '{item_id}' not found in quarantine store.")
        return self._records[item_id]

    def apply_staff_action(self, item_id: str, action: StaffReviewAction) -> QuarantineQueueItem:
        """Apply staff APPROVE, REMASK, or REJECT transition."""
        rec = self.get_record(item_id)
        if action.decision == "REMASK":
            if action.extra_mask_boxes:
                self.masker_storage.remask_preview(
                    rec.result.public_preview_path,
                    extra_mask_boxes=action.extra_mask_boxes,
                )
                rec.result.masked_boxes.extend(action.extra_mask_boxes)
            rec.result.status = "QUARANTINED_REVIEW"
            rec.result.quarantined = True
        elif action.decision == "APPROVE":
            if action.extra_mask_boxes:
                self.masker_storage.remask_preview(
                    rec.result.public_preview_path,
                    extra_mask_boxes=action.extra_mask_boxes,
                )
                rec.result.masked_boxes.extend(action.extra_mask_boxes)
            rec.result.status = "APPROVED"
            rec.result.quarantined = False
        elif action.decision == "REJECT":
            rec.result.status = "REJECTED"
            rec.result.quarantined = True

        rec.reviewed_by = action.staff_id
        if action.notes:
            rec.staff_notes = action.notes
        rec.audit_log.append(f"{action.staff_id}:{action.decision}")

        return QuarantineQueueItem(
            item_id=rec.result.item_id,
            category=rec.result.category,
            status=rec.result.status,
            quarantine_reasons=rec.result.quarantine_reasons,
            redacted_text=rec.result.redacted_text,
            mean_ocr_confidence=rec.result.mean_ocr_confidence,
            public_preview_path=rec.result.public_preview_path,
            masked_boxes=rec.result.masked_boxes,
            staff_notes=rec.staff_notes,
        )


class LocalPrivacyPipeline:
    """Orchestrates preprocessing -> local OCR -> Presidio -> masking -> quarantine."""

    def __init__(
        self,
        public_preview_dir: Path | str,
        staff_vault_dir: Path | str,
        preprocessor: OpenCVPreprocessor | None = None,
        ocr_engine: LocalOCREngine | None = None,
        redactor: LocalPresidioRedactor | None = None,
        face_detector: FaceDetector | None = None,
        low_confidence_threshold: float = 0.75,
    ) -> None:
        self.preprocessor = preprocessor or OpenCVPreprocessor()
        self.ocr_engine = ocr_engine or LocalOCREngine()
        self.redactor = redactor or LocalPresidioRedactor()
        self.face_detector = face_detector or OpenCVHaarFaceDetector()
        self.masker_storage = VisualMaskerAndStorage(
            public_preview_dir=public_preview_dir,
            staff_vault_dir=staff_vault_dir,
        )
        self.quarantine = QuarantineStateMachine(self.masker_storage)
        self.low_confidence_threshold = low_confidence_threshold

    def process_submission(
        self,
        *,
        item_id: str,
        category: str,
        raw_image_bytes: bytes,
        intake_note: str = "",
    ) -> RedactionResult:
        """Run full local privacy pipeline and route sensitive/low-conf items to quarantine."""
        preprocessed_rgb, _ = self.preprocessor.preprocess(raw_image_bytes)
        ocr_boxes, mean_conf, ocr_backend = self.ocr_engine.run(preprocessed_rgb)
        detected_faces = self.face_detector.detect_faces(preprocessed_rgb)

        combined_ocr_text = " ".join(box.text for box in ocr_boxes)
        redacted_note, note_entities = self.redactor.redact_text(intake_note)
        _, ocr_entities = self.redactor.redact_text(combined_ocr_text)

        pii_boxes: list[tuple[int, int, int, int]] = []
        for box in ocr_boxes:
            if self.redactor.analyze(box.text):
                pii_boxes.append(box.bbox)

        # Also catch multi-token PII spanning adjacent OCR boxes
        if ocr_entities and not pii_boxes:
            pii_boxes.extend(box.bbox for box in ocr_boxes)

        face_bboxes = [face.bbox for face in detected_faces]
        masked_rgb = self.masker_storage.apply_masks(
            preprocessed_rgb,
            pii_boxes=pii_boxes,
            face_boxes=face_bboxes,
        )
        preview_path, vault_path = self.masker_storage.save_isolated(
            item_id=item_id,
            raw_unredacted_bytes=raw_image_bytes,
            masked_rgb=masked_rgb,
        )

        reasons: list[str] = []
        if category in MANDATORY_QUARANTINE_CATEGORIES:
            reasons.append(f"sensitive_category:{category}")
        if not ocr_boxes or mean_conf < self.low_confidence_threshold:
            reasons.append(f"low_ocr_confidence:{mean_conf:.2f}")

        quarantined = len(reasons) > 0
        status = "QUARANTINED_REVIEW" if quarantined else "READY_FOR_INDEX"

        all_entities = note_entities + ocr_entities
        result = RedactionResult(
            item_id=item_id,
            category=category,
            status=status,  # type: ignore[arg-type]
            quarantined=quarantined,
            quarantine_reasons=reasons,
            ocr_backend_used=ocr_backend,
            mean_ocr_confidence=mean_conf,
            redacted_text=redacted_note,
            detected_entities=all_entities,
            masked_boxes=pii_boxes,
            blurred_face_boxes=face_bboxes,
            public_preview_path=str(preview_path),
            staff_vault_path=str(vault_path),
        )
        return self.quarantine.register(result)
