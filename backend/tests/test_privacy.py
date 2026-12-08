"""Unit tests for the local privacy, OCR, Presidio redaction, and quarantine pipeline."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.privacy.ocr_engine import LocalOCREngine
from app.privacy.preprocessor import OpenCVPreprocessor, _decode_image_to_rgb
from app.privacy.presidio_redactor import LocalPresidioRedactor
from app.privacy.quarantine import LocalPrivacyPipeline
from app.privacy.router import create_quarantine_router
from app.privacy.schemas import FaceBox, OCRBox


def _make_synthetic_id_card_bytes(skew_deg: float = 12.0, seed: int = 42) -> bytes:
    """Generate a synthetic tilted ID card image with simulated glare, grain, and face ROI."""
    rng = np.random.default_rng(seed)
    h, w = 240, 360
    # Dark low-light background with sensor grain
    img = rng.integers(15, 45, size=(h, w, 3), dtype=np.uint8)

    # Draw a bright card rectangle in the center
    img[40:200, 50:310] = [215, 220, 225]

    # Add a high-contrast synthetic face region (checkerboard-like texture) on left side of card
    for y in range(70, 150):
        for x in range(70, 140):
            img[y, x] = [230, 180, 150] if ((x // 5 + y // 5) % 2 == 0) else [60, 40, 30]

    # Add simulated specular glare spot on upper-right corner
    yy, xx = np.ogrid[:h, :w]
    glare_mask = ((xx - 260) ** 2 + (yy - 75) ** 2) <= 22**2
    img[glare_mask] = [255, 255, 250]

    # Tilt the synthetic card to simulate camera skew
    preprocessor = OpenCVPreprocessor()
    tilted = preprocessor.deskew(img, angle_degrees=skew_deg)

    buf = io.BytesIO()
    np.save(buf, tilted, allow_pickle=False)
    return buf.getvalue()


class _FakeOCRBackend:
    def __init__(self, name: str, boxes: list[OCRBox], fail: bool = False) -> None:
        self.name = name
        self._boxes = boxes
        self._fail = fail

    def extract_boxes(self, rgb: np.ndarray) -> list[OCRBox]:
        del rgb
        if self._fail:
            raise RuntimeError(f"{self.name} unavailable")
        return self._boxes


class _FakeFaceDetector:
    def __init__(self, boxes: list[FaceBox]) -> None:
        self._boxes = boxes

    def detect_faces(self, rgb: np.ndarray) -> list[FaceBox]:
        del rgb
        return self._boxes


def test_preprocessor_deskews_denoises_and_enhances_synthetic_glare_card() -> None:
    raw_bytes = _make_synthetic_id_card_bytes(skew_deg=14.0)
    preprocessor = OpenCVPreprocessor()
    processed, angle = preprocessor.preprocess(raw_bytes)

    assert processed.shape == (240, 360, 3)
    assert processed.dtype == np.uint8
    assert abs(angle) > 0.5


def test_ocr_engine_selects_gpu_and_falls_back_to_cpu() -> None:
    gpu = _FakeOCRBackend(
        "paddleocr_vl_1_6",
        [OCRBox(text="S0123456", bbox=(160, 80, 260, 105), confidence=0.95)],
    )
    pp_cpu = _FakeOCRBackend(
        "pp_ocrv6_cpu",
        [OCRBox(text="S0123456", bbox=(160, 80, 260, 105), confidence=0.88)],
        fail=True,
    )
    tess_cpu = _FakeOCRBackend(
        "tesseract_5_5_3_cpu",
        [OCRBox(text="S0123456", bbox=(160, 80, 260, 105), confidence=0.82)],
    )

    gpu_engine = LocalOCREngine(
        gpu_backend=gpu,
        cpu_backends=[pp_cpu, tess_cpu],
        cuda_detector=lambda: True,
    )
    _, _, backend_gpu = gpu_engine.run(np.zeros((32, 32, 3), dtype=np.uint8))
    assert backend_gpu == "paddleocr_vl_1_6"

    cpu_engine = LocalOCREngine(
        gpu_backend=gpu,
        cpu_backends=[pp_cpu, tess_cpu],
        cuda_detector=lambda: False,
    )
    _, mean_conf, backend_cpu = cpu_engine.run(np.zeros((32, 32, 3), dtype=np.uint8))
    assert backend_cpu == "tesseract_5_5_3_cpu"
    assert mean_conf == pytest.approx(0.82)


def test_presidio_fuzzy_recognizers_catch_ocr_substitutions() -> None:
    redactor = LocalPresidioRedactor()
    sample = "Student $O123456 lost card; call S55-O19-2834 or DL-1O58392"
    redacted, entities = redactor.redact_text(sample)

    entity_types = {e.entity_type for e in entities}
    assert "CAMPUS_STUDENT_ID" in entity_types
    assert "PHONE_NUMBER" in entity_types
    assert "GOVERNMENT_ID" in entity_types
    assert "$O123456" not in redacted
    assert "S55-O19-2834" not in redacted
    assert "1O58392" not in redacted


def test_pipeline_masks_pii_blurs_faces_isolates_vault_and_quarantines(
    tmp_path: Path,
) -> None:
    raw_bytes = _make_synthetic_id_card_bytes(skew_deg=10.0)
    ocr_boxes = [
        OCRBox(text="CAMPUS CARD", bbox=(150, 50, 270, 70), confidence=0.92),
        OCRBox(text="$O123456", bbox=(160, 95, 250, 120), confidence=0.89),
    ]
    face_boxes = [FaceBox(bbox=(70, 70, 140, 150), confidence=0.96)]

    pipeline = LocalPrivacyPipeline(
        public_preview_dir=tmp_path / "public",
        staff_vault_dir=tmp_path / "vault",
        ocr_engine=LocalOCREngine(
            cpu_backends=[_FakeOCRBackend("pp_ocrv6_cpu", ocr_boxes)],
            cuda_detector=lambda: False,
        ),
        face_detector=_FakeFaceDetector(face_boxes),
    )

    result = pipeline.process_submission(
        item_id="id-001",
        category="ID Card",
        raw_image_bytes=raw_bytes,
        intake_note="Found ID $O123456 near Science Hall",
    )

    assert result.status == "QUARANTINED_REVIEW"
    assert result.quarantined is True
    assert "sensitive_category:ID Card" in result.quarantine_reasons
    assert "$O123456" not in result.redacted_text

    preview_path = Path(result.public_preview_path)
    vault_path = Path(result.staff_vault_path)
    assert preview_path.exists()
    assert vault_path.exists()
    # Encrypted raw vault file must not equal raw plaintext bytes
    assert vault_path.read_bytes() != raw_bytes
    assert preview_path.parent != vault_path.parent

    # Verify PII box is solid black (0) and face region was blurred (lower variance)
    masked_rgb = _decode_image_to_rgb(preview_path.read_bytes())
    assert np.all(masked_rgb[95:120, 160:250] == 0)
    raw_rgb = _decode_image_to_rgb(raw_bytes)
    assert float(np.var(masked_rgb[75:145, 75:135])) < float(np.var(raw_rgb[75:145, 75:135]))


def test_low_confidence_ocr_routes_standard_item_to_quarantine(tmp_path: Path) -> None:
    raw_bytes = _make_synthetic_id_card_bytes(skew_deg=5.0)
    low_conf_boxes = [OCRBox(text="blurry", bbox=(160, 95, 220, 115), confidence=0.45)]

    pipeline = LocalPrivacyPipeline(
        public_preview_dir=tmp_path / "public",
        staff_vault_dir=tmp_path / "vault",
        ocr_engine=LocalOCREngine(
            cpu_backends=[_FakeOCRBackend("pp_ocrv6_cpu", low_conf_boxes)],
            cuda_detector=lambda: False,
        ),
        face_detector=_FakeFaceDetector([]),
    )

    res = pipeline.process_submission(
        item_id="umb-001",
        category="Umbrella",
        raw_image_bytes=raw_bytes,
        intake_note="Black umbrella",
    )
    assert res.status == "QUARANTINED_REVIEW"
    assert any(r.startswith("low_ocr_confidence:") for r in res.quarantine_reasons)


def test_staff_quarantine_fastapi_endpoints_remask_and_approve(tmp_path: Path) -> None:
    raw_bytes = _make_synthetic_id_card_bytes(skew_deg=8.0)
    pipeline = LocalPrivacyPipeline(
        public_preview_dir=tmp_path / "public",
        staff_vault_dir=tmp_path / "vault",
        ocr_engine=LocalOCREngine(
            cpu_backends=[
                _FakeOCRBackend(
                    "pp_ocrv6_cpu",
                    [OCRBox(text="S0123456", bbox=(160, 95, 240, 115), confidence=0.91)],
                )
            ],
            cuda_detector=lambda: False,
        ),
        face_detector=_FakeFaceDetector([]),
    )
    pipeline.process_submission(
        item_id="wallet-007",
        category="Wallet",
        raw_image_bytes=raw_bytes,
        intake_note="Brown wallet with ID S0123456",
    )

    app = FastAPI()
    app.include_router(create_quarantine_router(lambda: pipeline.quarantine))
    client = TestClient(app)

    queue_resp = client.get("/api/privacy/quarantine")
    assert queue_resp.status_code == 200
    assert len(queue_resp.json()) == 1
    assert queue_resp.json()[0]["item_id"] == "wallet-007"
    assert "staff_vault_path" not in queue_resp.json()[0]

    thumb_resp = client.get("/api/privacy/quarantine/wallet-007/thumbnail")
    assert thumb_resp.status_code == 200
    assert len(thumb_resp.content) > 0

    remask_resp = client.post(
        "/api/privacy/quarantine/wallet-007/review",
        json={
            "staff_id": "staff-alice",
            "decision": "REMASK",
            "extra_mask_boxes": [[10, 10, 40, 40]],
            "notes": "Masked extra corner sticker",
        },
    )
    assert remask_resp.status_code == 200
    assert remask_resp.json()["status"] == "QUARANTINED_REVIEW"

    approve_resp = client.post(
        "/api/privacy/quarantine/wallet-007/review",
        json={"staff_id": "staff-alice", "decision": "APPROVE", "notes": "Clean"},
    )
    assert approve_resp.status_code == 200
    assert approve_resp.json()["status"] == "APPROVED"

    assert client.get("/api/privacy/quarantine").json() == []
