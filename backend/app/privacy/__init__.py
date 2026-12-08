"""100% local privacy, preprocessing, OCR, Presidio redaction, and quarantine package."""

from app.privacy.masker_storage import (
    FaceDetector,
    OpenCVHaarFaceDetector,
    VisualMaskerAndStorage,
)
from app.privacy.ocr_engine import LocalOCREngine, is_cuda_available
from app.privacy.preprocessor import OpenCVPreprocessor
from app.privacy.presidio_redactor import LocalPresidioRedactor
from app.privacy.quarantine import (
    MANDATORY_QUARANTINE_CATEGORIES,
    LocalPrivacyPipeline,
    QuarantineStateMachine,
)
from app.privacy.router import create_quarantine_router
from app.privacy.schemas import (
    FaceBox,
    OCRBox,
    PIIEntityMatch,
    QuarantineQueueItem,
    RedactionResult,
    StaffReviewAction,
)

__all__ = [
    "FaceBox",
    "FaceDetector",
    "LocalOCREngine",
    "LocalPresidioRedactor",
    "LocalPrivacyPipeline",
    "MANDATORY_QUARANTINE_CATEGORIES",
    "OCRBox",
    "OpenCVHaarFaceDetector",
    "OpenCVPreprocessor",
    "PIIEntityMatch",
    "QuarantineQueueItem",
    "QuarantineStateMachine",
    "RedactionResult",
    "StaffReviewAction",
    "VisualMaskerAndStorage",
    "create_quarantine_router",
    "is_cuda_available",
]
