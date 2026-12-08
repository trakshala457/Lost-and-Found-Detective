"""Local OCR engine: PaddleOCR-VL-1.6 with automatic CPU fallback to PP-OCRv6 / Tesseract."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from app.privacy.schemas import OCRBox


def is_cuda_available() -> bool:
    """Detect whether a local CUDA GPU is available for PaddleOCR-VL-1.6."""
    try:
        import torch

        if torch.cuda.is_available():
            return True
    except ImportError:
        pass
    try:
        import paddle

        return bool(paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0)
    except ImportError:
        return False


class OCRBackend(Protocol):
    """Protocol for local OCR backends returning word boxes and confidences."""

    name: str

    def extract_boxes(self, rgb: np.ndarray) -> list[OCRBox]:
        """Run local OCR on an RGB image array."""


class PaddleOCRVLBackend:
    """GPU-accelerated PaddleOCR-VL-1.6 backend."""

    name = "paddleocr_vl_1_6"

    def extract_boxes(self, rgb: np.ndarray) -> list[OCRBox]:
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise RuntimeError("paddleocr is not installed.") from exc

        ocr = PaddleOCR(use_angle_cls=True, lang="en", use_gpu=True, show_log=False)
        raw = ocr.ocr(rgb, cls=True) or []
        boxes: list[OCRBox] = []
        for page in raw:
            for item in page or []:
                pts, (text, conf) = item
                xs = [int(p[0]) for p in pts]
                ys = [int(p[1]) for p in pts]
                boxes.append(
                    OCRBox(
                        text=str(text),
                        bbox=(min(xs), min(ys), max(xs), max(ys)),
                        confidence=float(max(0.0, min(1.0, conf))),
                    )
                )
        return boxes


class PPOCRv6CPUBackend:
    """CPU fallback using PP-OCRv6."""

    name = "pp_ocrv6_cpu"

    def extract_boxes(self, rgb: np.ndarray) -> list[OCRBox]:
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise RuntimeError("paddleocr is not installed.") from exc

        ocr = PaddleOCR(
            use_angle_cls=True,
            lang="en",
            use_gpu=False,
            ocr_version="PP-OCRv6",
            show_log=False,
        )
        raw = ocr.ocr(rgb, cls=True) or []
        boxes: list[OCRBox] = []
        for page in raw:
            for item in page or []:
                pts, (text, conf) = item
                xs = [int(p[0]) for p in pts]
                ys = [int(p[1]) for p in pts]
                boxes.append(
                    OCRBox(
                        text=str(text),
                        bbox=(min(xs), min(ys), max(xs), max(ys)),
                        confidence=float(max(0.0, min(1.0, conf))),
                    )
                )
        return boxes


class TesseractCPUBackend:
    """CPU fallback using local Tesseract 5.5.3."""

    name = "tesseract_5_5_3_cpu"

    def extract_boxes(self, rgb: np.ndarray) -> list[OCRBox]:
        try:
            import pytesseract
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("pytesseract / Pillow not installed.") from exc

        data = pytesseract.image_to_data(
            Image.fromarray(rgb),
            output_type=pytesseract.Output.DICT,
        )
        boxes: list[OCRBox] = []
        for idx, text in enumerate(data.get("text", [])):
            cleaned = str(text).strip()
            if not cleaned:
                continue
            conf_raw = float(data["conf"][idx])
            conf = max(0.0, min(1.0, conf_raw / 100.0)) if conf_raw >= 0 else 0.0
            x = int(data["left"][idx])
            y = int(data["top"][idx])
            w = int(data["width"][idx])
            h = int(data["height"][idx])
            boxes.append(OCRBox(text=cleaned, bbox=(x, y, x + w, y + h), confidence=conf))
        return boxes


class LocalOCREngine:
    """Selects PaddleOCR-VL-1.6 on CUDA, falling back to PP-OCRv6 or Tesseract on CPU."""

    def __init__(
        self,
        gpu_backend: OCRBackend | None = None,
        cpu_backends: list[OCRBackend] | None = None,
        cuda_detector: callable | None = None,
    ) -> None:
        self.gpu_backend = gpu_backend or PaddleOCRVLBackend()
        self.cpu_backends = cpu_backends or [PPOCRv6CPUBackend(), TesseractCPUBackend()]
        self._cuda_detector = cuda_detector or is_cuda_available

    def run(self, rgb: np.ndarray) -> tuple[list[OCRBox], float, str]:
        """Extract OCR boxes, mean confidence, and backend identifier."""
        candidates: list[OCRBackend] = (
            [self.gpu_backend, *self.cpu_backends]
            if self._cuda_detector()
            else list(self.cpu_backends)
        )
        last_exc: Exception | None = None
        for backend in candidates:
            try:
                boxes = backend.extract_boxes(rgb)
                mean_conf = (
                    sum(b.confidence for b in boxes) / len(boxes) if boxes else 0.0
                )
                return boxes, round(mean_conf, 4), backend.name
            except RuntimeError as exc:
                last_exc = exc
                continue
        raise RuntimeError("No local OCR backend is available.") from last_exc
