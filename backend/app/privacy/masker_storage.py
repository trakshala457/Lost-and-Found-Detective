"""Visual masking (padded black PII boxes + Gaussian face blur) and isolated storage."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from pathlib import Path
from typing import Protocol

import numpy as np

from app.privacy.preprocessor import _decode_image_to_rgb, _encode_rgb_to_png
from app.privacy.schemas import FaceBox


class FaceDetector(Protocol):
    """Protocol for local face detection on found-item/ID photos."""

    def detect_faces(self, rgb: np.ndarray) -> list[FaceBox]:
        """Return detected face bounding boxes."""


class OpenCVHaarFaceDetector:
    """Local OpenCV Haar cascade face detector (no external calls)."""

    def detect_faces(self, rgb: np.ndarray) -> list[FaceBox]:
        try:
            import cv2
        except ImportError:
            return []

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        rects = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
        return [
            FaceBox(bbox=(int(x), int(y), int(x + w), int(y + h)), confidence=0.9)
            for (x, y, w, h) in rects
        ]


def _gaussian_blur_region(region: np.ndarray) -> np.ndarray:
    """Apply strong Gaussian blur to a face ROI using OpenCV or pure-NumPy separable blur."""
    if region.size == 0:
        return region
    try:
        import cv2

        return cv2.GaussianBlur(region, (31, 31), sigmaX=12.0, sigmaY=12.0)
    except ImportError:
        # Pure-NumPy multi-pass box blur approximating Gaussian smoothing
        out = region.astype(np.float32)
        for _ in range(4):
            padded = np.pad(out, ((3, 3), (3, 3), (0, 0)), mode="edge")
            acc = np.zeros_like(out)
            for dy in range(7):
                for dx in range(7):
                    acc += padded[dy : dy + out.shape[0], dx : dx + out.shape[1]]
            out = acc / 49.0
        return np.clip(out, 0, 255).astype(np.uint8)


def _downscale_for_preview(rgb: np.ndarray, max_width: int = 640) -> np.ndarray:
    """Downscale redacted preview image to low-res width for public/staff thumbnails."""
    h, w = rgb.shape[:2]
    if w <= max_width:
        return rgb
    scale = max_width / float(w)
    new_h = max(1, int(round(h * scale)))
    try:
        import cv2

        return cv2.resize(rgb, (max_width, new_h), interpolation=cv2.INTER_AREA)
    except ImportError:
        y_idx = np.linspace(0, h - 1, new_h).astype(int)
        x_idx = np.linspace(0, w - 1, max_width).astype(int)
        return rgb[np.ix_(y_idx, x_idx)]


def _encrypt_bytes(raw_bytes: bytes, key_bytes: bytes) -> bytes:
    """Encrypt raw photo bytes via Fernet when available, else authenticated stream cipher."""
    try:
        import base64

        from cryptography.fernet import Fernet

        fernet_key = base64.urlsafe_b64encode(hashlib.sha256(key_bytes).digest())
        return b"FERNET1:" + Fernet(fernet_key).encrypt(raw_bytes)
    except ImportError:
        nonce = secrets.token_bytes(16)
        key_hash = hashlib.sha256(key_bytes + nonce).digest()
        stream = bytearray()
        counter = 0
        while len(stream) < len(raw_bytes):
            block = hashlib.sha256(key_hash + counter.to_bytes(4, "big")).digest()
            stream.extend(block)
            counter += 1
        ciphertext = bytes(a ^ b for a, b in zip(raw_bytes, stream[: len(raw_bytes)], strict=True))
        mac = hmac.new(key_bytes, nonce + ciphertext, hashlib.sha256).digest()
        return b"LOCALENC1:" + nonce + mac + ciphertext


class VisualMaskerAndStorage:
    """Masks PII boxes & faces and isolates raw photos from public previews."""

    def __init__(
        self,
        public_preview_dir: Path | str,
        staff_vault_dir: Path | str,
        vault_key: bytes | None = None,
        box_padding_px: int = 6,
        preview_max_width: int = 640,
    ) -> None:
        self.public_preview_dir = Path(public_preview_dir)
        self.staff_vault_dir = Path(staff_vault_dir)
        self.public_preview_dir.mkdir(parents=True, exist_ok=True)
        self.staff_vault_dir.mkdir(parents=True, exist_ok=True)
        self.vault_key = vault_key or os.getenv(
            "STAFF_VAULT_KEY", "local-dev-staff-vault-key-change-me"
        ).encode("utf-8")
        self.box_padding_px = box_padding_px
        self.preview_max_width = preview_max_width

    def apply_masks(
        self,
        rgb: np.ndarray,
        pii_boxes: list[tuple[int, int, int, int]],
        face_boxes: list[tuple[int, int, int, int]],
    ) -> np.ndarray:
        """Draw padded black boxes over PII regions and Gaussian-blur faces."""
        masked = rgb.copy()
        h, w = masked.shape[:2]

        for x1, y1, x2, y2 in face_boxes:
            fx1 = max(0, min(w, int(x1)))
            fy1 = max(0, min(h, int(y1)))
            fx2 = max(0, min(w, int(x2)))
            fy2 = max(0, min(h, int(y2)))
            if fx2 > fx1 and fy2 > fy1:
                masked[fy1:fy2, fx1:fx2] = _gaussian_blur_region(masked[fy1:fy2, fx1:fx2])

        pad = self.box_padding_px
        for x1, y1, x2, y2 in pii_boxes:
            px1 = max(0, int(x1) - pad)
            py1 = max(0, int(y1) - pad)
            px2 = min(w, int(x2) + pad)
            py2 = min(h, int(y2) + pad)
            if px2 > px1 and py2 > py1:
                masked[py1:py2, px1:px2] = 0

        return masked

    def save_isolated(
        self,
        item_id: str,
        raw_unredacted_bytes: bytes,
        masked_rgb: np.ndarray,
    ) -> tuple[Path, Path]:
        """Persist low-res redacted preview publicly and encrypted raw photo to staff vault."""
        low_res = _downscale_for_preview(masked_rgb, max_width=self.preview_max_width)
        preview_bytes = _encode_rgb_to_png(low_res)

        preview_path = self.public_preview_dir / f"{item_id}_redacted.png"
        preview_path.write_bytes(preview_bytes)

        encrypted_raw = _encrypt_bytes(raw_unredacted_bytes, self.vault_key)
        vault_path = self.staff_vault_dir / f"{item_id}.enc"
        vault_path.write_bytes(encrypted_raw)
        try:
            os.chmod(vault_path, 0o600)
        except OSError:
            pass

        return preview_path, vault_path

    def remask_preview(
        self,
        preview_path: Path | str,
        extra_mask_boxes: list[tuple[int, int, int, int]],
    ) -> Path:
        """Apply additional staff-specified black mask boxes to an existing redacted preview."""
        path = Path(preview_path)
        rgb = _decode_image_to_rgb(path.read_bytes())
        updated = self.apply_masks(rgb, pii_boxes=extra_mask_boxes, face_boxes=[])
        path.write_bytes(_encode_rgb_to_png(updated))
        return path
