"""OpenCV preprocessor: deskew tilted cards, denoise low-light grain, enhance contrast."""

from __future__ import annotations

import io
import math

import numpy as np


def _decode_image_to_rgb(image_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes (PNG/JPEG/BMP/NPY-encoded) into an RGB uint8 ndarray."""
    if not image_bytes:
        raise ValueError("image_bytes must be non-empty.")

    try:
        import cv2

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except ImportError:
        pass

    try:
        from PIL import Image

        return np.array(Image.open(io.BytesIO(image_bytes)).convert("RGB"), dtype=np.uint8)
    except ImportError:
        pass

    # Pure-NumPy fallback for synthetic .npy test payloads
    if image_bytes[:6] == b"\x93NUMPY":
        arr = np.load(io.BytesIO(image_bytes), allow_pickle=False)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        return arr.astype(np.uint8)

    raise RuntimeError(
        "Unable to decode image bytes: install opencv-python-headless or Pillow."
    )


def _encode_rgb_to_png(rgb: np.ndarray) -> bytes:
    """Encode an RGB uint8 ndarray to PNG bytes (or .npy if no image codec is installed)."""
    try:
        import cv2

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", bgr)
        if ok:
            return buf.tobytes()
    except ImportError:
        pass

    try:
        from PIL import Image

        out = io.BytesIO()
        Image.fromarray(rgb, mode="RGB").save(out, format="PNG")
        return out.getvalue()
    except ImportError:
        pass

    out = io.BytesIO()
    np.save(out, rgb.astype(np.uint8), allow_pickle=False)
    return out.getvalue()


class OpenCVPreprocessor:
    """Deskews tilted document/ID photos, denoises grain, and boosts contrast."""

    def __init__(self, max_deskew_degrees: float = 35.0) -> None:
        self.max_deskew_degrees = max_deskew_degrees

    def estimate_skew_angle(self, rgb: np.ndarray) -> float:
        """Estimate dominant tilt angle (degrees) of bright card/text foreground."""
        gray = np.mean(rgb.astype(np.float32), axis=2)
        thresh = (float(gray.min()) + float(gray.max())) * 0.5
        ys, xs = np.where(gray > thresh)
        if len(xs) < 20:
            return 0.0

        try:
            import cv2

            coords = np.column_stack((xs, ys)).astype(np.float32)
            rect = cv2.minAreaRect(coords)
            angle = float(rect[-1])
            if angle < -45.0:
                angle += 90.0
            elif angle > 45.0:
                angle -= 90.0
            return angle if abs(angle) <= self.max_deskew_degrees else 0.0
        except ImportError:
            # Principal-axis covariance angle fallback
            x_centered = xs - xs.mean()
            y_centered = ys - ys.mean()
            cov = np.cov(x_centered, y_centered)
            eigvals, eigvecs = np.linalg.eigh(cov)
            major = eigvecs[:, int(np.argmax(eigvals))]
            angle = math.degrees(math.atan2(float(major[1]), float(major[0])))
            if angle <= -90.0:
                angle += 180.0
            elif angle > 90.0:
                angle -= 180.0
            if angle > 45.0:
                angle -= 90.0
            elif angle < -45.0:
                angle += 90.0
            return angle if abs(angle) <= self.max_deskew_degrees else 0.0

    def deskew(self, rgb: np.ndarray, angle_degrees: float | None = None) -> np.ndarray:
        """Rotate image to correct card/document tilt."""
        angle = self.estimate_skew_angle(rgb) if angle_degrees is None else angle_degrees
        if abs(angle) < 0.5:
            return rgb

        h, w = rgb.shape[:2]
        try:
            import cv2

            center = (w / 2.0, h / 2.0)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            return cv2.warpAffine(
                rgb,
                matrix,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
        except ImportError:
            # Nearest-neighbor inverse rotation in pure NumPy
            rad = math.radians(-angle)
            cos_a, sin_a = math.cos(rad), math.sin(rad)
            cy, cx = h / 2.0, w / 2.0
            yy, xx = np.indices((h, w))
            dx = xx - cx
            dy = yy - cy
            src_x = np.clip(np.rint(cos_a * dx - sin_a * dy + cx), 0, w - 1).astype(int)
            src_y = np.clip(np.rint(sin_a * dx + cos_a * dy + cy), 0, h - 1).astype(int)
            return rgb[src_y, src_x]

    def denoise(self, rgb: np.ndarray) -> np.ndarray:
        """Reduce low-light sensor grain while preserving text edges."""
        try:
            import cv2

            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            denoised = cv2.fastNlMeansDenoisingColored(bgr, None, 6, 6, 7, 21)
            return cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB)
        except ImportError:
            # Lightweight 3x3 spatial box/median-like smoothing in NumPy
            padded = np.pad(rgb.astype(np.float32), ((1, 1), (1, 1), (0, 0)), mode="edge")
            acc = np.zeros_like(rgb, dtype=np.float32)
            for dy in range(3):
                for dx in range(3):
                    acc += padded[dy : dy + rgb.shape[0], dx : dx + rgb.shape[1]]
            return np.clip(acc / 9.0, 0, 255).astype(np.uint8)

    def enhance_contrast(self, rgb: np.ndarray) -> np.ndarray:
        """Normalize glare/low-light contrast via CLAHE or percentile stretching."""
        try:
            import cv2

            lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            l_eq = clahe.apply(l_chan)
            merged = cv2.merge((l_eq, a_chan, b_chan))
            return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
        except ImportError:
            arr = rgb.astype(np.float32)
            low = float(np.percentile(arr, 2))
            high = float(np.percentile(arr, 98))
            if high - low < 1.0:
                return rgb
            scaled = (arr - low) * (255.0 / (high - low))
            return np.clip(scaled, 0, 255).astype(np.uint8)

    def preprocess(self, image_bytes: bytes) -> tuple[np.ndarray, float]:
        """Run full deskew -> denoise -> contrast enhancement pipeline."""
        rgb = _decode_image_to_rgb(image_bytes)
        skew_angle = self.estimate_skew_angle(rgb)
        deskewed = self.deskew(rgb, angle_degrees=skew_angle)
        denoised = self.denoise(deskewed)
        enhanced = self.enhance_contrast(denoised)
        return enhanced, skew_angle
