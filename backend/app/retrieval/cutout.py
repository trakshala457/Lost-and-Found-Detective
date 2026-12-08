"""Visual cutout pipeline: GroundingDINO 1.0 + SAM 2 with rembg CPU fallback."""

from __future__ import annotations

import io
import os
from typing import Protocol

from app.retrieval.schemas import CutoutResult

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def is_cpu_fallback_enabled() -> bool:
    """Return True when USE_CPU_FALLBACK env var requests rembg CPU mode."""
    return os.getenv("USE_CPU_FALLBACK", "false").strip().lower() in _TRUTHY


class ObjectSegmenter(Protocol):
    """Protocol for background-removal / object-isolation backends."""

    def segment(self, image_bytes: bytes, text_prompt: str) -> CutoutResult:
        """Isolate the primary object from background clutter."""


class GroundingDINOSAM2Segmenter:
    """Self-hosted GroundingDINO 1.0 + SAM 2 object cutout backend."""

    def __init__(
        self,
        gdino_config_path: str | None = None,
        gdino_checkpoint_path: str | None = None,
        sam2_checkpoint_path: str | None = None,
        box_threshold: float = 0.35,
    ) -> None:
        self.gdino_config_path = gdino_config_path or os.getenv(
            "GROUNDINGDINO_CONFIG", "GroundingDINO_SwinT_OGC.py"
        )
        self.gdino_checkpoint_path = gdino_checkpoint_path or os.getenv(
            "GROUNDINGDINO_CKPT", "weights/groundingdino_swint_ogc.pth"
        )
        self.sam2_checkpoint_path = sam2_checkpoint_path or os.getenv(
            "SAM2_CKPT", "weights/sam2_hiera_small.pt"
        )
        self.box_threshold = box_threshold

    def segment(self, image_bytes: bytes, text_prompt: str) -> CutoutResult:
        """Detect primary object box via GroundingDINO 1.0 and mask via SAM 2."""
        try:
            import numpy as np
            from groundingdino.util.inference import load_model, predict
            from PIL import Image
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise RuntimeError(
                "GroundingDINO 1.0 / SAM 2 dependencies are not installed; "
                "set USE_CPU_FALLBACK=true to use rembg CPU fallback."
            ) from exc

        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image_np = np.array(pil_image)
        height, width = image_np.shape[:2]

        gdino_model = load_model(self.gdino_config_path, self.gdino_checkpoint_path)
        boxes, logits, _ = predict(
            model=gdino_model,
            image=image_np,
            caption=text_prompt,
            box_threshold=self.box_threshold,
            text_threshold=0.25,
        )
        if len(boxes) == 0:
            raise RuntimeError("GroundingDINO detected no target object bounding box.")

        best_idx = int(logits.argmax())
        cx, cy, bw, bh = boxes[best_idx].tolist()
        x1 = max(0, int((cx - bw / 2) * width))
        y1 = max(0, int((cy - bh / 2) * height))
        x2 = min(width, int((cx + bw / 2) * width))
        y2 = min(height, int((cy + bh / 2) * height))

        sam2_model = build_sam2("sam2_hiera_s.yaml", self.sam2_checkpoint_path)
        predictor = SAM2ImagePredictor(sam2_model)
        predictor.set_image(image_np)
        masks, mask_scores, _ = predictor.predict(
            box=np.array([[x1, y1, x2, y2]]),
            multimask_output=False,
        )
        mask = masks[0].astype(bool)

        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        rgba[..., :3] = image_np
        rgba[..., 3] = np.where(mask, 255, 0)
        cropped = Image.fromarray(rgba, mode="RGBA").crop((x1, y1, x2, y2))

        out_buf = io.BytesIO()
        cropped.save(out_buf, format="PNG")
        return CutoutResult(
            image_bytes=out_buf.getvalue(),
            backend_used="groundingdino_sam2",
            bbox=(x1, y1, x2, y2),
            confidence=float(mask_scores[0]),
        )


class RembgCPUSegmenter:
    """CPU-friendly background removal fallback using local rembg."""

    def segment(self, image_bytes: bytes, text_prompt: str) -> CutoutResult:
        """Remove background clutter on CPU via rembg."""
        del text_prompt
        try:
            from rembg import remove
        except ImportError as exc:
            raise RuntimeError(
                "rembg is not installed. Install optional 'ml' dependencies for CPU fallback."
            ) from exc

        cutout_bytes = remove(image_bytes)
        return CutoutResult(
            image_bytes=cutout_bytes,
            backend_used="rembg_cpu",
            bbox=None,
            confidence=0.85,
        )


class VisualCutoutPipeline:
    """Routes object cutout to GroundingDINO+SAM2 or rembg CPU fallback."""

    def __init__(
        self,
        primary_segmenter: ObjectSegmenter | None = None,
        fallback_segmenter: ObjectSegmenter | None = None,
        use_cpu_fallback: bool | None = None,
    ) -> None:
        self.primary_segmenter = primary_segmenter or GroundingDINOSAM2Segmenter()
        self.fallback_segmenter = fallback_segmenter or RembgCPUSegmenter()
        self._explicit_fallback = use_cpu_fallback

    @property
    def cpu_fallback(self) -> bool:
        if self._explicit_fallback is not None:
            return self._explicit_fallback
        return is_cpu_fallback_enabled()

    def isolate_object(
        self,
        image_bytes: bytes,
        text_prompt: str = "primary lost or found object",
    ) -> CutoutResult:
        """Isolate the primary object using either GroundingDINO+SAM2 or rembg."""
        if not image_bytes:
            raise ValueError("image_bytes must be non-empty.")
        if self.cpu_fallback:
            return self.fallback_segmenter.segment(image_bytes, text_prompt)
        return self.primary_segmenter.segment(image_bytes, text_prompt)
