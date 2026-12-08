"""Local embedding interfaces for SigLIP 2 (visual + text) and DINOv2."""

from __future__ import annotations

import io
from typing import Protocol

SIGLIP2_DIM = 1152
DINOV2_DIM = 768


class MultimodalEmbedder(Protocol):
    """Protocol for SigLIP 2 ViT-SO400M shared visual/text embeddings."""

    def encode_image(self, image_bytes: bytes) -> list[float]:
        """Return L2-normalized visual embedding."""

    def encode_text(self, text: str) -> list[float]:
        """Return L2-normalized text embedding."""


class DuplicateImageEmbedder(Protocol):
    """Protocol for DINOv2 image embeddings used in duplicate detection."""

    def encode_image(self, image_bytes: bytes) -> list[float]:
        """Return L2-normalized DINOv2 image embedding."""


class LocalSigLIP2Embedder:
    """Self-hosted SigLIP 2 ViT-SO400M embedder via local HuggingFace Transformers."""

    def __init__(self, model_name: str = "google/siglip2-so400m-patch14-384") -> None:
        self.model_name = model_name
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        try:
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for LocalSigLIP2Embedder."
            ) from exc
        self._processor = AutoProcessor.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name)
        self._model.eval()

    def encode_image(self, image_bytes: bytes) -> list[float]:
        """Encode a cutout image into a normalized 1152-d SigLIP 2 vector."""
        import torch
        from PIL import Image

        self._ensure_loaded()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        inputs = self._processor(images=image, return_tensors="pt")
        with torch.no_grad():
            feats = self._model.get_image_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats[0].cpu().tolist()

    def encode_text(self, text: str) -> list[float]:
        """Encode a query or description into a normalized 1152-d SigLIP 2 vector."""
        import torch

        self._ensure_loaded()
        inputs = self._processor(text=[text], padding="max_length", return_tensors="pt")
        with torch.no_grad():
            feats = self._model.get_text_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats[0].cpu().tolist()


class LocalDINOv2Embedder:
    """Self-hosted DINOv2 embedder for near-duplicate image detection."""

    def __init__(self, model_name: str = "facebook/dinov2-base") -> None:
        self.model_name = model_name
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        try:
            from transformers import AutoImageProcessor, AutoModel
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for LocalDINOv2Embedder."
            ) from exc
        self._processor = AutoImageProcessor.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name)
        self._model.eval()

    def encode_image(self, image_bytes: bytes) -> list[float]:
        """Encode an image into a normalized 768-d DINOv2 CLS embedding."""
        import torch
        from PIL import Image

        self._ensure_loaded()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        inputs = self._processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = self._model(**inputs)
            cls_feat = outputs.last_hidden_state[:, 0]
            cls_feat = cls_feat / cls_feat.norm(dim=-1, keepdim=True)
        return cls_feat[0].cpu().tolist()
