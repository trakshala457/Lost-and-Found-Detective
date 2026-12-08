"""Multimodal ingestion, cutout, VLM tagging, and Qdrant hybrid search."""

from app.retrieval.cutout import VisualCutoutPipeline, is_cpu_fallback_enabled
from app.retrieval.embedders import LocalDINOv2Embedder, LocalSigLIP2Embedder
from app.retrieval.qdrant_service import COLLECTION_NAME, QdrantRetrievalService
from app.retrieval.schemas import (
    CutoutResult,
    ExtractedAttributes,
    GeoPoint,
    IngestionRecord,
    SearchCandidate,
    SearchRequest,
    SearchResponse,
)
from app.retrieval.vlm_tagger import OllamaVLMTagger

__all__ = [
    "COLLECTION_NAME",
    "CutoutResult",
    "ExtractedAttributes",
    "GeoPoint",
    "IngestionRecord",
    "LocalDINOv2Embedder",
    "LocalSigLIP2Embedder",
    "OllamaVLMTagger",
    "QdrantRetrievalService",
    "SearchCandidate",
    "SearchRequest",
    "SearchResponse",
    "VisualCutoutPipeline",
    "is_cpu_fallback_enabled",
]
