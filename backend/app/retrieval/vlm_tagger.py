"""Local Ollama VLM attribute tagger and Stage 3 candidate reranker."""

from __future__ import annotations

import base64
import json
import os
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from app.retrieval.schemas import ExtractedAttributes

ALLOWED_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "ollama", "lf-ollama"})
SUPPORTED_VLM_MODELS = frozenset({"gemma4:e4b", "gemma4:12b", "qwen3.5:9b"})


class CandidateScoreItem(BaseModel):
    """Individual rerank score returned by the local Ollama VLM."""

    item_id: str
    score: float = Field(..., ge=0.0, le=1.0)


class RerankResponse(BaseModel):
    """Structured reranking output for top-15 Stage 3 candidates."""

    scores: list[CandidateScoreItem] = Field(default_factory=list)


def _validate_local_ollama_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.hostname not in ALLOWED_LOCAL_HOSTS:
        raise ValueError(
            f"External Ollama host '{parsed.hostname}' is forbidden; "
            "all VLM inference must run locally."
        )
    return url.rstrip("/")


class OllamaVLMTagger:
    """Extracts structured attributes and reranks candidates via local Ollama."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        client: httpx.Client | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        raw_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.base_url = _validate_local_ollama_url(raw_url)
        self.model = model or os.getenv("VLM_MODEL", "gemma4:e4b")
        if self.model not in SUPPORTED_VLM_MODELS:
            raise ValueError(
                f"Unsupported local model '{self.model}'. "
                f"Choose from: {sorted(SUPPORTED_VLM_MODELS)}"
            )
        self._client = client
        self.timeout_seconds = timeout_seconds

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._client is not None:
            resp = self._client.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            return resp.json()

        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            return resp.json()

    def extract_attributes(
        self,
        cutout_image_bytes: bytes,
        context_note: str = "",
    ) -> ExtractedAttributes:
        """Extract structured item attributes from a cutout/redacted image."""
        if not cutout_image_bytes:
            raise ValueError("cutout_image_bytes must be non-empty.")

        encoded_image = base64.b64encode(cutout_image_bytes).decode("ascii")
        prompt = (
            "Analyze this background-removed, PII-redacted lost-and-found item photo. "
            "Return JSON matching the schema with: category, color, brand (or null), "
            "distinguishing_marks, and ocr_text_hints (only non-PII product/brand hints)."
        )
        if context_note:
            prompt = f"{prompt}\nRedacted finder note: {context_note}"

        payload = {
            "model": self.model,
            "stream": False,
            "format": ExtractedAttributes.model_json_schema(),
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [encoded_image],
                }
            ],
        }
        data = self._post_chat(payload)
        raw_content = data["message"]["content"]
        if isinstance(raw_content, dict):
            return ExtractedAttributes.model_validate(raw_content)
        return ExtractedAttributes.model_validate_json(raw_content)

    def rerank_candidates(
        self,
        query_text: str,
        candidates: list[dict[str, Any]],
        query_image_bytes: bytes | None = None,
    ) -> dict[str, float]:
        """Score up to 15 Stage-2 candidates with the local Ollama VLM."""
        if not candidates:
            return {}

        bounded = candidates[:15]
        compact_items = [
            {
                "item_id": c["item_id"],
                "category": c.get("category"),
                "description": c.get("description", ""),
                "attributes": c.get("attributes", {}),
            }
            for c in bounded
        ]
        user_msg: dict[str, Any] = {
            "role": "user",
            "content": (
                "Score each candidate item from 0.0 to 1.0 for how closely it matches "
                f"the claimant query.\nClaimant query: {query_text}\n"
                f"Candidates JSON: {json.dumps(compact_items)}"
            ),
        }
        if query_image_bytes:
            user_msg["images"] = [base64.b64encode(query_image_bytes).decode("ascii")]

        payload = {
            "model": self.model,
            "stream": False,
            "format": RerankResponse.model_json_schema(),
            "messages": [user_msg],
        }
        data = self._post_chat(payload)
        raw_content = data["message"]["content"]
        parsed = (
            RerankResponse.model_validate(raw_content)
            if isinstance(raw_content, dict)
            else RerankResponse.model_validate_json(raw_content)
        )
        return {entry.item_id: entry.score for entry in parsed.scores}
