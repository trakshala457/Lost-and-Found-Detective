"""Unit tests for the multimodal ingestion and 3-stage Qdrant retrieval service."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from qdrant_client import models

from app.retrieval.cutout import VisualCutoutPipeline
from app.retrieval.embedders import DINOV2_DIM, SIGLIP2_DIM
from app.retrieval.qdrant_service import (
    CAUSAL_BUFFER_SECONDS,
    COLLECTION_NAME,
    QdrantRetrievalService,
    compute_geo_affinity,
    haversine_meters,
)
from app.retrieval.schemas import (
    CutoutResult,
    ExtractedAttributes,
    GeoPoint,
    SearchRequest,
)
from app.retrieval.vlm_tagger import OllamaVLMTagger


class _MockSegmenter:
    def __init__(self, backend_name: str) -> None:
        self.backend_name = backend_name
        self.calls = 0

    def segment(self, image_bytes: bytes, text_prompt: str) -> CutoutResult:
        del text_prompt
        self.calls += 1
        return CutoutResult(
            image_bytes=b"cutout:" + image_bytes,
            backend_used=self.backend_name,  # type: ignore[arg-type]
            bbox=(10, 10, 100, 100) if self.backend_name == "groundingdino_sam2" else None,
            confidence=0.95,
        )


class _MockSigLIP2:
    def encode_image(self, image_bytes: bytes) -> list[float]:
        del image_bytes
        return [0.1] * SIGLIP2_DIM

    def encode_text(self, text: str) -> list[float]:
        del text
        return [0.2] * SIGLIP2_DIM


class _MockDINOv2:
    def encode_image(self, image_bytes: bytes) -> list[float]:
        del image_bytes
        return [0.3] * DINOV2_DIM


def _make_mock_ollama_client(response_body: dict) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        return httpx.Response(200, json=response_body)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_cutout_pipeline_respects_use_cpu_fallback_env(monkeypatch: pytest.MonkeyPatch) -> None:
    primary = _MockSegmenter("groundingdino_sam2")
    fallback = _MockSegmenter("rembg_cpu")
    pipeline = VisualCutoutPipeline(primary_segmenter=primary, fallback_segmenter=fallback)

    monkeypatch.setenv("USE_CPU_FALLBACK", "false")
    res_gpu = pipeline.isolate_object(b"raw-img")
    assert res_gpu.backend_used == "groundingdino_sam2"
    assert primary.calls == 1
    assert fallback.calls == 0

    monkeypatch.setenv("USE_CPU_FALLBACK", "true")
    res_cpu = pipeline.isolate_object(b"raw-img")
    assert res_cpu.backend_used == "rembg_cpu"
    assert fallback.calls == 1


def test_vlm_tagger_extracts_structured_attributes_locally() -> None:
    attrs = ExtractedAttributes(
        category="Umbrella",
        color="black",
        brand="Totes",
        distinguishing_marks=["curved wooden handle", "small tear near ferrule"],
        ocr_text_hints=["TOTES"],
    )
    mock_client = _make_mock_ollama_client({"message": {"content": attrs.model_dump_json()}})
    tagger = OllamaVLMTagger(
        base_url="http://localhost:11434",
        model="gemma4:e4b",
        client=mock_client,
    )

    extracted = tagger.extract_attributes(b"cutout-png", context_note="Found near library")
    assert extracted.category == "Umbrella"
    assert extracted.color == "black"
    assert extracted.brand == "Totes"
    assert "curved wooden handle" in extracted.distinguishing_marks
    assert extracted.ocr_text_hints == ["TOTES"]


def test_vlm_tagger_rejects_external_cloud_urls() -> None:
    with pytest.raises(ValueError, match="External Ollama host"):
        OllamaVLMTagger(base_url="https://api.openai.com/v1")


def test_qdrant_ensure_collection_and_ingest_quarantine() -> None:
    qdrant_client = MagicMock()
    qdrant_client.collection_exists.return_value = False

    attrs = ExtractedAttributes(
        category="Wallet",
        color="brown",
        brand="Fossil",
        distinguishing_marks=["scratched corner"],
        ocr_text_hints=[],
    )
    ollama_client = _make_mock_ollama_client({"message": {"content": attrs.model_dump_json()}})
    tagger = OllamaVLMTagger(model="qwen3.5:9b", client=ollama_client)
    cutout = VisualCutoutPipeline(
        primary_segmenter=_MockSegmenter("groundingdino_sam2"),
        fallback_segmenter=_MockSegmenter("rembg_cpu"),
        use_cpu_fallback=False,
    )

    service = QdrantRetrievalService(
        client=qdrant_client,
        siglip2_embedder=_MockSigLIP2(),
        dinov2_embedder=_MockDINOv2(),
        vlm_tagger=tagger,
        cutout_pipeline=cutout,
    )

    service.ensure_collection()
    qdrant_client.create_collection.assert_called_once()
    create_kwargs = qdrant_client.create_collection.call_args.kwargs
    assert create_kwargs["collection_name"] == COLLECTION_NAME
    assert set(create_kwargs["vectors_config"].keys()) == {
        "visual_dense",
        "text_dense",
        "dinov2",
    }
    assert "bm25_sparse" in create_kwargs["sparse_vectors_config"]
    assert (
        create_kwargs["sparse_vectors_config"]["bm25_sparse"].modifier
        == models.Modifier.IDF
    )
    indexed_fields = {
        call.kwargs["field_name"]
        for call in qdrant_client.create_payload_index.call_args_list
    }
    assert indexed_fields == {
        "campus_id",
        "category",
        "status",
        "event_timestamp_utc",
        "geo_point",
        "building_id",
        "is_pii_redacted",
    }

    # Unredacted item must be rejected
    with pytest.raises(ValueError, match="unredacted"):
        service.ingest_item(
            item_id="item-0",
            campus_id="north",
            redacted_image_bytes=b"img",
            redacted_description="brown wallet",
            event_timestamp_utc=1_700_000_000.0,
            geo_point=GeoPoint(lat=37.4275, lon=-122.1697),
            building_id="lib-1",
            is_pii_redacted=False,
        )

    # Wallet must be forced into QUARANTINED_REVIEW even if requested_status="OPEN"
    record = service.ingest_item(
        item_id="item-1",
        campus_id="north",
        redacted_image_bytes=b"img",
        redacted_description="brown leather wallet",
        event_timestamp_utc=1_700_000_000.0,
        geo_point=GeoPoint(lat=37.4275, lon=-122.1697),
        building_id="lib-1",
        is_pii_redacted=True,
        requested_status="OPEN",
    )
    assert record.status == "QUARANTINED_REVIEW"
    upsert_kwargs = qdrant_client.upsert.call_args.kwargs
    point = upsert_kwargs["points"][0]
    assert isinstance(point.vector["bm25_sparse"], models.Document)
    assert point.vector["bm25_sparse"].model == "Qdrant/bm25"


def test_three_stage_search_applies_filters_rrf_haversine_boost() -> None:
    qdrant_client = MagicMock()
    # Candidate A is 50m away (<200m max affinity); Candidate B is 1200m away.
    qdrant_client.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(
                id="item-near",
                score=0.80,
                payload={
                    "item_id": "item-near",
                    "category": "Water Bottle",
                    "status": "OPEN",
                    "geo_point": {"lat": 37.4278, "lon": -122.1697},
                    "description": "Blue HydroFlask",
                    "attributes": {"color": "blue", "brand": "HydroFlask"},
                },
            ),
            SimpleNamespace(
                id="item-far",
                score=0.82,
                payload={
                    "item_id": "item-far",
                    "category": "Water Bottle",
                    "status": "OPEN",
                    "geo_point": {"lat": 37.4380, "lon": -122.1697},
                    "description": "Blue Nalgene",
                    "attributes": {"color": "blue", "brand": "Nalgene"},
                },
            ),
        ]
    )

    rerank_payload = {
        "scores": [
            {"item_id": "item-near", "score": 0.80},
            {"item_id": "item-far", "score": 0.80},
        ]
    }
    ollama_client = _make_mock_ollama_client(
        {"message": {"content": json.dumps(rerank_payload)}}
    )
    tagger = OllamaVLMTagger(model="gemma4:e4b", client=ollama_client)

    service = QdrantRetrievalService(
        client=qdrant_client,
        siglip2_embedder=_MockSigLIP2(),
        dinov2_embedder=_MockDINOv2(),
        vlm_tagger=tagger,
    )

    lost_ts = 1_700_000_000.0
    req = SearchRequest(
        query_text="blue insulated water bottle",
        category="Water Bottle",
        campus_id="north",
        lost_timestamp_utc=lost_ts,
        geo_point=GeoPoint(lat=37.4275, lon=-122.1697),
        geofence_radius_meters=2000.0,
    )
    resp = service.search_items(req)

    # Verify Stage 1 filter & Stage 2 RRF prefetch args
    qp_kwargs = qdrant_client.query_points.call_args.kwargs
    assert qp_kwargs["limit"] == 15
    assert isinstance(qp_kwargs["query"], models.RrfQuery)
    assert qp_kwargs["query"].rrf.weights == [1.0, 1.0, 1.0]
    prefetches = qp_kwargs["prefetch"]
    assert [p.using for p in prefetches] == ["visual_dense", "text_dense", "bm25_sparse"]
    assert all(p.limit == 100 for p in prefetches)

    must_conditions = prefetches[0].filter.must
    status_cond = next(c for c in must_conditions if c.key == "status")
    assert status_cond.match.value == "OPEN"
    ts_cond = next(c for c in must_conditions if c.key == "event_timestamp_utc")
    assert ts_cond.range.gte == lost_ts - CAUSAL_BUFFER_SECONDS

    # Near item (<200m) gets full geo boost and beats far item by >0.05
    assert resp.status == "MATCHES_FOUND"
    assert resp.candidates[0].item_id == "item-near"
    assert resp.candidates[0].distance_meters < 200.0
    assert resp.candidates[0].geo_boost == pytest.approx(0.15)
    assert resp.candidates[1].item_id == "item-far"
    assert resp.candidates[0].score > resp.candidates[1].score


def test_search_triggers_attribute_differentiation_on_close_tie() -> None:
    qdrant_client = MagicMock()
    same_geo = {"lat": 37.4275, "lon": -122.1697}
    qdrant_client.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(
                id="umb-1",
                score=0.90,
                payload={
                    "item_id": "umb-1",
                    "geo_point": same_geo,
                    "description": "Black umbrella",
                },
            ),
            SimpleNamespace(
                id="umb-2",
                score=0.89,
                payload={
                    "item_id": "umb-2",
                    "geo_point": same_geo,
                    "description": "Black umbrella",
                },
            ),
        ]
    )

    rerank_payload = {
        "scores": [
            {"item_id": "umb-1", "score": 0.90},
            {"item_id": "umb-2", "score": 0.88},
        ]
    }
    ollama_client = _make_mock_ollama_client(
        {"message": {"content": json.dumps(rerank_payload)}}
    )
    tagger = OllamaVLMTagger(model="gemma4:e4b", client=ollama_client)

    service = QdrantRetrievalService(
        client=qdrant_client,
        siglip2_embedder=_MockSigLIP2(),
        dinov2_embedder=_MockDINOv2(),
        vlm_tagger=tagger,
    )

    resp = service.search_items(
        SearchRequest(
            query_text="black compact umbrella",
            category="Umbrella",
            campus_id="north",
            lost_timestamp_utc=1_700_000_000.0,
            geo_point=GeoPoint(lat=37.4275, lon=-122.1697),
        )
    )
    assert resp.status == "NEEDS_ATTRIBUTE_DIFFERENTIATION"
    assert set(resp.tie_group_ids) == {"umb-1", "umb-2"}
    assert resp.differentiation_prompt is not None


def test_haversine_and_geo_affinity_helpers() -> None:
    p1 = GeoPoint(lat=37.4275, lon=-122.1697)
    p2 = GeoPoint(lat=37.4275, lon=-122.1697)
    assert haversine_meters(p1, p2) == 0.0
    assert compute_geo_affinity(150.0, 2000.0) == 1.0
    assert compute_geo_affinity(2500.0, 2000.0) == 0.0
