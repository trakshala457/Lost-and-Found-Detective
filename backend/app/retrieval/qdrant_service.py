"""Qdrant v1.18+ hybrid collection management, ingestion, and 3-stage search."""

from __future__ import annotations

import math
from typing import Any

from qdrant_client import QdrantClient, models

from app.retrieval.cutout import VisualCutoutPipeline
from app.retrieval.embedders import (
    DINOV2_DIM,
    SIGLIP2_DIM,
    DuplicateImageEmbedder,
    MultimodalEmbedder,
)
from app.retrieval.schemas import (
    QUARANTINE_CATEGORIES,
    GeoPoint,
    IngestionRecord,
    SearchCandidate,
    SearchRequest,
    SearchResponse,
)
from app.retrieval.vlm_tagger import OllamaVLMTagger

COLLECTION_NAME = "lost_found_items"
CAUSAL_BUFFER_SECONDS = 24 * 3600
MAX_AFFINITY_METERS = 200.0
TIE_DELTA_THRESHOLD = 0.05
STAGE2_PREFETCH_LIMIT = 100
STAGE2_RERANK_LIMIT = 15


def haversine_meters(p1: GeoPoint, p2: GeoPoint) -> float:
    """Compute great-circle distance in meters between two WGS84 points."""
    earth_radius_m = 6_371_000.0
    lat1, lon1 = math.radians(p1.lat), math.radians(p1.lon)
    lat2, lon2 = math.radians(p2.lat), math.radians(p2.lon)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    return 2.0 * earth_radius_m * math.asin(min(1.0, math.sqrt(a)))


def compute_geo_affinity(distance_meters: float, geofence_radius_meters: float) -> float:
    """Return geo affinity in [0.0, 1.0]; max 1.0 inside <200m, decaying to 0 at boundary."""
    if distance_meters < MAX_AFFINITY_METERS:
        return 1.0
    if distance_meters >= geofence_radius_meters:
        return 0.0
    span = max(1.0, geofence_radius_meters - MAX_AFFINITY_METERS)
    return max(0.0, 1.0 - (distance_meters - MAX_AFFINITY_METERS) / span)


class QdrantRetrievalService:
    """Multimodal ingestion and three-stage Qdrant hybrid search service."""

    def __init__(
        self,
        client: QdrantClient,
        siglip2_embedder: MultimodalEmbedder,
        dinov2_embedder: DuplicateImageEmbedder,
        vlm_tagger: OllamaVLMTagger,
        cutout_pipeline: VisualCutoutPipeline | None = None,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self.client = client
        self.siglip2 = siglip2_embedder
        self.dinov2 = dinov2_embedder
        self.vlm_tagger = vlm_tagger
        self.cutout_pipeline = cutout_pipeline or VisualCutoutPipeline()
        self.collection_name = collection_name

    def ensure_collection(self) -> None:
        """Create the single shared `lost_found_items` collection and payload indexes."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "visual_dense": models.VectorParams(
                        size=SIGLIP2_DIM,
                        distance=models.Distance.COSINE,
                    ),
                    "text_dense": models.VectorParams(
                        size=SIGLIP2_DIM,
                        distance=models.Distance.COSINE,
                    ),
                    "dinov2": models.VectorParams(
                        size=DINOV2_DIM,
                        distance=models.Distance.COSINE,
                    ),
                },
                sparse_vectors_config={
                    "bm25_sparse": models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    ),
                },
            )

        payload_indexes: dict[str, models.PayloadSchemaType] = {
            "campus_id": models.PayloadSchemaType.KEYWORD,
            "category": models.PayloadSchemaType.KEYWORD,
            "status": models.PayloadSchemaType.KEYWORD,
            "event_timestamp_utc": models.PayloadSchemaType.FLOAT,
            "geo_point": models.PayloadSchemaType.GEO,
            "building_id": models.PayloadSchemaType.KEYWORD,
            "is_pii_redacted": models.PayloadSchemaType.BOOL,
        }
        for field_name, field_schema in payload_indexes.items():
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=field_schema,
            )

    def ingest_item(
        self,
        *,
        item_id: str,
        campus_id: str,
        redacted_image_bytes: bytes,
        redacted_description: str,
        event_timestamp_utc: float,
        geo_point: GeoPoint,
        building_id: str,
        is_pii_redacted: bool = True,
        requested_status: str = "OPEN",
    ) -> IngestionRecord:
        """Cut out primary object, extract VLM attributes, and upsert to Qdrant."""
        if not is_pii_redacted:
            raise ValueError("Refusing to ingest unredacted item; PII redaction is required.")

        cutout = self.cutout_pipeline.isolate_object(redacted_image_bytes)
        attrs = self.vlm_tagger.extract_attributes(
            cutout.image_bytes,
            context_note=redacted_description,
        )

        # Enforce mandatory quarantine gate for sensitive categories.
        effective_status = (
            "QUARANTINED_REVIEW"
            if attrs.category in QUARANTINE_CATEGORIES
            else requested_status
        )

        record = IngestionRecord(
            item_id=item_id,
            campus_id=campus_id,
            category=attrs.category,
            status=effective_status,  # type: ignore[arg-type]
            event_timestamp_utc=event_timestamp_utc,
            geo_point=geo_point,
            building_id=building_id,
            is_pii_redacted=is_pii_redacted,
            description=redacted_description,
            attributes=attrs,
        )

        searchable_text = " ".join(
            [
                redacted_description,
                attrs.category,
                attrs.color,
                attrs.brand or "",
                *attrs.distinguishing_marks,
                *attrs.ocr_text_hints,
            ]
        ).strip()

        visual_vec = self.siglip2.encode_image(cutout.image_bytes)
        text_vec = self.siglip2.encode_text(searchable_text)
        dinov2_vec = self.dinov2.encode_image(cutout.image_bytes)

        payload: dict[str, Any] = {
            "item_id": record.item_id,
            "campus_id": record.campus_id,
            "category": record.category,
            "status": record.status,
            "event_timestamp_utc": record.event_timestamp_utc,
            "geo_point": {"lat": record.geo_point.lat, "lon": record.geo_point.lon},
            "building_id": record.building_id,
            "is_pii_redacted": record.is_pii_redacted,
            "description": record.description,
            "attributes": record.attributes.model_dump(),
        }

        self.client.upsert(
            collection_name=self.collection_name,
            points=[
                models.PointStruct(
                    id=item_id,
                    vector={
                        "visual_dense": visual_vec,
                        "text_dense": text_vec,
                        "dinov2": dinov2_vec,
                        "bm25_sparse": models.Document(
                            text=searchable_text,
                            model="Qdrant/bm25",
                        ),
                    },
                    payload=payload,
                )
            ],
        )
        return record

    def find_duplicate_images(
        self,
        image_bytes: bytes,
        campus_id: str,
        score_threshold: float = 0.92,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Detect near-duplicate photos via the dedicated DINOv2 vector."""
        dinov2_vec = self.dinov2.encode_image(image_bytes)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=dinov2_vec,
            using="dinov2",
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="campus_id",
                        match=models.MatchValue(value=campus_id),
                    )
                ]
            ),
            score_threshold=score_threshold,
            limit=limit,
            with_payload=True,
        )
        return [
            {"item_id": str(pt.id), "score": float(pt.score), "payload": pt.payload or {}}
            for pt in response.points
        ]

    @staticmethod
    def build_stage1_filter(request: SearchRequest) -> models.Filter:
        """Build Stage 1 hard filter: status==OPEN, category, causal timestamp, geofence."""
        min_found_timestamp = request.lost_timestamp_utc - CAUSAL_BUFFER_SECONDS
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="status",
                    match=models.MatchValue(value="OPEN"),
                ),
                models.FieldCondition(
                    key="is_pii_redacted",
                    match=models.MatchValue(value=True),
                ),
                models.FieldCondition(
                    key="category",
                    match=models.MatchValue(value=request.category),
                ),
                models.FieldCondition(
                    key="campus_id",
                    match=models.MatchValue(value=request.campus_id),
                ),
                models.FieldCondition(
                    key="event_timestamp_utc",
                    range=models.Range(gte=min_found_timestamp),
                ),
                models.FieldCondition(
                    key="geo_point",
                    geo_radius=models.GeoRadius(
                        center=models.GeoPoint(
                            lon=request.geo_point.lon,
                            lat=request.geo_point.lat,
                        ),
                        radius=request.geofence_radius_meters,
                    ),
                ),
            ]
        )

    def search_items(self, request: SearchRequest) -> SearchResponse:
        """Execute 3-stage search: hard filter -> 3-way RRF prefetch -> VLM + geo rerank."""
        stage1_filter = self.build_stage1_filter(request)

        text_query_vec = self.siglip2.encode_text(request.query_text)
        visual_query_vec = (
            self.siglip2.encode_image(request.image_bytes)
            if request.image_bytes
            else text_query_vec
        )

        prefetches = [
            models.Prefetch(
                query=visual_query_vec,
                using="visual_dense",
                filter=stage1_filter,
                limit=STAGE2_PREFETCH_LIMIT,
            ),
            models.Prefetch(
                query=text_query_vec,
                using="text_dense",
                filter=stage1_filter,
                limit=STAGE2_PREFETCH_LIMIT,
            ),
            models.Prefetch(
                query=models.Document(text=request.query_text, model="Qdrant/bm25"),
                using="bm25_sparse",
                filter=stage1_filter,
                limit=STAGE2_PREFETCH_LIMIT,
            ),
        ]

        stage2_result = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetches,
            query=models.RrfQuery(rrf=models.Rrf(weights=[1.0, 1.0, 1.0])),
            limit=STAGE2_RERANK_LIMIT,
            with_payload=True,
        )

        if not stage2_result.points:
            return SearchResponse(status="NO_MATCHES", candidates=[])

        top15_points = stage2_result.points[:STAGE2_RERANK_LIMIT]
        rerank_inputs = [
            {
                "item_id": str(pt.id),
                **(pt.payload or {}),
            }
            for pt in top15_points
        ]
        vlm_scores = self.vlm_tagger.rerank_candidates(
            query_text=request.query_text,
            candidates=rerank_inputs,
            query_image_bytes=request.image_bytes,
        )

        ranked: list[SearchCandidate] = []
        for pt in top15_points:
            item_id = str(pt.id)
            payload = pt.payload or {}
            raw_geo = payload.get("geo_point", {})
            cand_geo = GeoPoint(
                lat=float(raw_geo.get("lat", request.geo_point.lat)),
                lon=float(raw_geo.get("lon", request.geo_point.lon)),
            )
            dist_m = haversine_meters(request.geo_point, cand_geo)
            geo_affinity = compute_geo_affinity(dist_m, request.geofence_radius_meters)
            vlm_score = float(vlm_scores.get(item_id, 0.0))
            geo_boost = 0.15 * geo_affinity
            final_score = round(0.85 * vlm_score + geo_boost, 6)

            ranked.append(
                SearchCandidate(
                    item_id=item_id,
                    score=final_score,
                    rrf_score=float(pt.score),
                    vlm_score=vlm_score,
                    geo_boost=round(geo_boost, 6),
                    distance_meters=round(dist_m, 2),
                    payload=payload,
                )
            )

        ranked.sort(key=lambda c: c.score, reverse=True)
        limited = ranked[: request.limit]

        if len(limited) >= 2 and (limited[0].score - limited[1].score) <= TIE_DELTA_THRESHOLD:
            top_score = limited[0].score
            tie_ids = [c.item_id for c in limited if (top_score - c.score) <= TIE_DELTA_THRESHOLD]
            return SearchResponse(
                status="NEEDS_ATTRIBUTE_DIFFERENTIATION",
                candidates=limited,
                tie_group_ids=tie_ids,
                differentiation_prompt=(
                    "Multiple similar items matched closely. Please provide a distinguishing "
                    "mark, brand detail, or sticker/scratch description to narrow down your item."
                ),
            )

        return SearchResponse(status="MATCHES_FOUND", candidates=limited)
