---
name: qdrant-hybrid-schema
description: >-
  Use this skill when designing, initializing, indexing, or querying the Qdrant v1.18+
  hybrid dense+sparse vector collection (`lost_found_items`), payload indexes, RRF
  fusion queries, or quarantine search filters.
  Do NOT use for PostgreSQL schemas/checkpoints, LangGraph HITL workflows, PII/image
  redaction, or running offline eval suites.
---

# Qdrant Hybrid Schema (`qdrant-hybrid-schema`)

Manages hybrid semantic + lexical search over redacted Lost & Found items using **Qdrant v1.18+** and local embeddings (no cloud vector or embedding APIs).

## Negative Triggers (Do NOT Use When)
- Defining relational tables, vault secret storage, or `PostgresSaver` checkpoints (use `langgraph-hitl-flow`).
- Redacting PII from text or masking sensitive bounding boxes in photos (use `presidio-id-redactor`).
- Running `/evals` benchmark suites or `pytest` verification (use `eval-runner`).

## Collection & Vector Spec (`lost_found_items`)
- **Named Dense Vector**: `dense` — Cosine distance, matching local `fastembed` model dimension (e.g., `384` for `BAAI/bge-small-en-v1.5` or `1024` for `BAAI/bge-m3`).
- **Named Sparse Vector**: `bm25` — `SparseVectorParams(modifier=Modifier.IDF)` generated locally via `fastembed` (`Qdrant/bm25`).
- **Required Payload Fields & Indexes**:
  - `status` (`keyword`): `INDEXED` | `QUARANTINED_REVIEW` | `CLAIMED` | `ARCHIVED`
  - `category` (`keyword`): item category (e.g., `Electronics`, `Keys`, `ID Card`, `Wallet`, `Financial`, `Medical`)
  - `quarantined` (`bool`): `true` when held for staff approval
  - `location_zone` (`keyword`): intake zone / building
  - `found_at` (`datetime`): ISO-8601 timestamp
  - `redacted_summary` (`text`): sanitized public description (zero raw PII, zero vault answers)

## Mandatory Safety Rules
1. **Never index vault verification answers** into Qdrant payloads or vector text.
2. **Never index unredacted PII** (names, ID numbers, card numbers, phone/email) into Qdrant.
3. **Always enforce quarantine exclusion** in claimant-facing `query_points` filters:
   - `must`: `[FieldCondition(key="status", match=MatchValue(value="INDEXED")), FieldCondition(key="quarantined", match=MatchValue(value=False))]`
4. Use `Prefetch` on both `dense` and `bm25` combined with `FusionQuery(fusion=Fusion.RRF)`.

## Verification
- Confirm collection exists via `GET http://localhost:6333/collections/lost_found_items`.
- Run `ruff check .` and `pytest -q` after modifying Qdrant schema or query code.
