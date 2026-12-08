---
name: langgraph-hitl-flow
description: >-
  Use this skill when implementing or modifying the LangGraph `StateGraph`, PostgreSQL 16
  `PostgresSaver` checkpointer, staff `interrupt()` / `Command(resume=...)` quarantine gates,
  or vault-isolated claim verification transitions.
  Do NOT use for Qdrant collection schemas, Presidio OCR/image masking internals, frontend
  component styling, or offline eval runner scripts.
---

# LangGraph HITL & Quarantine Flow (`langgraph-hitl-flow`)

Orchestrates stateful Lost & Found intake, mandatory `QUARANTINED_REVIEW` staff approval, and blind vault-verified claim resolution backed by PostgreSQL 16 `PostgresSaver`.

## Negative Triggers (Do NOT Use When)
- Designing Qdrant vector dimensions, BM25 sparse configs, or RRF filters (use `qdrant-hybrid-schema`).
- Writing Presidio recognizers or OpenCV/Pillow bounding-box masking (use `presidio-id-redactor`).
- Running `/evals` benchmark suites (use `eval-runner`).

## Graph Topology & Checkpointing
- **Checkpointer**: `PostgresSaver` (`langgraph-checkpoint-postgres`) connected to PostgreSQL 16 (`DATABASE_URL`), initialized with `.setup()` on startup, keyed by deterministic `thread_id`.
- **State Contract (`DetectiveState`)**:
  - `thread_id`, `item_id`, `category`, `status` (`INGESTED` | `QUARANTINED_REVIEW` | `INDEXED` | `CLAIM_PENDING` | `APPROVED` | `REJECTED`)
  - `redacted_image_path`, `redacted_note`, `public_attributes`, `vault_question` (never `vault_answer` in claimant-facing nodes!)
  - `quarantine_reason`, `staff_decision`
- **Mandatory HITL Gates (`langgraph.types.interrupt`)**:
  1. **Quarantine Gate**: If `category` is in `{"ID Card", "Wallet", "Financial", "Medical"}` or `quarantined=True`, set `status="QUARANTINED_REVIEW"` and call `interrupt({...})`. Only resume on explicit staff `Command(resume={"approved": True/False, "staff_id": ...})`.
  2. **Claim Handoff Gate**: After server-side vault comparison passes, call `interrupt({...})` for final staff release confirmation.

## Vault Answer Isolation Invariant
- Ground-truth vault answers live exclusively in PostgreSQL table `item_vault_secrets`.
- **NEVER** load `vault_answer` into any state field or prompt passed to a claimant-facing `qwen3.5:9b` call.
- Compare claimant answers against `item_vault_secrets` in an isolated backend verification node (deterministic normalization + isolated `qwen3.5:9b` rubric check that outputs only `match_score` and `verdict`, never echoing secrets).

## Verification
- Test interrupt/resume round-trips with `PostgresSaver` (or unit checkpointer mock) and assert quarantined items never reach `INDEXED` without staff resume.
- Run `ruff check .` and `pytest -q`.
