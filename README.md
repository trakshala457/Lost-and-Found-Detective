# The Lost & Found Detective — Repository Governance

This repository implements **The Lost & Found Detective** on a **100% free, local/open-weight stack** (Python 3.12, FastAPI, LangGraph + PostgreSQL 16 `PostgresSaver`, Qdrant v1.18+, Ollama with `gemma4:12b` and `qwen3.5:9b`, Microsoft Presidio, and React + Vite + TypeScript).

## Non-Negotiable Rules

1. **Zero External Cloud Calls for Photos or PII**
   - **NEVER** send unredacted item photos, raw OCR text, or personally identifiable information (PII) to external cloud APIs (e.g., OpenAI, Anthropic, Google Cloud Vision/Gemini API, AWS Rekognition/Comprehend, Azure AI).
   - All vision-language inference (`gemma4:12b`), reasoning (`qwen3.5:9b`), embeddings, OCR, and NER redaction MUST execute locally via Ollama, Presidio, and local Python libraries.
   - Images passed to `gemma4:12b` or persisted for search/display MUST first pass through the local Presidio + bounding-box masking pipeline.

2. **Mandatory Quarantine Gate (`QUARANTINED_REVIEW`)**
   - Any found item classified as **`ID Card`**, **`Wallet`**, **`Financial`**, or **`Medical`** MUST immediately enter status `QUARANTINED_REVIEW`.
   - Quarantined items MUST NOT appear in claimant search results, public listings, or automated matching responses until an authorized staff member explicitly approves release through the LangGraph HITL `interrupt()` workflow.

3. **Strict Vault Answer Isolation**
   - Ground-truth vault verification answers (e.g., hidden serial numbers, cardholder details, lockscreen descriptions, inside-pocket contents) MUST NEVER be included in any claimant-facing LLM prompt, system message, retrieval context, or HTTP response.
   - Claimant verification must score claimant-submitted answers against PostgreSQL vault records in an isolated server-side step.

4. **Mandatory Verification Before Completion**
   - Before marking any Python task or edit complete, run:
     ```bash
     ruff check .
     pytest -q
     ```
   - Both commands must exit `0` without skipped security/privacy assertions.

## Architecture & Skill Routing

- `/backend` — FastAPI service, Presidio redactor, Qdrant hybrid store, LangGraph HITL graph (`PostgresSaver`)
- `/frontend` — React + Vite + TypeScript claimant and staff HITL consoles
- `/evals` — Offline privacy, quarantine, vault-leakage, and retrieval evaluation suite
- `/deploy` — Container init scripts and deployment configuration
- Consult `.agents/skills/` for specialized procedures (`qdrant-hybrid-schema`, `presidio-id-redactor`, `langgraph-hitl-flow`, `eval-runner`).
