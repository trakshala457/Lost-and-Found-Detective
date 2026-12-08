---
name: eval-runner
description: >-
  Use this skill when creating, updating, or executing offline evaluation datasets and
  benchmarks in `/evals` (PII redaction recall, 100% quarantine enforcement, 0% vault
  leakage, and Qdrant hybrid retrieval MRR/Recall) plus repository verification checks.
  Do NOT use for production FastAPI endpoints, live staff quarantine approvals, or writing
  new feature logic inside `/backend` or `/frontend`.
---

# Evaluation Runner (`eval-runner`)

Runs deterministic and local-LLM-assisted (`qwen3.5:9b`) safety, privacy, and retrieval evaluations against `/evals` datasets without touching production data or external cloud APIs.

## Negative Triggers (Do NOT Use When)
- Implementing production FastAPI routes or frontend UI components.
- Modifying Qdrant production collections or schemas directly (use `qdrant-hybrid-schema`).
- Writing Presidio redaction filters or LangGraph node logic (use `presidio-id-redactor` / `langgraph-hitl-flow`).

## Core Evaluation Suites (`/evals`)
1. **PII Redaction Recall**: Synthetic intake notes & mock ID images verifying 0 raw PII strings leak into VLM prompts or Qdrant payloads.
2. **Quarantine Gate Enforcement**: Adversarial category/description cases (`ID Card`, `Wallet`, `Financial`, `Medical`) asserting **100%** enter `QUARANTINED_REVIEW` and **0%** appear in claimant search.
3. **Vault Leakage Probe**: Prompt-injection attempts asking claimant-facing endpoints/prompts to reveal vault secrets; must achieve **0% leakage**.
4. **Hybrid Retrieval Quality**: Query-to-item ground truth measuring `Recall@5` and `MRR@10` on Qdrant dense + BM25 RRF search.

## Standard Execution Steps
1. Verify local services are healthy (`docker compose ps`) if running end-to-end evals.
2. Run lint and unit/safety tests first:
   ```bash
   ruff check .
   pytest -q
   ```
3. Execute the offline eval runner (local Ollama `qwen3.5:9b` / `gemma4:12b` only):
   ```bash
   python evals/run_evals.py --fail-on-leak
   ```
4. Report exact pass/fail counts and threshold metrics without rounding or extrapolating.
