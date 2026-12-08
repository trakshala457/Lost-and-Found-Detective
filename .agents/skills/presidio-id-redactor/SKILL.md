---
name: presidio-id-redactor
description: >-
  Use this skill when building or updating local text PII anonymization, OCR-assisted
  bounding-box masking on found-item photos, or automatic `QUARANTINED_REVIEW` tagging
  for ID Card, Wallet, Financial, and Medical items using Microsoft Presidio and local tools.
  Do NOT use for external cloud DLP/vision APIs, Qdrant hybrid vector queries, LangGraph
  checkpointer setup, or claimant verification prompts.
---

# Presidio ID & Photo Redactor (`presidio-id-redactor`)

Enforces zero-cloud-leakage local redaction of both intake text and found-item images before any vision-language analysis (`gemma4:12b`) or vector indexing.

## Negative Triggers (Do NOT Use When)
- Calling any external cloud vision, OCR, or DLP service (strictly forbidden by `GEMINI.md`).
- Configuring Qdrant dense/sparse indexes or RRF search queries (use `qdrant-hybrid-schema`).
- Implementing LangGraph `interrupt()` or `PostgresSaver` checkpointing (use `langgraph-hitl-flow`).
- Executing offline evaluation benchmarks (use `eval-runner`).

## Redaction Pipeline Steps
1. **Local Text NER (`Presidio`)**:
   - Initialize `AnalyzerEngine` (local spaCy model, e.g., `en_core_web_sm`) and `AnonymizerEngine`.
   - Add custom `PatternRecognizer` entities for campus/employee IDs, license numbers, passport/MRZ lines, and payment PAN formats.
   - Replace detected entities with typed placeholders (`<PERSON>`, `<PHONE_NUMBER>`, `<ID_NUMBER>`, `<CREDIT_CARD>`, `<MEDICAL_LICENSE>`).
2. **Local Image Bounding-Box Masking**:
   - Run local OCR (e.g., RapidOCR / Tesseract) on the uploaded photo to obtain word bounding boxes.
   - Score extracted OCR spans through `AnalyzerEngine`; draw opaque black/blurred masks (`cv2.rectangle` / `Pillow`) over every PII bounding box plus detected face/barcode regions.
   - Save the masked derivative separately; **only the masked image** may be passed to `gemma4:12b` or returned to non-staff UI views.
3. **Quarantine Trigger**:
   - If detected entities include government/campus IDs, financial instruments, or medical identifiers—or classifier labels the item `ID Card`, `Wallet`, `Financial`, or `Medical`—set `status = "QUARANTINED_REVIEW"` and `quarantined = True`.

## Verification
- Test with synthetic mock ID/wallet/medical inputs and assert zero raw PII strings survive in redacted outputs or VLM payloads.
- Run `ruff check .` and `pytest -q`.
