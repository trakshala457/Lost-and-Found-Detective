"""5-node LangGraph claim & recovery engine backed by PostgresSaver checkpointing."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agents.custody_qr import NotificationDispatcher, QRTokenService
from app.agents.schemas import ClaimState
from app.agents.vault_and_ledger import CustodyLedgerRepository
from app.agents.verifier import BlindGrader, ChallengeGenerator
from app.privacy.presidio_redactor import LocalPresidioRedactor
from app.privacy.quarantine import MANDATORY_QUARANTINE_CATEGORIES

NODE_INTAKE_TRIAGE = "Intake_Triage"
NODE_PRIVACY_REDACTION = "Privacy_Redaction"
NODE_SPATIOTEMPORAL_MATCHER = "Spatiotemporal_Matcher"
NODE_OWNERSHIP_VERIFIER = "Ownership_Verifier"
NODE_NOTIFICATION_CUSTODY = "Notification_Custody"


@contextmanager
def open_postgres_checkpointer(database_url: str) -> Iterator[Any]:
    """Open and initialize a PostgreSQL 16 PostgresSaver checkpointer."""
    from langgraph.checkpoint.postgres import PostgresSaver

    with PostgresSaver.from_conn_string(database_url) as checkpointer:
        checkpointer.setup()
        yield checkpointer


def build_claim_recovery_graph(
    *,
    checkpointer: BaseCheckpointSaver[Any],
    ledger: CustodyLedgerRepository,
    challenge_generator: ChallengeGenerator,
    blind_grader: BlindGrader,
    qr_service: QRTokenService,
    notifier: NotificationDispatcher,
    redactor: LocalPresidioRedactor | None = None,
    matcher_fn: Callable[[ClaimState], list[str]] | None = None,
) -> Any:
    """Compile the 5-node claim & recovery StateGraph with persistent checkpointing."""
    text_redactor = redactor or LocalPresidioRedactor()

    def intake_triage(state: ClaimState) -> dict[str, Any]:
        category = state.get("category", "General")
        quarantined = category in MANDATORY_QUARANTINE_CATEGORIES
        ledger.append_event(
            ticket_id=state["ticket_id"],
            item_id=state["item_id"],
            event_type="SUBMITTED",
            actor_id=state.get("claimant_id", "finder"),
            details={"category": category},
        )
        return {
            "quarantined": quarantined,
            "status": "QUARANTINED_REVIEW" if quarantined else "OPEN",
        }

    def privacy_redaction(state: ClaimState) -> dict[str, Any]:
        raw_note = state.get("intake_note", "")
        redacted_note, _ = text_redactor.redact_text(raw_note)
        ledger.append_event(
            ticket_id=state["ticket_id"],
            item_id=state["item_id"],
            event_type="RECEIVED_AT_DESK",
            actor_id="privacy-redactor",
            details={"quarantined": bool(state.get("quarantined"))},
        )
        if state.get("quarantined"):
            decision = interrupt(
                {
                    "gate": "QUARANTINED_REVIEW",
                    "ticket_id": state["ticket_id"],
                    "item_id": state["item_id"],
                    "category": state.get("category"),
                }
            )
            if not isinstance(decision, dict) or not decision.get("staff_approved"):
                return {
                    "redacted_summary": redacted_note,
                    "status": "REJECTED",
                    "quarantined": True,
                }
        return {
            "redacted_summary": redacted_note,
            "quarantined": False,
            "status": "OPEN",
        }

    def route_after_redaction(state: ClaimState) -> str:
        if state.get("status") == "REJECTED":
            return END
        return NODE_SPATIOTEMPORAL_MATCHER

    def spatiotemporal_matcher(state: ClaimState) -> dict[str, Any]:
        if matcher_fn is not None:
            matched_ids = matcher_fn(state)
        else:
            matched_ids = state.get("matched_item_ids") or [state["item_id"]]
        primary_item = matched_ids[0] if matched_ids else state["item_id"]
        return {
            "matched_item_ids": matched_ids,
            "item_id": primary_item,
            "status": "AWAITING_CLAIMANT_PROOF",
        }

    def ownership_verifier(state: ClaimState) -> dict[str, Any]:
        item_id = state["item_id"]
        questions, field_keys, claimant_prompt = challenge_generator.generate_challenges(
            item_id=item_id,
            redacted_summary=state.get("redacted_summary", ""),
        )
        resume_payload = interrupt(
            {
                "gate": "OWNERSHIP_VERIFICATION",
                "ticket_id": state["ticket_id"],
                "item_id": item_id,
                "challenge_questions": questions,
                "claimant_chat_prompt": claimant_prompt,
            }
        )
        claimant_reply = (
            str(resume_payload.get("claimant_reply", ""))
            if isinstance(resume_payload, dict)
            else str(resume_payload)
        )
        grade = blind_grader.grade(
            item_id=item_id,
            claimant_reply=claimant_reply,
            challenge_field_keys=field_keys,
        )

        if grade.passed:
            ledger.append_event(
                ticket_id=state["ticket_id"],
                item_id=item_id,
                event_type="CLAIM_VERIFIED",
                actor_id=state.get("claimant_id", "claimant"),
                details={"score": grade.score, "matched_fields": grade.matched_fields},
            )
            return {
                "challenge_questions": questions,
                "challenge_field_keys": field_keys,
                "claimant_chat_prompt": claimant_prompt,
                "claimant_reply": claimant_reply,
                "verification_passed": True,
                "verification_score": grade.score,
                "injection_detected": grade.injection_detected,
                "status": "VERIFIED",
            }

        return {
            "challenge_questions": questions,
            "challenge_field_keys": field_keys,
            "claimant_chat_prompt": claimant_prompt,
            "claimant_reply": claimant_reply,
            "verification_passed": False,
            "verification_score": grade.score,
            "injection_detected": grade.injection_detected,
            "status": "FAILED_VERIFICATION",
        }

    def route_after_verification(state: ClaimState) -> str:
        if state.get("verification_passed"):
            return NODE_NOTIFICATION_CUSTODY
        return END

    def notification_custody(state: ClaimState) -> dict[str, Any]:
        token = qr_service.issue_token(
            ticket_id=state["ticket_id"],
            item_id=state["item_id"],
            claimant_id=state.get("claimant_id", "claimant"),
        )
        sent = notifier.send_recovery_qr(
            recipient_email=state.get("claimant_email", "claimant@campus.local"),
            ticket_id=state["ticket_id"],
            item_id=state["item_id"],
            qr_token=token,
        )
        return {
            "qr_token": token,
            "notification_sent": sent,
            "status": "VERIFIED",
        }

    builder = StateGraph(ClaimState)
    builder.add_node(NODE_INTAKE_TRIAGE, intake_triage)
    builder.add_node(NODE_PRIVACY_REDACTION, privacy_redaction)
    builder.add_node(NODE_SPATIOTEMPORAL_MATCHER, spatiotemporal_matcher)
    builder.add_node(NODE_OWNERSHIP_VERIFIER, ownership_verifier)
    builder.add_node(NODE_NOTIFICATION_CUSTODY, notification_custody)

    builder.add_edge(START, NODE_INTAKE_TRIAGE)
    builder.add_edge(NODE_INTAKE_TRIAGE, NODE_PRIVACY_REDACTION)
    builder.add_conditional_edges(
        NODE_PRIVACY_REDACTION,
        route_after_redaction,
        {NODE_SPATIOTEMPORAL_MATCHER: NODE_SPATIOTEMPORAL_MATCHER, END: END},
    )
    builder.add_edge(NODE_SPATIOTEMPORAL_MATCHER, NODE_OWNERSHIP_VERIFIER)
    builder.add_conditional_edges(
        NODE_OWNERSHIP_VERIFIER,
        route_after_verification,
        {NODE_NOTIFICATION_CUSTODY: NODE_NOTIFICATION_CUSTODY, END: END},
    )
    builder.add_edge(NODE_NOTIFICATION_CUSTODY, END)

    return builder.compile(checkpointer=checkpointer)
