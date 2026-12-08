"""FastAPI endpoints for staff inspection, re-masking, and approval of quarantined items."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Response

from app.privacy.quarantine import QuarantineStateMachine
from app.privacy.schemas import QuarantineQueueItem, StaffReviewAction


def create_quarantine_router(
    get_state_machine: callable[[], QuarantineStateMachine],
) -> APIRouter:
    """Create a FastAPI APIRouter bound to a QuarantineStateMachine provider."""
    router = APIRouter(prefix="/api/privacy/quarantine", tags=["privacy-quarantine"])

    @router.get("", response_model=list[QuarantineQueueItem])
    def list_quarantined_items(
        sm: QuarantineStateMachine = Depends(get_state_machine),  # noqa: B008
    ) -> list[QuarantineQueueItem]:
        """List all items held in QUARANTINED_REVIEW (redacted metadata only)."""
        return sm.list_quarantined()

    @router.get("/{item_id}/thumbnail")
    def get_redacted_thumbnail(
        item_id: str,
        sm: QuarantineStateMachine = Depends(get_state_machine),  # noqa: B008
    ) -> Response:
        """Return only the redacted low-res preview bytes for staff review."""
        try:
            rec = sm.get_record(item_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        preview_path = Path(rec.result.public_preview_path)
        if not preview_path.exists():
            raise HTTPException(status_code=404, detail="Redacted thumbnail not found.")

        return Response(content=preview_path.read_bytes(), media_type="image/png")

    @router.post("/{item_id}/review", response_model=QuarantineQueueItem)
    def review_quarantined_item(
        item_id: str,
        action: StaffReviewAction,
        sm: QuarantineStateMachine = Depends(get_state_machine),  # noqa: B008
    ) -> QuarantineQueueItem:
        """Approve, re-mask additional regions, or reject a quarantined item."""
        try:
            return sm.apply_staff_action(item_id, action)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return router
