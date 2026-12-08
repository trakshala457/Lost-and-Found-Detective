"""FastAPI router for atomic QR pickup recovery (`POST /api/recovery/scan-qr`)."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import APIRouter, Depends, HTTPException

from app.agents.custody_qr import QRTokenService
from app.agents.schemas import ScanQRRequest, ScanQRResponse
from app.agents.vault_and_ledger import CustodyLedgerRepository


def create_recovery_router(
    get_ledger: Callable[[], CustodyLedgerRepository],
    get_qr_service: Callable[[], QRTokenService],
) -> APIRouter:
    """Create FastAPI router for QR recovery scanning and custody closure."""
    router = APIRouter(prefix="/api/recovery", tags=["recovery"])

    @router.post("/scan-qr", response_model=ScanQRResponse)
    def scan_qr_and_recover(
        payload: ScanQRRequest,
        ledger: CustodyLedgerRepository = Depends(get_ledger),  # noqa: B008
        qr_service: QRTokenService = Depends(get_qr_service),  # noqa: B008
    ) -> ScanQRResponse:
        """Verify single-use HMAC QR token and atomically close ticket as RECOVERED."""
        try:
            claims = qr_service.verify_token(payload.token)
        except ValueError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

        try:
            entry = ledger.mark_ticket_recovered(
                ticket_id=claims.ticket_id,
                item_id=claims.item_id,
                jti=claims.jti,
                staff_id=payload.staff_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        return ScanQRResponse(
            ticket_id=claims.ticket_id,
            item_id=claims.item_id,
            status="RECOVERED",
            ledger_event=entry,
        )

    return router
