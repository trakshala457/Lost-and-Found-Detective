"""Single-use, time-bounded HMAC-signed QR recovery tokens and notifications."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import smtplib
import time
import uuid
from dataclasses import dataclass, field
from email.message import EmailMessage
from typing import Protocol


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


@dataclass(frozen=True)
class QRTokenClaims:
    """Decoded claims of a verified single-use recovery QR token."""

    ticket_id: str
    item_id: str
    claimant_id: str
    jti: str
    exp: int


class QRTokenService:
    """Issues and verifies single-use, time-bounded HMAC-SHA256 QR tokens."""

    def __init__(
        self,
        secret_key: str | None = None,
        ttl_seconds: int = 86400,
    ) -> None:
        raw_secret = secret_key or os.getenv("QR_HMAC_SECRET", "local-dev-qr-hmac-secret-change-me")
        self._secret = raw_secret.encode("utf-8")
        self.ttl_seconds = ttl_seconds

    def issue_token(
        self,
        *,
        ticket_id: str,
        item_id: str,
        claimant_id: str,
        now_ts: int | None = None,
    ) -> str:
        """Create a compact `<payload_b64>.<sig_b64>` HMAC-SHA256 recovery token."""
        issued_at = int(time.time()) if now_ts is None else int(now_ts)
        claims = {
            "ticket_id": ticket_id,
            "item_id": item_id,
            "claimant_id": claimant_id,
            "jti": uuid.uuid4().hex,
            "exp": issued_at + self.ttl_seconds,
        }
        payload_b64 = _b64url_encode(
            json.dumps(claims, separators=(",", ":"), sort_keys=True).encode("utf-8")
        )
        sig = hmac.new(self._secret, payload_b64.encode("ascii"), hashlib.sha256).digest()
        return f"{payload_b64}.{_b64url_encode(sig)}"

    def verify_token(self, token: str, now_ts: int | None = None) -> QRTokenClaims:
        """Verify HMAC signature and expiration; raises ValueError if invalid/expired."""
        if "." not in token:
            raise ValueError("Malformed QR token.")
        payload_b64, sig_b64 = token.split(".", 1)
        expected_sig = hmac.new(
            self._secret, payload_b64.encode("ascii"), hashlib.sha256
        ).digest()
        try:
            provided_sig = _b64url_decode(sig_b64)
        except Exception as exc:
            raise ValueError("Invalid QR signature encoding.") from exc

        if not hmac.compare_digest(expected_sig, provided_sig):
            raise ValueError("Invalid QR token signature.")

        try:
            claims_dict = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
            claims = QRTokenClaims(
                ticket_id=str(claims_dict["ticket_id"]),
                item_id=str(claims_dict["item_id"]),
                claimant_id=str(claims_dict["claimant_id"]),
                jti=str(claims_dict["jti"]),
                exp=int(claims_dict["exp"]),
            )
        except Exception as exc:
            raise ValueError("Corrupted QR token payload.") from exc

        current_ts = int(time.time()) if now_ts is None else int(now_ts)
        if current_ts > claims.exp:
            raise ValueError("QR token has expired.")
        return claims


class NotificationDispatcher(Protocol):
    """Protocol for dispatching claim approval + QR pickup notifications."""

    def send_recovery_qr(
        self,
        *,
        recipient_email: str,
        ticket_id: str,
        item_id: str,
        qr_token: str,
    ) -> bool:
        """Send recovery QR notification to claimant."""


@dataclass
class MockNotificationDispatcher:
    """In-memory notification sink for local dev and unit tests."""

    sent_messages: list[dict[str, str]] = field(default_factory=list)

    def send_recovery_qr(
        self,
        *,
        recipient_email: str,
        ticket_id: str,
        item_id: str,
        qr_token: str,
    ) -> bool:
        self.sent_messages.append(
            {
                "recipient_email": recipient_email,
                "ticket_id": ticket_id,
                "item_id": item_id,
                "qr_token": qr_token,
            }
        )
        return True


class SMTPNotificationDispatcher:
    """Local SMTP notification dispatcher."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 1025,
        sender: str = "lost-found@campus.local",
    ) -> None:
        self.host = host
        self.port = port
        self.sender = sender

    def send_recovery_qr(
        self,
        *,
        recipient_email: str,
        ticket_id: str,
        item_id: str,
        qr_token: str,
    ) -> bool:
        msg = EmailMessage()
        msg["Subject"] = f"Lost & Found Claim Approved — Ticket {ticket_id}"
        msg["From"] = self.sender
        msg["To"] = recipient_email
        msg.set_content(
            f"Your claim for item {item_id} has been verified.\n"
            f"Present this single-use QR pickup token at the desk:\n{qr_token}\n"
        )
        with smtplib.SMTP(self.host, self.port, timeout=10) as smtp:
            smtp.send_message(msg)
        return True
