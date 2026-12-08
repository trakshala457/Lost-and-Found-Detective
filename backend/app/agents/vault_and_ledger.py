"""PostgreSQL repositories (and in-memory equivalents) for vault secrets & custody_ledger."""

from __future__ import annotations

import uuid
from typing import Any, Protocol

from app.agents.schemas import CustodyEventType, CustodyLedgerEntry, VaultSecrets

POSTGRES_DDL = """
CREATE TABLE IF NOT EXISTS item_vault_secrets (
    item_id TEXT PRIMARY KEY,
    sticker_motif TEXT,
    card_last4 TEXT,
    lockscreen_description TEXT,
    serial_last4 TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS custody_ledger (
    event_id TEXT PRIMARY KEY,
    ticket_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (
        event_type IN ('SUBMITTED', 'RECEIVED_AT_DESK', 'CLAIM_VERIFIED', 'HANDED_OVER')
    ),
    actor_id TEXT NOT NULL,
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS recovery_tickets (
    ticket_id TEXT PRIMARY KEY,
    item_id TEXT NOT NULL,
    status TEXT NOT NULL,
    consumed_jti TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


class VaultRepository(Protocol):
    """Protocol for reading hidden vault attributes (never exposed to claimant LLM)."""

    def get_secrets(self, item_id: str) -> VaultSecrets | None:
        """Fetch ground-truth vault attributes for an item."""


class CustodyLedgerRepository(Protocol):
    """Append-only custody ledger & atomic ticket closure protocol."""

    def append_event(
        self,
        *,
        ticket_id: str,
        item_id: str,
        event_type: CustodyEventType,
        actor_id: str,
        details: dict[str, Any] | None = None,
    ) -> CustodyLedgerEntry:
        """Append an immutable custody event."""

    def list_events(self, ticket_id: str) -> list[CustodyLedgerEntry]:
        """Return ordered custody events for a ticket."""

    def mark_ticket_recovered(
        self,
        *,
        ticket_id: str,
        item_id: str,
        jti: str,
        staff_id: str,
    ) -> CustodyLedgerEntry:
        """Atomically consume QR jti, close ticket as RECOVERED, and append HANDED_OVER."""


class InMemoryVaultRepository:
    """In-memory VaultRepository for unit tests and local dev without Postgres."""

    def __init__(self, records: dict[str, VaultSecrets] | None = None) -> None:
        self._records: dict[str, VaultSecrets] = dict(records or {})

    def put_secrets(self, secrets: VaultSecrets) -> None:
        self._records[secrets.item_id] = secrets

    def get_secrets(self, item_id: str) -> VaultSecrets | None:
        return self._records.get(item_id)


class InMemoryCustodyLedger:
    """Append-only in-memory custody ledger with atomic single-use QR ticket closure."""

    def __init__(self) -> None:
        self._events: list[CustodyLedgerEntry] = []
        self._ticket_status: dict[str, str] = {}
        self._consumed_jtis: set[str] = set()

    def append_event(
        self,
        *,
        ticket_id: str,
        item_id: str,
        event_type: CustodyEventType,
        actor_id: str,
        details: dict[str, Any] | None = None,
    ) -> CustodyLedgerEntry:
        entry = CustodyLedgerEntry(
            event_id=str(uuid.uuid4()),
            ticket_id=ticket_id,
            item_id=item_id,
            event_type=event_type,
            actor_id=actor_id,
            details=details or {},
        )
        self._events.append(entry)
        self._ticket_status.setdefault(ticket_id, "OPEN")
        return entry

    def list_events(self, ticket_id: str) -> list[CustodyLedgerEntry]:
        return [e for e in self._events if e.ticket_id == ticket_id]

    def get_ticket_status(self, ticket_id: str) -> str:
        return self._ticket_status.get(ticket_id, "OPEN")

    def mark_ticket_recovered(
        self,
        *,
        ticket_id: str,
        item_id: str,
        jti: str,
        staff_id: str,
    ) -> CustodyLedgerEntry:
        if jti in self._consumed_jtis or self._ticket_status.get(ticket_id) == "RECOVERED":
            raise ValueError(f"Ticket '{ticket_id}' or QR token '{jti}' already consumed.")
        self._consumed_jtis.add(jti)
        self._ticket_status[ticket_id] = "RECOVERED"
        return self.append_event(
            ticket_id=ticket_id,
            item_id=item_id,
            event_type="HANDED_OVER",
            actor_id=staff_id,
            details={"qr_jti": jti, "ticket_status": "RECOVERED"},
        )


class PostgresVaultRepository:
    """PostgreSQL 16 implementation of VaultRepository using psycopg."""

    def __init__(self, conninfo: str) -> None:
        self.conninfo = conninfo

    def get_secrets(self, item_id: str) -> VaultSecrets | None:
        import psycopg

        with psycopg.connect(self.conninfo) as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT item_id, sticker_motif, card_last4, lockscreen_description, serial_last4
                FROM item_vault_secrets
                WHERE item_id = %s
                """,
                (item_id,),
            )
            row = cur.fetchone()
        if not row:
            return None
        return VaultSecrets(
            item_id=row[0],
            sticker_motif=row[1],
            card_last4=row[2],
            lockscreen_description=row[3],
            serial_last4=row[4],
        )


class PostgresCustodyLedger:
    """PostgreSQL 16 append-only custody_ledger + atomic QR ticket closure."""

    def __init__(self, conninfo: str) -> None:
        self.conninfo = conninfo

    def ensure_schema(self) -> None:
        import psycopg

        with psycopg.connect(self.conninfo) as conn:
            conn.execute(POSTGRES_DDL)
            conn.commit()

    def append_event(
        self,
        *,
        ticket_id: str,
        item_id: str,
        event_type: CustodyEventType,
        actor_id: str,
        details: dict[str, Any] | None = None,
    ) -> CustodyLedgerEntry:
        import json

        import psycopg

        entry = CustodyLedgerEntry(
            event_id=str(uuid.uuid4()),
            ticket_id=ticket_id,
            item_id=item_id,
            event_type=event_type,
            actor_id=actor_id,
            details=details or {},
        )
        with psycopg.connect(self.conninfo) as conn:
            conn.execute(
                """
                INSERT INTO custody_ledger (
                    event_id, ticket_id, item_id, event_type, actor_id, details, created_at_utc
                ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s)
                """,
                (
                    entry.event_id,
                    entry.ticket_id,
                    entry.item_id,
                    entry.event_type,
                    entry.actor_id,
                    json.dumps(entry.details),
                    entry.created_at_utc,
                ),
            )
            conn.commit()
        return entry

    def list_events(self, ticket_id: str) -> list[CustodyLedgerEntry]:
        import psycopg

        with psycopg.connect(self.conninfo) as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT event_id, ticket_id, item_id, event_type, actor_id, details, created_at_utc
                FROM custody_ledger
                WHERE ticket_id = %s
                ORDER BY created_at_utc ASC
                """,
                (ticket_id,),
            )
            rows = cur.fetchall()
        return [
            CustodyLedgerEntry(
                event_id=r[0],
                ticket_id=r[1],
                item_id=r[2],
                event_type=r[3],
                actor_id=r[4],
                details=r[5] or {},
                created_at_utc=r[6],
            )
            for r in rows
        ]

    def mark_ticket_recovered(
        self,
        *,
        ticket_id: str,
        item_id: str,
        jti: str,
        staff_id: str,
    ) -> CustodyLedgerEntry:
        import json

        import psycopg

        entry = CustodyLedgerEntry(
            event_id=str(uuid.uuid4()),
            ticket_id=ticket_id,
            item_id=item_id,
            event_type="HANDED_OVER",
            actor_id=staff_id,
            details={"qr_jti": jti, "ticket_status": "RECOVERED"},
        )
        with psycopg.connect(self.conninfo) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT status, consumed_jti FROM recovery_tickets
                    WHERE ticket_id = %s FOR UPDATE
                    """,
                    (ticket_id,),
                )
                row = cur.fetchone()
                if row and (row[0] == "RECOVERED" or row[1] == jti):
                    raise ValueError(f"Ticket '{ticket_id}' already recovered or QR reused.")
                cur.execute(
                    """
                    INSERT INTO recovery_tickets (ticket_id, item_id, status, consumed_jti)
                    VALUES (%s, %s, 'RECOVERED', %s)
                    ON CONFLICT (ticket_id) DO UPDATE
                    SET status = 'RECOVERED', consumed_jti = EXCLUDED.consumed_jti,
                        updated_at = NOW()
                    """,
                    (ticket_id, item_id, jti),
                )
                cur.execute(
                    """
                    INSERT INTO custody_ledger (
                        event_id, ticket_id, item_id, event_type, actor_id, details, created_at_utc
                    ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s)
                    """,
                    (
                        entry.event_id,
                        entry.ticket_id,
                        entry.item_id,
                        entry.event_type,
                        entry.actor_id,
                        json.dumps(entry.details),
                        entry.created_at_utc,
                    ),
                )
            conn.commit()
        return entry
