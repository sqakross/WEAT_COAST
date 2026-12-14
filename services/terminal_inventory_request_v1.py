
"""Bounded scanner inventory requests.

No scanner commands or fingerprint mutations.
Caller owns authentication and transaction boundaries.
"""

import uuid

REQUEST_TTL = 120

SCHEMA = """
CREATE TABLE wccr_terminal_inventory_request_v1 (
    request_id TEXT PRIMARY KEY,
    terminal_id INTEGER NOT NULL CHECK(terminal_id > 0),
    actor_id INTEGER NOT NULL CHECK(actor_id > 0),
    created_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    completed_at INTEGER,
    snapshot_request_id TEXT,
    CHECK(expires_at = created_at + 120),
    CHECK(
        (completed_at IS NULL AND snapshot_request_id IS NULL)
        OR
        (completed_at IS NOT NULL AND snapshot_request_id IS NOT NULL)
    )
)
"""

def _positive(value):
    if type(value) is not int or value <= 0:
        raise ValueError("Invalid positive integer")
    return value

def _transaction(db):
    if not db.in_transaction:
        raise RuntimeError("Transaction required")

def install_schema(db):
    _transaction(db)
    db.execute(SCHEMA)
    db.execute("""
        CREATE INDEX ix_wccr_inventory_request_terminal_v1
        ON wccr_terminal_inventory_request_v1(
            terminal_id, expires_at, completed_at
        )
    """)

def pending(db, *, terminal_id, now):
    _positive(terminal_id)
    _positive(now)

    row = db.execute("""
        SELECT request_id, terminal_id, actor_id,
               created_at, expires_at
        FROM wccr_terminal_inventory_request_v1
        WHERE terminal_id=?
          AND created_at<=?
          AND expires_at>?
          AND completed_at IS NULL
        ORDER BY created_at DESC
        LIMIT 1
    """, (terminal_id, now, now)).fetchone()

    if row is None:
        return None

    return dict(zip((
        "request_id", "terminal_id", "actor_id",
        "created_at", "expires_at"
    ), row))

def request_inventory(db, *, terminal_id, actor_id, now):
    _transaction(db)
    _positive(terminal_id)
    _positive(actor_id)
    _positive(now)

    existing = pending(
        db, terminal_id=terminal_id, now=now
    )

    if existing is not None:
        return existing

    request_id = str(uuid.uuid4())

    db.execute("""
        INSERT INTO wccr_terminal_inventory_request_v1 (
            request_id, terminal_id, actor_id,
            created_at, expires_at
        ) VALUES (?, ?, ?, ?, ?)
    """, (
        request_id, terminal_id, actor_id,
        now, now + REQUEST_TTL
    ))

    return pending(
        db, terminal_id=terminal_id, now=now
    )

def complete_inventory(
    db, *, terminal_id, snapshot_request_id,
    captured_at, now
):
    _transaction(db)
    _positive(terminal_id)
    _positive(captured_at)
    _positive(now)

    if not isinstance(snapshot_request_id, str):
        raise ValueError("Invalid snapshot ID")

    if str(uuid.UUID(snapshot_request_id)) != snapshot_request_id:
        raise ValueError("Invalid snapshot ID")

    current = pending(
        db, terminal_id=terminal_id, now=now
    )

    if current is None:
        return False

    if not (
        current["created_at"] <= captured_at <= now
        and now - captured_at <= 30
    ):
        return False

    result = db.execute("""
        UPDATE wccr_terminal_inventory_request_v1
        SET completed_at=?, snapshot_request_id=?
        WHERE request_id=?
          AND terminal_id=?
          AND completed_at IS NULL
          AND expires_at>?
    """, (
        now, snapshot_request_id,
        current["request_id"], terminal_id, now
    ))

    return result.rowcount == 1
