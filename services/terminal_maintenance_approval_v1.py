"""WCCR one-time scanner maintenance approvals.

Requires trusted ERP authorization and verified terminal context.
No HTTP routes or automatic production schema installation.
"""

import json
import secrets
import sqlite3

from services.terminal_maintenance_policy_v1 import (
    require,
    identity,
    inventory,
    plan_delete,
    verify_before,
    verify_after,
)

TTL_SECONDS = 300

SCHEMA = """
CREATE TABLE wccr_terminal_maintenance_approval_v1 (
    approval_id TEXT PRIMARY KEY NOT NULL,
    terminal_id INTEGER NOT NULL,
    scanner_uid TEXT NOT NULL,
    key_id TEXT NOT NULL,
    actor_id INTEGER NOT NULL,
    action TEXT NOT NULL
        CHECK(action IN ('delete_one','delete_all')),
    target_id INTEGER,
    before_json TEXT NOT NULL,
    after_json TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    dispatched_at INTEGER,
    completed_at INTEGER,
    state TEXT NOT NULL CHECK(
        state IN (
            'approved',
            'dispatched',
            'completed',
            'recovery_required',
            'expired'
        )
    ),
    CHECK(expires_at > created_at)
)
"""

INDEX = """
CREATE UNIQUE INDEX
wccr_terminal_maintenance_open_v1
ON wccr_terminal_maintenance_approval_v1(terminal_id)
WHERE state IN (
    'approved',
    'dispatched',
    'recovery_required'
)
"""

TABLE = "wccr_terminal_maintenance_approval_v1"


def transaction(db):
    require(
        isinstance(db, sqlite3.Connection)
        and db.in_transaction,
        "Active transaction required"
    )
    require(
        db.execute("PRAGMA foreign_keys").fetchone()[0] == 1,
        "Foreign keys required"
    )


def token(value):
    require(
        type(value) is str
        and 1 <= len(value) <= 256
        and value == value.strip(),
        "Invalid device identity"
    )
    return value


def clock(value):
    return identity(value)


def encode(values):
    return json.dumps(
        inventory(values),
        separators=(",", ":")
    )


def decode(value):
    return inventory(json.loads(value))


def no_enrollment(db, terminal_id):
    require(
        db.execute(
            """
            SELECT 1
            FROM wccr_terminal_enrollment_intent_v1
            WHERE terminal_id=?
              AND state IN ('queued','reserved')
            LIMIT 1
            """,
            (terminal_id,)
        ).fetchone() is None,
        "Unfinished enrollment blocks maintenance"
    )


def authorize_actor(
    authorize, actor_id, terminal_id, action
):
    require(
        callable(authorize)
        and authorize(
            actor_id, terminal_id, action
        ) is True,
        "Administrative authorization denied"
    )


def approve(
    db, *,
    actor_id,
    terminal_id,
    scanner_uid,
    key_id,
    action,
    target_id,
    physical_inventory,
    reason,
    now,
    authorize,
):
    transaction(db)

    identity(actor_id)
    identity(terminal_id)
    token(scanner_uid)
    token(key_id)
    clock(now)

    require(
        type(reason) is str
        and 3 <= len(reason.strip()) <= 500,
        "Administrative reason required"
    )

    authorize_actor(
        authorize, actor_id, terminal_id, action
    )

    no_enrollment(db, terminal_id)

    plan = plan_delete(
        db,
        terminal_id=terminal_id,
        physical_inventory=physical_inventory,
        action=action,
        target_id=target_id,
    )

    db.execute(
        f"""
        UPDATE {TABLE}
        SET state='expired'
        WHERE terminal_id=?
          AND state='approved'
          AND expires_at<=?
        """,
        (terminal_id, now)
    )

    require(
        db.execute(
            f"""
            SELECT 1 FROM {TABLE}
            WHERE terminal_id=?
              AND state IN (
                  'approved',
                  'dispatched',
                  'recovery_required'
              )
            """,
            (terminal_id,)
        ).fetchone() is None,
        "Another maintenance operation is unresolved"
    )

    approval_id = secrets.token_hex(32)

    db.execute(
        f"""
        INSERT INTO {TABLE} (
            approval_id,
            terminal_id,
            scanner_uid,
            key_id,
            actor_id,
            action,
            target_id,
            before_json,
            after_json,
            reason,
            created_at,
            expires_at,
            state
        ) VALUES (
            ?,?,?,?,?,?,?,?,?,?,?,?,'approved'
        )
        """,
        (
            approval_id,
            terminal_id,
            scanner_uid,
            key_id,
            actor_id,
            action,
            target_id,
            encode(plan["before"]),
            encode(plan["expected_after"]),
            reason.strip(),
            now,
            now + TTL_SECONDS,
        )
    )

    return approval_id


def load(db, approval_id):
    require(
        type(approval_id) is str
        and len(approval_id) == 64
        and all(c in "0123456789abcdef"
                for c in approval_id),
        "Invalid approval identity"
    )

    cursor = db.execute(
        f"SELECT * FROM {TABLE} WHERE approval_id=?",
        (approval_id,)
    )

    row = cursor.fetchone()

    require(row is not None, "Approval not found")

    return dict(zip(
        (item[0] for item in cursor.description),
        row
    ))


def match_context(row, context, action):
    require(
        type(context) is dict,
        "Verified terminal context required"
    )

    require(
        context.get("action") == action,
        "Wrong signed action"
    )

    for name in (
        "terminal_id", "scanner_uid", "key_id"
    ):
        require(
            type(context.get(name)) is type(row[name])
            and context[name] == row[name],
            "Terminal identity mismatch"
        )

    return clock(context.get("accepted_at"))


def dispatch(
    db, *,
    approval_id,
    context,
    physical_inventory,
    authorize,
):
    transaction(db)

    row = load(db, approval_id)

    now = match_context(
        row, context, "MAINTENANCE_DISPATCH"
    )

    require(
        row["state"] == "approved",
        "Approval already used"
    )

    require(
        row["created_at"] <= now < row["expires_at"],
        "Approval expired"
    )

    authorize_actor(
        authorize,
        row["actor_id"],
        row["terminal_id"],
        row["action"]
    )

    no_enrollment(db, row["terminal_id"])

    plan = plan_delete(
        db,
        terminal_id=row["terminal_id"],
        physical_inventory=physical_inventory,
        action=row["action"],
        target_id=row["target_id"]
    )

    verify_before(
        {"before": decode(row["before_json"])},
        physical_inventory
    )

    require(
        plan["expected_after"]
        == decode(row["after_json"]),
        "Approved deletion plan changed"
    )

    updated = db.execute(
        f"""
        UPDATE {TABLE}
        SET state='dispatched',
            dispatched_at=?
        WHERE approval_id=?
          AND state='approved'
        """,
        (now, approval_id)
    )

    require(
        updated.rowcount == 1,
        "Approval consumption failed"
    )

    return {
        "approval_id": approval_id,
        "terminal_id": row["terminal_id"],
        "scanner_uid": row["scanner_uid"],
        "action": row["action"],
        "target_id": row["target_id"],
        "before": plan["before"],
        "expected_after": plan["expected_after"],
        "expires_at": row["expires_at"],
    }


def complete(
    db, *,
    approval_id,
    context,
    physical_inventory,
):
    transaction(db)

    row = load(db, approval_id)

    now = match_context(
        row, context, "MAINTENANCE_CONFIRM"
    )

    require(
        row["state"] == "dispatched",
        "Operation not dispatched"
    )

    require(
        now >= row["dispatched_at"],
        "Invalid confirmation time"
    )

    expected = decode(row["after_json"])

    if inventory(physical_inventory) != expected:

        db.execute(
            f"""
            UPDATE {TABLE}
            SET state='recovery_required'
            WHERE approval_id=?
              AND state='dispatched'
            """,
            (approval_id,)
        )

        return {"state": "recovery_required"}

    verify_after(
        {"expected_after": expected},
        physical_inventory
    )

    updated = db.execute(
        f"""
        UPDATE {TABLE}
        SET state='completed',
            completed_at=?
        WHERE approval_id=?
          AND state='dispatched'
        """,
        (now, approval_id)
    )

    require(
        updated.rowcount == 1,
        "Completion failed"
    )

    return {
        "state": "completed",
        "approval_id": approval_id,
        "terminal_id": row["terminal_id"],
    }