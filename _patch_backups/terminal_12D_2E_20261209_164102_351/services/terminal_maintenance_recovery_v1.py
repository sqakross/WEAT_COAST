"""WCCR maintenance expiration and recovery.

Requires trusted server time and authenticated terminal evidence.
Never dispatches physical deletion commands.
"""

from services.terminal_maintenance_policy_v1 import (
    require,
    identity,
    inventory,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE,
    transaction,
    load,
    decode,
    match_context,
)

RECOVERY_GRACE_SECONDS = 120

RECOVERY_TABLE = (
    "wccr_terminal_maintenance_recovery_receipt_v1"
)

RECOVERY_SCHEMA = """

CREATE TABLE wccr_terminal_maintenance_recovery_receipt_v1 (
    approval_id TEXT PRIMARY KEY NOT NULL
        REFERENCES wccr_terminal_maintenance_approval_v1(
            approval_id
        ),
    terminal_id INTEGER NOT NULL,
    scanner_uid TEXT NOT NULL,
    key_id TEXT NOT NULL,
    verified_at INTEGER NOT NULL,
    inventory_json TEXT NOT NULL,
    CHECK(verified_at>0)
)

"""

RECOVERY_INSERT_GUARD = """

CREATE TRIGGER wccr_maint_recovery_insert_guard_v1
BEFORE INSERT ON
    wccr_terminal_maintenance_recovery_receipt_v1
WHEN NOT EXISTS (
    SELECT 1
    FROM wccr_terminal_maintenance_approval_v1 a
    WHERE a.approval_id=NEW.approval_id
      AND a.terminal_id=NEW.terminal_id
      AND a.scanner_uid=NEW.scanner_uid
      AND a.key_id=NEW.key_id
      AND a.state='recovery_required'
      AND NEW.verified_at>=a.dispatched_at
      AND NEW.inventory_json=a.after_json
)
BEGIN
    SELECT RAISE(
        ABORT,
        'Invalid maintenance recovery receipt'
    );
END

"""

RECOVERY_UPDATE_GUARD = """

CREATE TRIGGER wccr_maint_recovery_update_guard_v1
BEFORE UPDATE ON
    wccr_terminal_maintenance_recovery_receipt_v1
BEGIN
    SELECT RAISE(
        ABORT,
        'Immutable maintenance recovery receipt'
    );
END

"""

RECOVERY_DELETE_GUARD = """

CREATE TRIGGER wccr_maint_recovery_delete_guard_v1
BEFORE DELETE ON
    wccr_terminal_maintenance_recovery_receipt_v1
BEGIN
    SELECT RAISE(
        ABORT,
        'Maintenance recovery audit deletion prohibited'
    );
END

"""

STATE_GUARD_V2 = """

CREATE TRIGGER wccr_maint_state_guard_v1
BEFORE UPDATE ON wccr_terminal_maintenance_approval_v1
WHEN NOT (
    (
        OLD.state='approved'
        AND NEW.state='dispatched'
        AND NEW.dispatched_at IS NOT NULL
        AND NEW.dispatched_at>=OLD.created_at
        AND NEW.dispatched_at<OLD.expires_at
        AND NEW.completed_at IS NULL
    )
    OR
    (
        OLD.state='approved'
        AND NEW.state='expired'
        AND NEW.dispatched_at IS NULL
        AND NEW.completed_at IS NULL
    )
    OR
    (
        OLD.state='dispatched'
        AND NEW.state='completed'
        AND NEW.dispatched_at IS OLD.dispatched_at
        AND NEW.completed_at IS NOT NULL
        AND NEW.completed_at>=OLD.dispatched_at
    )
    OR
    (
        OLD.state='dispatched'
        AND NEW.state='recovery_required'
        AND NEW.dispatched_at IS OLD.dispatched_at
        AND NEW.completed_at IS NULL
    )
    OR
    (
        OLD.state='recovery_required'
        AND NEW.state='completed'
        AND NEW.dispatched_at IS OLD.dispatched_at
        AND NEW.completed_at IS NOT NULL
        AND EXISTS (
            SELECT 1
            FROM
                wccr_terminal_maintenance_recovery_receipt_v1 r
            WHERE r.approval_id=OLD.approval_id
              AND r.terminal_id=OLD.terminal_id
              AND r.scanner_uid=OLD.scanner_uid
              AND r.key_id=OLD.key_id
              AND r.inventory_json=OLD.after_json
              AND r.verified_at=NEW.completed_at
              AND r.verified_at>=OLD.dispatched_at
        )
    )
)
BEGIN
    SELECT RAISE(
        ABORT,
        'Invalid maintenance state transition'
    );
END

"""

STATEMENTS = (
    RECOVERY_SCHEMA,
    RECOVERY_INSERT_GUARD,
    RECOVERY_UPDATE_GUARD,
    RECOVERY_DELETE_GUARD,
    "DROP TRIGGER wccr_maint_state_guard_v1",
    STATE_GUARD_V2,
)


def install(connection):
    transaction(connection)

    for statement in STATEMENTS:
        connection.execute(statement)


def expire_unused(
    db, *,
    terminal_id,
    now,
):
    transaction(db)

    identity(terminal_id)
    identity(now)

    result = db.execute(
        f"""
        UPDATE {TABLE}
        SET state='expired'
        WHERE terminal_id=?
          AND state='approved'
          AND expires_at<=?
        """,
        (terminal_id,now)
    )

    return result.rowcount


def mark_stale_dispatch(
    db, *,
    terminal_id,
    now,
):
    transaction(db)

    identity(terminal_id)
    identity(now)

    result = db.execute(
        f"""
        UPDATE {TABLE}
        SET state='recovery_required'
        WHERE terminal_id=?
          AND state='dispatched'
          AND dispatched_at<=?
        """,
        (
            terminal_id,
            now-RECOVERY_GRACE_SECONDS,
        )
    )

    return result.rowcount


def housekeeping(
    db, *,
    terminal_id,
    now,
):
    transaction(db)

    return {
        "expired": expire_unused(
            db,
            terminal_id=terminal_id,
            now=now,
        ),
        "recovery_required": mark_stale_dispatch(
            db,
            terminal_id=terminal_id,
            now=now,
        ),
    }


def reconcile(
    db, *,
    approval_id,
    context,
    physical_inventory,
):
    """Recover from lost deletion acknowledgement.

    Only an already verified, fresh, signed terminal request
    may reach this function.

    Caller owns transaction and cryptographic admission.
    """

    transaction(db)

    row = load(db,approval_id)

    now = match_context(
        row,
        context,
        "MAINTENANCE_RECONCILE"
    )

    require(
        row["state"] in (
            "dispatched",
            "recovery_required",
            "completed",
        ),
        "Operation was not dispatched"
    )

    require(
        row["dispatched_at"] is not None,
        "Missing dispatch timestamp"
    )

    issued_at = identity(
        context.get("issued_at")
    )

    require(
        row["dispatched_at"] <= issued_at <= now,
        "Stale reconciliation evidence"
    )

    require(
        now-issued_at <= 60,
        "Reconciliation evidence expired"
    )

    actual = inventory(physical_inventory)
    expected = decode(row["after_json"])

    if row["state"] == "completed":

        require(
            now >= row["completed_at"],
            "Invalid receipt time"
        )

        require(
            actual == expected,
            "Completed inventory no longer matches"
        )

        return {
            "state": "completed",
            "approval_id": approval_id,
            "terminal_id": row["terminal_id"],
        }

    if row["state"] == "dispatched":

        updated = db.execute(
            f"""
            UPDATE {TABLE}
            SET state='recovery_required'
            WHERE approval_id=?
              AND state='dispatched'
            """,
            (approval_id,)
        )

        require(
            updated.rowcount == 1,
            "Recovery transition failed"
        )

    if actual != expected:

        return {
            "state": "recovery_required",
            "approval_id": approval_id,
            "terminal_id": row["terminal_id"],
        }

    db.execute(
        f"""
        INSERT INTO {RECOVERY_TABLE} (
            approval_id,
            terminal_id,
            scanner_uid,
            key_id,
            verified_at,
            inventory_json
        ) VALUES (?,?,?,?,?,?)
        """,
        (
            approval_id,
            row["terminal_id"],
            row["scanner_uid"],
            row["key_id"],
            now,
            row["after_json"],
        )
    )

    updated = db.execute(
        f"""
        UPDATE {TABLE}
        SET state='completed',
            completed_at=?
        WHERE approval_id=?
          AND state='recovery_required'
        """,
        (now,approval_id)
    )

    require(
        updated.rowcount == 1,
        "Recovery completion failed"
    )

    return {
        "state": "completed",
        "approval_id": approval_id,
        "terminal_id": row["terminal_id"],
    }