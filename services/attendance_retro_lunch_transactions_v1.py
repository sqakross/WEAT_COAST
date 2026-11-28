"""Transactional retroactive lunch allocation operations.

Authorization, fresh attendance calculation, central audit
and payroll-period checks are mandatory caller integrations.
"""

import json

from datetime import datetime, timezone

from services.attendance_retro_lunch_storage_v1 import (
    create_schema as create_allocation_schema,
    insert_allocation,
    get_allocation,
    normalize_date,
    positive_id,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS employee_time_retro_lunch_history_v1 (
    id INTEGER PRIMARY KEY,
    allocation_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL CHECK(user_id > 0),
    work_date TEXT NOT NULL,
    action TEXT NOT NULL CHECK(action IN ('APPLY', 'UNDO')),
    actor_id INTEGER NOT NULL CHECK(actor_id > 0),
    allocation_json TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
)
"""


def create_schema(conn):
    create_allocation_schema(conn)
    conn.execute(SCHEMA)


def validate_reason(reason):
    if not isinstance(reason, str):
        raise ValueError("Invalid reason")

    reason = reason.strip()

    if not 4 <= len(reason) <= 1000:
        raise ValueError("Invalid reason length")

    return reason


def require_transaction(conn):
    if not conn.in_transaction:
        raise RuntimeError("Active transaction required")


def require_guards(
    conn,
    *,
    actor_id,
    user_id,
    work_date,
    action,
    authorize,
    period_is_editable,
):
    require_transaction(conn)

    positive_id(actor_id)
    positive_id(user_id)
    normalize_date(work_date)

    if authorize(
        conn, actor_id, user_id, action
    ) is not True:
        raise PermissionError("Action not authorized")

    if period_is_editable(
        conn, user_id, work_date
    ) is not True:
        raise PermissionError(
            "Payroll period is locked or not verified"
        )


def write_history(
    conn,
    *,
    allocation,
    actor_id,
    action,
    reason,
    central_audit,
):
    payload = {
        "allocation_id": allocation["id"],
        "user_id": allocation["user_id"],
        "work_date": allocation["work_date"],
        "action": action,
        "actor_id": actor_id,
        "allocation": allocation,
        "reason": reason,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    conn.execute(
        """
        INSERT INTO employee_time_retro_lunch_history_v1 (
            allocation_id,
            user_id,
            work_date,
            action,
            actor_id,
            allocation_json,
            reason,
            created_at_utc
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            payload["allocation_id"],
            payload["user_id"],
            payload["work_date"],
            payload["action"],
            payload["actor_id"],
            json.dumps(
                allocation,
                sort_keys=True,
                separators=(",", ":")
            ),
            payload["reason"],
            payload["created_at_utc"],
        )
    )

    if central_audit(conn, payload) is not True:
        raise RuntimeError("Central audit failed")


def apply_day(
    conn,
    *,
    actor_id,
    user_id,
    work_date,
    today,
    authorize,
    period_is_editable,
    calculate_fresh,
    central_audit,
):
    require_transaction(conn)

    work_date = normalize_date(work_date)
    today = normalize_date(today)

    if work_date >= today:
        raise ValueError("Historical closed day required")

    conn.execute("SAVEPOINT retro_lunch_apply")

    try:
        require_guards(
            conn,
            actor_id=actor_id,
            user_id=user_id,
            work_date=work_date,
            action="APPLY",
            authorize=authorize,
            period_is_editable=period_is_editable,
        )

        fresh = calculate_fresh(
            conn, user_id, work_date
        )

        if not isinstance(fresh, dict):
            raise RuntimeError(
                "No eligible attendance allocation"
            )

        if (
            fresh.get("user_id") != user_id
            or fresh.get("work_date") != work_date
            or fresh.get("eligible") is not True
            or fresh.get("payroll_approved") is not False
        ):
            raise RuntimeError(
                "Invalid or ineligible attendance allocation"
            )

        if fresh.get("estimate_only") is not True:
            raise RuntimeError(
                "Calculation-only allocation required"
            )

        saved = insert_allocation(
            conn,
            user_id=user_id,
            work_date=work_date,
            shift_ids=fresh["shift_ids"],
            recorded_worked_seconds=(
                fresh["recorded_worked_seconds"]
            ),
            lunch_seconds=fresh["lunch_seconds"],
            actor_id=actor_id,
            today=today,
        )

        if saved["status"] == "created":
            allocation = get_allocation(
                conn, user_id, work_date
            )

            write_history(
                conn,
                allocation=allocation,
                actor_id=actor_id,
                action="APPLY",
                reason="Administrative lunch recalculation",
                central_audit=central_audit,
            )

        conn.execute(
            "RELEASE SAVEPOINT retro_lunch_apply"
        )

        return saved

    except Exception:
        conn.execute(
            "ROLLBACK TO SAVEPOINT retro_lunch_apply"
        )
        conn.execute(
            "RELEASE SAVEPOINT retro_lunch_apply"
        )
        raise


def undo_day(
    conn,
    *,
    actor_id,
    user_id,
    work_date,
    expected_allocation_id,
    reason,
    authorize,
    period_is_editable,
    central_audit,
):
    require_transaction(conn)

    positive_id(expected_allocation_id)

    work_date = normalize_date(work_date)
    reason = validate_reason(reason)

    conn.execute("SAVEPOINT retro_lunch_undo")

    try:
        require_guards(
            conn,
            actor_id=actor_id,
            user_id=user_id,
            work_date=work_date,
            action="UNDO",
            authorize=authorize,
            period_is_editable=period_is_editable,
        )

        allocation = get_allocation(
            conn, user_id, work_date
        )

        if allocation is None:
            raise RuntimeError(
                "No active allocation"
            )

        if allocation["id"] != expected_allocation_id:
            raise RuntimeError(
                "Allocation changed; refresh required"
            )

        write_history(
            conn,
            allocation=allocation,
            actor_id=actor_id,
            action="UNDO",
            reason=reason,
            central_audit=central_audit,
        )

        cursor = conn.execute(
            """
            DELETE FROM employee_time_retro_lunch_v1
            WHERE id=? AND user_id=? AND work_date=?
            """,
            (
                expected_allocation_id,
                user_id,
                work_date,
            )
        )

        if cursor.rowcount != 1:
            raise RuntimeError(
                "Allocation removal failed"
            )

        conn.execute(
            "RELEASE SAVEPOINT retro_lunch_undo"
        )

        return {
            "status": "undone",
            "id": expected_allocation_id,
        }

    except Exception:
        conn.execute(
            "ROLLBACK TO SAVEPOINT retro_lunch_undo"
        )
        conn.execute(
            "RELEASE SAVEPOINT retro_lunch_undo"
        )
        raise
