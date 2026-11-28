"""ERP authorization and central audit adapters.

All mutations must share the caller's SQLite transaction.
This module does not expose HTTP routes.
"""

import json

from datetime import datetime, timezone

PERMISSION = "erp.attendance.edit_shifts"

FIELD_APPLY = "retro_auto_lunch_apply"
FIELD_UNDO = "retro_auto_lunch_undo"


def can_recalculate_lunch(actor):
    if actor is None:
        return False

    if not bool(
        getattr(actor, "is_authenticated", False)
    ):
        return False

    if not bool(
        getattr(actor, "is_active", False)
    ):
        return False

    actor_id = getattr(actor, "id", None)

    if type(actor_id) is not int or actor_id <= 0:
        return False

    role = str(
        getattr(actor, "role", "") or ""
    ).strip().lower()

    if role == "superadmin":
        return True

    from services.erp_access_service import (
        ErpAccessService
    )

    return (
        ErpAccessService.get_override(
            actor,
            PERMISSION
        ) == ErpAccessService.EFFECT_ALLOW
    )


def make_authorizer(actor):
    def authorize(
        conn, actor_id, user_id, action
    ):
        if not conn.in_transaction:
            return False

        if action not in ("APPLY", "UNDO"):
            return False

        if getattr(actor, "id", None) != actor_id:
            return False

        if type(user_id) is not int or user_id <= 0:
            return False

        return can_recalculate_lunch(actor)

    return authorize


def write_attendance_audit(conn, payload):
    if not conn.in_transaction:
        raise RuntimeError(
            "Active transaction required"
        )

    action = payload["action"]

    if action not in ("APPLY", "UNDO"):
        raise ValueError("Invalid audit action")

    actor_id = payload["actor_id"]
    user_id = payload["user_id"]
    allocation = payload["allocation"]

    if type(actor_id) is not int or actor_id <= 0:
        raise ValueError("Invalid audit actor")

    if type(user_id) is not int or user_id <= 0:
        raise ValueError("Invalid employee")

    if (
        allocation["user_id"] != user_id
        or allocation["id"] != payload["allocation_id"]
        or allocation["work_date"] != payload["work_date"]
    ):
        raise RuntimeError("Audit identity mismatch")

    shift_ids = json.loads(
        allocation["shift_ids_json"]
    )

    if (
        not isinstance(shift_ids, list)
        or not shift_ids
        or any(
            type(value) is not int or value <= 0
            for value in shift_ids
        )
        or len(set(shift_ids)) != len(shift_ids)
    ):
        raise ValueError("Invalid audit shift references")

    reason = payload["reason"]

    if (
        not isinstance(reason, str)
        or not 4 <= len(reason.strip()) <= 1000
    ):
        raise ValueError("Invalid audit reason")

    data = {
        "allocation_id": allocation["id"],
        "employee_id": user_id,
        "work_date": allocation["work_date"],
        "shift_ids": shift_ids,
        "recorded_worked_seconds":
            allocation["recorded_worked_seconds"],
        "lunch_seconds":
            allocation["lunch_seconds"],
        "estimated_worked_seconds":
            allocation["estimated_worked_seconds"],
        "policy_version":
            allocation["policy_version"],
        "source":
            "administrative_recalculate",
        "calculation_only": True,
        "payroll_approved": False,
    }

    serialized = json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":")
    )

    field = (
        FIELD_APPLY
        if action == "APPLY"
        else FIELD_UNDO
    )

    old_value = (
        None
        if action == "APPLY"
        else serialized
    )

    new_value = (
        serialized
        if action == "APPLY"
        else None
    )

    changed_at = datetime.now(
        timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S.%f")

    for shift_id in shift_ids:
        shift = conn.execute(
            """
            SELECT user_id
            FROM employee_time_shifts
            WHERE id=?
            """,
            (shift_id,)
        ).fetchone()

        if shift is None or shift[0] != user_id:
            raise RuntimeError(
                "Audit shift ownership mismatch"
            )

    for shift_id in shift_ids:
        conn.execute(
            """
            INSERT INTO employee_time_audit (
                shift_id,
                changed_by_user_id,
                field_name,
                old_value,
                new_value,
                reason,
                changed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                shift_id,
                actor_id,
                field,
                old_value,
                new_value,
                reason.strip(),
                changed_at,
            )
        )

    return True
