"""Transactional ERP service for Retro Auto Lunch estimates."""

from datetime import date, datetime, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import json

from services.attendance_retro_lunch_transactions_v1 import (
    create_schema,
    apply_day,
    undo_day,
)

from services.attendance_retro_lunch_storage_v1 import (
    get_allocation,
    positive_id,
)

from services.attendance_retro_lunch_erp_v1 import (
    can_recalculate_lunch,
    make_authorizer,
    write_attendance_audit,
)

from services.attendance_retro_lunch_shared_v1 import (
    create_fingerprint_schema,
    load_revision_context,
    load_pending_corrections,
    PENDING_KEY,
    save_fingerprint,
    attendance_fingerprint,
    ALLOCATION_KEY,
    FINGERPRINT_KEY,
)

from services.attendance_retro_lunch_v1 import (
    validate_period,
    protected_shift_ids,
)

from services.attendance_report_daily_v2 import (
    calculate_daily_report,
)

from services.auto_lunch_policy_v2 import (
    calculate_missing_lunch_seconds,
)

from services.attendance_dashboard_service import (
    get_attendance_dashboard_data,
)

PACIFIC = ZoneInfo("America/Los_Angeles")


def get_connection(db):
    """Acquire an independent, serialized attendance transaction."""

    # WCCR_RETRO_TRANSACTION_OWNERSHIP_V2

    session = db.session

    if session.new or session.dirty or session.deleted:
        raise RuntimeError(
            "Unexpected pending ORM changes"
        )

    session.rollback()

    conn = (
        session.connection()
        .connection.driver_connection
    )

    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")
    else:
        conn.execute(
            "UPDATE employee_time_shifts "
            "SET id=id WHERE 0"
        )

    if not conn.in_transaction:
        raise RuntimeError(
            "Attendance write transaction unavailable"
        )

    return conn


def initialize_schema(conn):
    if not conn.in_transaction:
        raise RuntimeError("Active transaction required")

    create_schema(conn)
    create_fingerprint_schema(conn)


def load_rows(
    db, conn, *, first, last, now,
    paid_break_minutes
):
    if not conn.in_transaction:
        raise RuntimeError("Attendance transaction lost")

    current = (
        db.session.connection()
        .connection.driver_connection
    )

    if current is not conn:
        raise RuntimeError(
            "Attendance connection mismatch"
        )

    db.session.expire_all()

    rows = get_attendance_dashboard_data(
        db,
        paid_break_minutes=paid_break_minutes,
        can_review=True,
        now=now,
        start_date=first,
        end_date=last,
    )["daily_timesheets"]

    if not conn.in_transaction:
        raise RuntimeError(
            "Attendance loader ended transaction"
        )

    return rows


def load_protected_ids(conn, user_id):
    rows = conn.execute(
        """
        SELECT a.shift_id, a.field_name, a.new_value
        FROM employee_time_audit a
        JOIN employee_time_shifts s
            ON s.id=a.shift_id
        WHERE s.user_id=?
        """,
        (user_id,)
    ).fetchall()

    return protected_shift_ids([
        SimpleNamespace(
            shift_id=row[0],
            field_name=row[1],
            new_value=row[2]
        )
        for row in rows
    ])


def reject_unresolved_waivers(
    conn, user_id, work_date
):
    exists = conn.execute(
        """
        SELECT 1 FROM sqlite_master
        WHERE type='table'
          AND name='employee_california_payroll_rule'
        """
    ).fetchone()

    if exists is None:
        raise RuntimeError(
            "California payroll rule schema unavailable"
        )

    rule = conn.execute(
        """
        SELECT first_meal_waiver, second_meal_waiver
        FROM employee_california_payroll_rule
        WHERE user_id=?
          AND effective_date<=?
          AND cancelled_at IS NULL
        ORDER BY effective_date DESC, id DESC
        LIMIT 1
        """,
        (user_id, work_date)
    ).fetchone()

    if rule is not None and any(
        value != "none" for value in rule
    ):
        raise RuntimeError(
            "Meal waiver requires separate verification"
        )


def calculate_candidate(
    conn, row, *, today, protected_ids
):
    if row.get(PENDING_KEY) is not False:
        return None

    if any(
        row.get(key)
        for key in (
            "needs_review",
            "overlap",
            "unverified",
            "open",
        )
    ):
        return None

    parts = [
        part for part in row["parts"]
        if part.get("status") != "voided"
    ]

    if not parts:
        return None

    if any(
        part.get("open")
        or part.get("requires_review")
        or part.get("unverified")
        or part.get("has_idle")
        or part.get("lunch") != 0
        or part["shift_id"] in protected_ids
        for part in parts
    ):
        return None

    base_row = dict(row)

    base_row.pop(ALLOCATION_KEY, None)
    base_row.pop(FINGERPRINT_KEY, None)

    daily = calculate_daily_report(
        base_row,
        today=today
    )

    if (
        daily.get("available") is not True
        or daily.get("partial")
        or daily.get("open")
        or daily.get("excluded_shift_ids")
        or daily.get("recorded_lunch_seconds") != 0
    ):
        return None

    if daily.get("auto_lunch_seconds") != 0:
        return None

    if not any(
        not part.get("auto_lunch_enabled")
        for part in parts
    ):
        return None

    reject_unresolved_waivers(
        conn,
        row["user_id"],
        row["date"]
    )

    worked = daily["recorded_worked_seconds"]

    lunch = calculate_missing_lunch_seconds(
        worked,
        recorded_lunch_seconds=0,
        enabled=True,
    )

    if lunch == 0:
        return None

    if lunch not in (1800, 3600):
        raise RuntimeError(
            "Unexpected Auto Lunch amount"
        )

    return {
        "user_id": row["user_id"],
        "work_date": row["date"],
        "eligible": True,
        "estimate_only": True,
        "payroll_approved": False,
        "shift_ids": daily["accepted_shift_ids"],
        "recorded_worked_seconds": worked,
        "lunch_seconds": lunch,
    }


def apply_period(
    db, *, actor, user_id, first, last,
    paid_break_minutes, period_is_editable,
    now=None
):
    positive_id(user_id)

    now = now or datetime.now(timezone.utc)
    today = now.astimezone(PACIFIC).date()

    validate_period(first, last, today)

    if last >= today:
        raise ValueError(
            "Select completed historical days"
        )

    if not can_recalculate_lunch(actor):
        raise PermissionError(
            "Lunch recalculation not authorized"
        )

    try:
        conn = get_connection(db)

        if not can_recalculate_lunch(actor):
            raise PermissionError(
                "Lunch recalculation permission changed"
            )

        validate_employee_setting(
            conn, user_id
        )

        initialize_schema(conn)

        rows = load_rows(
            db,
            conn,
            first=first,
            last=last,
            now=now,
            paid_break_minutes=paid_break_minutes,
        )

        rows = [
            row for row in rows
            if row["user_id"] == user_id
        ]

        load_revision_context(conn, rows)
        load_pending_corrections(conn, rows)

        protected = load_protected_ids(
            conn, user_id
        )

        authorize = make_authorizer(actor)

        output = {
            "created": 0,
            "unchanged": 0,
            "skipped": 0,
            "lunch_seconds": 0,
            "calculation_only": True,
            "payroll_approved": False,
            "days": [],
        }

        seen = set()

        for row in rows:
            if row["user_id"] != user_id:
                continue

            work_date = date.fromisoformat(
                row["date"]
            )

            if not first <= work_date <= last:
                continue

            if work_date in seen:
                raise RuntimeError(
                    "Duplicate employee workday"
                )

            seen.add(work_date)

            candidate = calculate_candidate(
                conn,
                row,
                today=today,
                protected_ids=protected
            )

            if candidate is None:
                output["skipped"] += 1
                continue

            def calculate_fresh(
                active_conn, uid, day
            ):
                if (
                    active_conn is not conn
                    or not conn.in_transaction
                    or uid != user_id
                    or day != row["date"]
                ):
                    raise RuntimeError(
                        "Fresh calculation scope mismatch"
                    )

                return candidate

            saved = apply_day(
                conn,
                actor_id=actor.id,
                user_id=user_id,
                work_date=work_date,
                today=today,
                authorize=authorize,
                period_is_editable=period_is_editable,
                calculate_fresh=calculate_fresh,
                central_audit=write_attendance_audit,
            )

            save_fingerprint(
                conn,
                saved["id"],
                row
            )

            output[saved["status"]] += 1

            if saved["status"] == "created":
                output["lunch_seconds"] += (
                    candidate["lunch_seconds"]
                )

            output["days"].append({
                "date": row["date"],
                "allocation_id": saved["id"],
                "status": saved["status"],
                "lunch_seconds":
                    candidate["lunch_seconds"],
            })

        db.session.commit()

        return output

    except Exception:
        db.session.rollback()
        raise


def undo_allocation(
    db, *, actor, user_id, work_date,
    allocation_id, reason,
    period_is_editable
):
    if not can_recalculate_lunch(actor):
        raise PermissionError(
            "Lunch Undo not authorized"
        )

    try:
        conn = get_connection(db)

        result = undo_day(
            conn,
            actor_id=actor.id,
            user_id=user_id,
            work_date=work_date,
            expected_allocation_id=allocation_id,
            reason=reason,
            authorize=make_authorizer(actor),
            period_is_editable=period_is_editable,
            central_audit=write_attendance_audit,
        )

        conn.execute(
            """
            DELETE FROM
            employee_time_retro_lunch_fingerprint_v1
            WHERE allocation_id=?
            """,
            (allocation_id,)
        )

        db.session.commit()

        return result

    except Exception:
        db.session.rollback()
        raise


# WCCR_RETRO_EMPLOYEE_TRANSACTION_GUARD_V1

def validate_employee_setting(conn, user_id):
    if not conn.in_transaction:
        raise RuntimeError(
            "Employee validation requires transaction"
        )

    tables = conn.execute(
        "SELECT name FROM sqlite_master "
        "WHERE type='table'"
    ).fetchall()

    matches = []

    for (table,) in tables:
        safe = '"' + table.replace('"', '""') + '"'

        columns = {
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(" + safe + ")"
            )
        }

        if {
            "id",
            "role",
            "employee_auto_lunch_enabled",
        }.issubset(columns):
            matches.append(safe)

    if len(matches) != 1:
        raise RuntimeError(
            "Unique employee settings table unavailable"
        )

    row = conn.execute(
        "SELECT role, employee_auto_lunch_enabled "
        "FROM " + matches[0] + " WHERE id=?",
        (user_id,)
    ).fetchone()

    if row is None:
        raise ValueError("Employee not found")

    if str(row[0] or "").strip().lower() == "technician":
        raise PermissionError(
            "Technician attendance not supported"
        )

    if row[1] != 1:
        raise PermissionError(
            "Auto Lunch must be enabled"
        )

    return True
