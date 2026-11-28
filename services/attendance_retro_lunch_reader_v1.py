"""Shared reader for administrative Auto Lunch allocations.

No database writes.
No implicit payroll approval.
No modification of original attendance events.
"""

import json

from datetime import date

TABLE = "employee_time_retro_lunch_v1"
POLICY_VERSION = "WCCR_CA_AUTO_LUNCH_V2"


def normalize_day(value):
    if type(value) is date:
        return value.isoformat()

    if isinstance(value, str):
        parsed = date.fromisoformat(value)

        if parsed.isoformat() == value:
            return value

    raise ValueError("Invalid work date")


def load_allocations(
    conn, *, first, last, user_id=None
):
    first = normalize_day(first)
    last = normalize_day(last)

    if first > last:
        raise ValueError("Invalid date range")

    if user_id is not None and (
        type(user_id) is not int or user_id <= 0
    ):
        raise ValueError("Invalid employee")

    exists = conn.execute(
        """
        SELECT 1
        FROM sqlite_master
        WHERE type='table' AND name=?
        """,
        (TABLE,)
    ).fetchone()

    if exists is None:
        return {}

    sql = (
        "SELECT * FROM " + TABLE
        + " WHERE work_date BETWEEN ? AND ?"
    )

    params = [first, last]

    if user_id is not None:
        sql += " AND user_id=?"
        params.append(user_id)

    cursor = conn.execute(sql, params)

    columns = [
        item[0] for item in cursor.description
    ]

    allocations = {}

    for values in cursor.fetchall():
        item = dict(zip(columns, values))

        key = (
            item["user_id"],
            item["work_date"]
        )

        if key in allocations:
            raise RuntimeError(
                "Duplicate retro lunch allocation"
            )

        allocations[key] = item

    return allocations


def allocation_matches(
    daily, allocation, *, today
):
    if allocation is None:
        return False, "no_allocation"

    try:
        work_date = normalize_day(daily["date"])

        if work_date >= normalize_day(today):
            return False, "day_not_final"

        if (
            allocation["user_id"] != daily["user_id"]
            or allocation["work_date"] != work_date
        ):
            return False, "identity_changed"

        if allocation["policy_version"] != POLICY_VERSION:
            return False, "policy_changed"

        if (
            allocation["source"]
            != "administrative_recalculate"
        ):
            return False, "invalid_source"

        if (
            daily.get("available") is not True
            or daily.get("partial") is not False
            or daily.get("open") is not False
        ):
            return False, "attendance_not_final"

        if daily.get("excluded_shift_ids"):
            return False, "excluded_shifts"

        if daily.get("payroll_approved") is not False:
            return False, "payroll_state_changed"

        shift_ids = json.loads(
            allocation["shift_ids_json"]
        )

        accepted = daily["accepted_shift_ids"]

        if (
            not isinstance(shift_ids, list)
            or not shift_ids
            or any(
                type(value) is not int or value <= 0
                for value in shift_ids
            )
            or len(set(shift_ids)) != len(shift_ids)
        ):
            return False, "invalid_shift_ids"

        if sorted(shift_ids) != sorted(accepted):
            return False, "shift_membership_changed"

        recorded = daily["recorded_worked_seconds"]
        recorded_lunch = daily["recorded_lunch_seconds"]
        lunch = allocation["lunch_seconds"]
        estimated = allocation["estimated_worked_seconds"]

        if any(
            type(value) is not int
            for value in (
                recorded,
                recorded_lunch,
                lunch,
                estimated
            )
        ):
            return False, "invalid_seconds"

        if (
            recorded <= 0
            or recorded_lunch != 0
            or recorded
            != allocation["recorded_worked_seconds"]
        ):
            return False, "recorded_attendance_changed"

        if lunch not in (1800, 3600):
            return False, "invalid_lunch"

        if (
            estimated < 0
            or recorded - lunch != estimated
        ):
            return False, "invalid_allocation_total"

        existing = daily["auto_lunch_seconds"]

        if existing == lunch:
            if (
                daily["worked_seconds"] == estimated
                and daily["lunch_seconds"] == lunch
            ):
                return True, "already_included"

            return False, "inconsistent_existing_lunch"

        if existing != 0:
            return False, "conflicting_auto_lunch"

        if (
            daily["worked_seconds"] != recorded
            or daily["lunch_seconds"] != 0
        ):
            return False, "base_calculation_changed"

        return True, "eligible"

    except (
        KeyError,
        TypeError,
        ValueError,
        OverflowError
    ):
        return False, "invalid_allocation"


def apply_saved_allocation(
    daily, allocation, *, today
):
    output = dict(daily)

    valid, status = allocation_matches(
        daily,
        allocation,
        today=today
    )

    if not valid:
        return output, status

    if status == "already_included":
        return output, status

    lunch = allocation["lunch_seconds"]

    output["worked_seconds"] = (
        allocation["estimated_worked_seconds"]
    )

    output["auto_lunch_seconds"] = lunch

    output["lunch_seconds"] = (
        daily["recorded_lunch_seconds"] + lunch
    )

    output["calculation_only"] = True
    output["payroll_approved"] = False

    return output, "applied"
