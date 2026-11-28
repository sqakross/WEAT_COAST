from datetime import date, datetime, timezone
from copy import deepcopy
from zoneinfo import ZoneInfo
import json

PACIFIC = ZoneInfo("America/Los_Angeles")


class RetroLunchError(ValueError):
    pass


def validate_period(first, last, today):
    if any(
        type(value) is not date
        for value in (first, last, today)
    ):
        raise RetroLunchError("Invalid dates.")

    if first > last:
        raise RetroLunchError("Invalid date range.")

    if last > today:
        raise RetroLunchError("Future dates are not allowed.")

    if (last - first).days > 92:
        raise RetroLunchError("Select up to 93 days.")


def select_candidate(row, *, today, protected_ids,
                     calculator=None):

    if calculator is None:
        from services.attendance_report_daily_v2 import (
            calculate_daily_report
        )
        calculator = calculate_daily_report

    day = date.fromisoformat(row["date"])

    if day >= today:
        return None

    if any(
        row.get(key)
        for key in (
            "needs_review", "overlap", "unverified", "open"
        )
    ):
        return None

    parts = [
        p for p in row["parts"]
        if p.get("status") != "voided"
    ]

    if not parts:
        return None

    if any(
        p.get("open")
        or p.get("requires_review")
        or p.get("unverified")
        or p.get("has_idle")
        for p in parts
    ):
        return None

    if any(
        p["shift_id"] in protected_ids
        for p in parts
    ):
        return None

    if any(
        type(p.get("lunch")) is not int
        or p["lunch"] != 0
        for p in parts
    ):
        return None

    before = calculator(row, today=today)

    if (
        not before.get("available")
        or before.get("partial")
        or before.get("open")
        or before.get("auto_lunch_seconds") != 0
        or before.get("recorded_lunch_seconds") != 0
    ):
        return None

    proposed = deepcopy(row)
    changed_ids = []

    for part in proposed["parts"]:

        if part.get("status") == "voided":
            continue

        if not part.get("auto_lunch_enabled"):
            part["auto_lunch_enabled"] = True
            changed_ids.append(part["shift_id"])

    if not changed_ids:
        return None

    after = calculator(proposed, today=today)

    if (
        not after.get("available")
        or after.get("partial")
        or after.get("open")
    ):
        return None

    seconds = after.get("auto_lunch_seconds")

    if type(seconds) is not int or seconds <= 0:
        return None

    if (
        before["worked_seconds"]
        - after["worked_seconds"] != seconds
    ):
        raise RetroLunchError(
            "Worked time reconciliation failed."
        )

    if (
        after["recorded_worked_seconds"]
        != before["recorded_worked_seconds"]
    ):
        raise RetroLunchError(
            "Recorded work time changed."
        )

    if (
        after["lunch_seconds"]
        - before["lunch_seconds"] != seconds
    ):
        raise RetroLunchError(
            "Lunch reconciliation failed."
        )

    if (
        after["shift_seconds"]
        != before["shift_seconds"]
    ):
        raise RetroLunchError(
            "Original shift duration changed."
        )

    if (
        set(before["accepted_shift_ids"])
        != set(after["accepted_shift_ids"])
    ):
        raise RetroLunchError(
            "Accepted shifts changed."
        )

    if not set(changed_ids).issubset(
        set(after["accepted_shift_ids"])
    ):
        return None

    return {
        "date": row["date"],
        "employee_id": row["user_id"],
        "shift_ids": sorted(set(changed_ids)),
        "worked_before": before["worked_seconds"],
        "worked_after": after["worked_seconds"],
        "lunch_seconds": seconds,
    }


def protected_shift_ids(audits):
    protected = set()

    for audit in audits:

        field = audit.field_name

        if field == "administrative_add_shift":
            try:
                data = json.loads(audit.new_value)
            except (ValueError, TypeError):
                protected.add(audit.shift_id)
                continue

            if (
                not isinstance(data, dict)
                or data.get("lunch_mode") != "policy"
            ):
                protected.add(audit.shift_id)

        elif field in (
            "retro_auto_lunch_apply",
            "retro_auto_lunch_undo",
        ):
            continue

        elif "lunch" in field.lower():
            # Preserve previous explicit lunch decisions.
            protected.add(audit.shift_id)

    return protected


def build_plan(rows, *, employee_id, first, last,
               today, protected_ids, calculator=None):

    validate_period(first, last, today)

    if type(employee_id) is not int or employee_id < 1:
        raise RetroLunchError("Invalid employee.")

    changes = []
    seen_days = set()
    seen_shifts = set()

    for row in rows:

        if row["user_id"] != employee_id:
            continue

        day = date.fromisoformat(row["date"])

        if not first <= day <= last:
            continue

        if day in seen_days:
            raise RetroLunchError("Duplicate workday.")

        seen_days.add(day)

        item = select_candidate(
            row,
            today=today,
            protected_ids=protected_ids,
            calculator=calculator,
        )

        if item is None:
            continue

        ids = set(item["shift_ids"])

        if ids.intersection(seen_shifts):
            raise RetroLunchError(
                "Shift spans multiple candidate days."
            )

        seen_shifts.update(ids)
        changes.append(item)

    return {
        "employee_id": employee_id,
        "from": first.isoformat(),
        "to": last.isoformat(),
        "days": sorted(
            changes, key=lambda item: item["date"]
        ),
        "shift_ids": sorted(seen_shifts),
        "lunch_seconds": sum(
            item["lunch_seconds"] for item in changes
        ),
        "payroll_approved": False,
    }
