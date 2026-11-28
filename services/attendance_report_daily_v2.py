from datetime import date

from services.attendance_retro_lunch_shared_v1 import (
    project_daily_report,
)

from services.mobile_hours_partial_v437 import select_daily_parts
from services.auto_lunch_daily_v8c import reconcile_daily_lunch


def calculate_daily_report(row, *, today):
    if type(today) is not date:
        raise ValueError("Invalid current date")

    work_date = date.fromisoformat(row["date"])

    if work_date > today:
        raise ValueError("Future attendance date")

    selection = select_daily_parts(row)

    accepted_ids = set(selection["accepted_shift_ids"])

    accepted = [
        p for p in row["parts"]
        if p["shift_id"] in accepted_ids
    ]

    partial = bool(
        selection["partial"]
        or row.get("needs_review")
        or row.get("overlap")
        or row.get("unverified")
    )

    is_open = any(p.get("open") for p in accepted)
    has_idle = any(p.get("has_idle") for p in accepted)

    result = {
        "date": row["date"],
        "user_id": row["user_id"],
        "employee_name": row["employee_name"],
        "accepted_shift_ids": sorted(accepted_ids),
        "excluded_shift_ids": selection["excluded_shift_ids"],
        "partial": partial,
        "open": bool(is_open),
        "payroll_approved": False,
        "calculation_only": True,
        "available": bool(accepted) or not partial,
    }

    if not result["available"]:
        result.update({
            "worked_seconds": None,
            "recorded_worked_seconds": None,
            "recorded_lunch_seconds": None,
            "auto_lunch_seconds": None,
            "lunch_seconds": None,
            "break_seconds": None,
            "shift_seconds": None,
            "status": "Review Required",
        })

        # WCCR_RETRO_UNAVAILABLE_REVIEW_V1
        return project_daily_report(
            row, result, today=today
        )

    def total(key):
        values = [p[key] for p in accepted]

        if any(
            type(v) is not int or v < 0
            for v in values
        ):
            raise ValueError("Invalid attendance amount: " + key)

        return sum(values)

    worked = selection["worked"]
    recorded_lunch = total("lunch")
    breaks = total("break")

    proposed = 0

    if accepted and not partial and not is_open and not has_idle:
        lunch_result = reconcile_daily_lunch(
            accepted,
            work_date=row["date"],
            today=today.isoformat(),
        )

        if lunch_result["status"] == "FINAL":
            proposed = lunch_result["proposed_lunch_seconds"]

    if type(proposed) is not int or not 0 <= proposed <= worked:
        raise ValueError("Unsafe Auto Lunch adjustment")

    adjusted_worked = worked - proposed
    adjusted_lunch = recorded_lunch + proposed

    shift_seconds = worked + recorded_lunch + breaks

    if adjusted_worked + adjusted_lunch + breaks != shift_seconds:
        raise ValueError("Daily reconciliation failed")

    status = "Calculated"

    if partial:
        status = "Partial / Review"
    elif is_open:
        status = "In Progress"
    elif has_idle:
        status = "Idle / Review"
    elif work_date == today:
        status = "Preliminary"
    elif not accepted:
        status = "No Active Shifts"
    elif proposed:
        status = "Auto Lunch Estimate"

    result.update({
        "worked_seconds": adjusted_worked,
        "recorded_worked_seconds": worked,
        "recorded_lunch_seconds": recorded_lunch,
        "auto_lunch_seconds": proposed,
        "lunch_seconds": adjusted_lunch,
        "break_seconds": breaks,
        "shift_seconds": shift_seconds,
        "status": status,
    })

    # WCCR_RETRO_LUNCH_SHARED_V1
    return project_daily_report(
        row, result, today=today
    )
