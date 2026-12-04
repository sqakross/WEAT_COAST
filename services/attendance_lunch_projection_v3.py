
from datetime import date

from services.auto_lunch_policy_v3 import (
    calculate_lunch_estimate,
)

from services.mobile_hours_partial_v437 import (
    select_daily_parts,
)


def build_lunch_projection(
    row,
    daily,
    *,
    policy,
    enabled,
    today,
    waivers_resolved,
    no_pending_correction,
):
    if type(today) is not date:
        raise ValueError("Invalid current date")

    for flag in (
        enabled,
        waivers_resolved,
        no_pending_correction,
    ):
        if type(flag) is not bool:
            raise ValueError("Invalid boolean flag")

    if daily.get("payroll_approved") is not False:
        raise ValueError("Unexpected payroll approval")

    if daily.get("calculation_only") is not True:
        raise ValueError("Expected calculation-only result")

    if (
        daily.get("user_id") != row["user_id"]
        or daily.get("date") != row["date"]
    ):
        raise ValueError("Daily identity mismatch")

    work_date = date.fromisoformat(row["date"])

    if work_date >= today:
        raise ValueError("Historical completed day required")

    if not waivers_resolved:
        raise ValueError("Meal waiver review required")

    if not no_pending_correction:
        raise ValueError("Pending correction")

    if daily.get("available") is not True:
        raise ValueError("Attendance unavailable")

    if daily.get("partial") or daily.get("open"):
        raise ValueError("Daily review required")

    if any(
        row.get(key)
        for key in (
            "needs_review",
            "overlap",
            "unverified",
            "open",
        )
    ):
        raise ValueError("Attendance review required")

    selection = select_daily_parts(row)

    if selection["partial"]:
        raise ValueError("Partial attendance")

    ids = selection["accepted_shift_ids"]

    if not ids:
        raise ValueError("No accepted shifts")

    if ids != daily["accepted_shift_ids"]:
        raise ValueError("Accepted shift identity mismatch")

    accepted = [
        part for part in row["parts"]
        if part["shift_id"] in ids
    ]

    if any(
        part.get("open")
        or part.get("has_idle")
        or part.get("requires_review")
        or part.get("unverified")
        for part in accepted
    ):
        raise ValueError("Shift review required")

    recorded_work = daily["recorded_worked_seconds"]
    recorded_lunch = daily["recorded_lunch_seconds"]

    for amount in (recorded_work, recorded_lunch):
        if type(amount) is not int or amount < 0:
            raise ValueError("Invalid recorded amount")

    if recorded_work != selection["worked"]:
        raise ValueError("Recorded work mismatch")

    if any(
        type(part.get("lunch")) is not int
        or part["lunch"] < 0
        for part in accepted
    ):
        raise ValueError("Invalid recorded lunch")

    if recorded_lunch != sum(
        part["lunch"] for part in accepted
    ):
        raise ValueError("Recorded lunch mismatch")

    estimate = calculate_lunch_estimate(
        worked_seconds=recorded_work,
        recorded_lunch_seconds=recorded_lunch,
        enabled=enabled,
        policy=policy,
    )

    proposed = estimate["proposed_lunch_seconds"]

    if type(proposed) is not int:
        raise ValueError("Invalid lunch estimate")

    if not 0 <= proposed <= recorded_work:
        raise ValueError("Unsafe lunch estimate")

    if estimate["payroll_approved"] is not False:
        raise ValueError("Unexpected estimate approval")

    if (
        estimate["estimated_worked_seconds"]
        != recorded_work - proposed
    ):
        raise ValueError("Estimate reconciliation failed")

    return {
        "user_id": row["user_id"],
        "work_date": row["date"],
        "accepted_shift_ids": list(ids),
        "recorded_worked_seconds": recorded_work,
        "recorded_lunch_seconds": recorded_lunch,
        "proposed_lunch_seconds": proposed,
        "estimated_worked_seconds": recorded_work - proposed,
        "estimated_total_lunch_seconds":
            recorded_lunch + proposed,
        "calculation_only": True,
        "payroll_approved": False,
        "actual_meal_verified": False,
    }
