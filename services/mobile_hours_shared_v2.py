
"""Mobile adapter for the shared Attendance Report V2 calculator."""

from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import json

from services.attendance_dashboard_service import (
    get_attendance_dashboard_data,
)
from services.attendance_report_period_v2 import (
    calculate_period_report,
)
from services.employee_time_policy import DEFAULT_POLICY

LA = ZoneInfo("America/Los_Angeles")

HOUR_KEYS = (
    "total_seconds",
    "regular_seconds",
    "overtime_seconds",
    "double_time_seconds",
)


def calculate_employee_hours(db, app, user_id, first, last, now):
    if type(user_id) is not int or user_id <= 0:
        raise ValueError("Invalid employee")

    if type(first) is not date or type(last) is not date:
        raise ValueError("Invalid dates")

    if now.tzinfo is None:
        raise ValueError("Timezone required")

    today = now.astimezone(LA).date()
    effective_last = min(last, today)

    if first > effective_last or (last - first).days > 92:
        raise ValueError("Invalid attendance period")

    monday = first - timedelta(days=first.weekday())

    sunday = effective_last + timedelta(
        days=6-effective_last.weekday()
    )

    context_end = min(sunday, today)

    path = Path(app.instance_path) / "employee_time_policy.json"

    settings = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.is_file()
        else DEFAULT_POLICY
    )

    paid_break = settings["paid_break_minutes"]

    if type(paid_break) is not int or not 0 <= paid_break <= 120:
        raise ValueError("Invalid paid break setting")

    rows = []
    cursor = monday

    while cursor <= context_end:
        end = min(
            cursor + timedelta(days=27),
            context_end,
        )

        data = get_attendance_dashboard_data(
            db,
            paid_break_minutes=paid_break,
            can_review=True,
            now=now,
            start_date=cursor,
            end_date=end,
        )

        rows.extend(
            row for row in data["daily_timesheets"]
            if row["user_id"] == user_id
        )

        cursor = end + timedelta(days=1)

    result = calculate_period_report(
        rows,
        first=first,
        last=effective_last,
        today=today,
        context_start=monday,
        context_end=context_end,
        include_open=True,
    )

    if result["payroll_approved"] is not False:
        raise ValueError("Unexpected payroll approval")

    if len(result["employees"]) > 1:
        raise ValueError("Unexpected employee scope")

    summary = result["grand_total"]

    if result["employees"]:
        if result["employees"][0]["user_id"] != user_id:
            raise ValueError("Employee scope mismatch")

    daily_hours = []
    excluded_days = []

    for item in result["daily"]:
        if item["user_id"] != user_id:
            raise ValueError("Daily employee scope mismatch")

        if item["excluded_shift_ids"] or item["partial"]:
            excluded_days.append({
                "date": item["date"],
                "excluded_shift_ids": item["excluded_shift_ids"],
                "has_accepted_shifts": bool(
                    item["accepted_shift_ids"]
                ),
            })

        if item["included"]:
            entry = {"date": item["date"]}

            for key in HOUR_KEYS:
                entry[key] = item[key]

            daily_hours.append(entry)

    available = bool(summary["available"])

    open_shift = any(
        item["open"] for item in result["daily"]
    )

    review = bool(
        excluded_days
        or any(
            item["partial"]
            or not item["available"]
            or item["status"] == "Idle / Review"
            for item in result["daily"]
        )
    )

    partial = bool(summary["partial"])

    response = {
        "available": available,
        "reason": (
            "attendance_review_required"
            if partial else None
        ),
        "partial": partial,
        "excluded_days": excluded_days,
        "contains_open_shift": open_shift,
        "contains_pending_review": review or partial,
        "contains_auto_lunch_estimate": bool(
            summary["contains_auto_lunch_estimate"]
        ),
        "auto_lunch_seconds": summary["auto_lunch_seconds"],
        "recorded_worked_seconds": summary[
            "recorded_worked_seconds"
        ],
        "calculation_only": True,
        "payroll_approved": False,
        "daily_hours": daily_hours if available else None,
    }

    for key in HOUR_KEYS:
        response[key] = summary[key] if available else None

    if available:
        for key in HOUR_KEYS:
            if sum(row[key] for row in daily_hours) != response[key]:
                raise ValueError("Mobile daily totals mismatch")

        if (
            response["regular_seconds"]
            + response["overtime_seconds"]
            + response["double_time_seconds"]
            != response["total_seconds"]
        ):
            raise ValueError("Mobile overtime mismatch")

    return response
