"""WCCR V4.32.7: preliminary hours from authoritative Attendance."""
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import json

from services.mobile_time_buckets_v4327 import classify
from services.attendance_dashboard_service import get_attendance_dashboard_data
from services.employee_time_policy import DEFAULT_POLICY

LA = ZoneInfo("America/Los_Angeles")


def calculate_employee_hours(db, app, user_id, first, last, now):
    if type(user_id) is not int or user_id <= 0:
        raise ValueError("Invalid employee")

    today = now.astimezone(LA).date()
    effective_last = min(last, today)
    monday = first - timedelta(days=first.weekday())
    sunday = effective_last + timedelta(days=6-effective_last.weekday())

    path = Path(app.instance_path) / "employee_time_policy.json"
    settings = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.is_file() else DEFAULT_POLICY
    )
    paid_break = settings["paid_break_minutes"]
    if type(paid_break) is not int or not 0 <= paid_break <= 120:
        raise ValueError("Invalid paid break setting")

    daily = {}
    invalid = False
    open_shift = False
    review = False

    cursor = monday
    while cursor <= effective_last:
        end = min(cursor + timedelta(days=27), effective_last)
        data = get_attendance_dashboard_data(
            db,
            paid_break_minutes=paid_break,
            can_review=True,
            now=now,
            start_date=cursor,
            end_date=end,
        )

        for row in data["daily_timesheets"]:
            if row.get("user_id") != user_id:
                continue

            day = date.fromisoformat(row["date"])
            if day in daily:
                raise ValueError("Duplicate daily attendance")

            open_shift |= bool(row.get("open"))
            review |= bool(row.get("needs_review"))

            worked = row.get("worked")
            if (
                type(worked) is not int
                or worked < 0
                or worked > 86400
                or row.get("overlap")
                or row.get("unverified")
                or row.get("needs_review")
            ):
                invalid = True
                continue

            daily[day] = worked

        cursor = end + timedelta(days=1)

    if invalid:
        return {
            # WCCR_V4362_1_DAILY_HOURS
            "daily_hours": None,
            "available": False,
            "reason": "attendance_review_required",
            "contains_open_shift": open_shift,
            "contains_pending_review": True,
        }

    context = {}
    cursor = monday
    while cursor <= sunday:
        context[cursor.isoformat()] = daily.get(cursor, 0)
        cursor += timedelta(days=1)

    buckets = classify(context, context_complete=True)
    selected = [
        day for day in buckets["days"]
        if first <= date.fromisoformat(day["date"]) <= effective_last
    ]

    keys = (
        "total_seconds",
        "regular_seconds",
        "overtime_seconds",
        "double_time_seconds",
    )
    totals = {
        key: sum(row[key] for row in selected)
        for key in keys
    }

    if sum(totals[key] for key in keys[1:]) != totals["total_seconds"]:
        raise ValueError("Hours reconciliation failed")

    return {
        # WCCR_V4362_1_DAILY_HOURS
        "daily_hours": [
            {"date": row["date"],
             **{key: row[key] for key in keys}}
            for row in selected
        ],
        "available": True,
        "reason": None,
        "contains_open_shift": open_shift,
        "contains_pending_review": review,
        **totals,
    }
