"""WCCR V4.32.7: preliminary hours from authoritative Attendance."""
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import json

from services.mobile_time_buckets_v4327 import classify
from services.mobile_hours_partial_v437 import select_daily_parts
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
    excluded_days = {}
    seen_days = set()
    accepted_days = set()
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
            if day in seen_days:
                raise ValueError("Duplicate daily attendance")

            seen_days.add(day)

            open_shift |= bool(row.get("open"))

            result = select_daily_parts(row)

            worked = row.get("worked")

            invalid_day = (
                type(worked) is not int
                or not 0 <= worked <= 86400
                or bool(row.get("overlap"))
                or bool(row.get("unverified"))
                or bool(row.get("needs_review"))
                or result["partial"]
            )

            if invalid_day:
                review = True

                excluded_days[day] = {
                    "date": day.isoformat(),
                    "excluded_shift_ids":
                        result["excluded_shift_ids"],
                    "has_accepted_shifts":
                        bool(result["accepted_shift_ids"]),
                }

                if result["accepted_shift_ids"]:
                    # Preserve authoritative per-shift worked seconds.
                    # No additional lunch deduction is invented here.
                    daily[day] = result["worked"]
                    accepted_days.add(day)
                else:
                    daily[day] = 0
            else:
                # Preserve existing calculation for clean days.
                daily[day] = worked

                if result["accepted_shift_ids"]:
                    accepted_days.add(day)

        cursor = end + timedelta(days=1)

    partial = bool(excluded_days)

    selected_exclusions = [
        value for day, value in sorted(excluded_days.items())
        if first <= day <= effective_last
    ]

    selected_accepted = any(
        first <= day <= effective_last
        for day in accepted_days
    )

    if selected_exclusions and not selected_accepted:
        return {
            "daily_hours": None,
            "available": False,
            "reason": "attendance_review_required",
            "partial": True,
            "excluded_days": selected_exclusions,
            "contains_open_shift": open_shift,
            "contains_pending_review": True,
            "payroll_approved": False,
        }

    context = {}
    cursor = monday
    while cursor <= sunday:
        context[cursor.isoformat()] = daily.get(cursor, 0)
        cursor += timedelta(days=1)

    # The calendar is complete, but worked seconds can be
    # incomplete. These buckets are display-only estimates.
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
            if (
                date.fromisoformat(row["date"]) not in excluded_days
                or date.fromisoformat(row["date"]) in accepted_days
            )
        ],
        "available": True,
        "reason": (
            "attendance_review_required" if partial else None
        ),
        "partial": partial,
        "excluded_days": selected_exclusions,
        "payroll_approved": False,
        "contains_open_shift": open_shift,
        "contains_pending_review": review,
        **totals,
    }
