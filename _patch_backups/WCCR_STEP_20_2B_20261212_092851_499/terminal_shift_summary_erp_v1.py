"""Read-only terminal adapter for Attendance Report V2.

Call after the attendance transaction has committed.
Never call this adapter from an uncommitted Clock Out operation.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from services.attendance_dashboard_service import (
    get_attendance_dashboard_data,
)
from services.attendance_report_daily_v2 import (
    calculate_daily_report,
)
from services.employee_time_policy import DEFAULT_POLICY
from services.terminal_shift_summary_v1 import (
    build_shift_summary,
)

LA = ZoneInfo("America/Los_Angeles")


def _utc(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

    if not isinstance(value, datetime):
        raise ValueError("Invalid timestamp")

    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)

    return value.astimezone(timezone.utc)


def calculate_terminal_summary(
    db,
    app,
    *,
    user_id,
    shift_id,
    started_at,
    ended_at,
    now,
):
    if type(user_id) is not int or user_id <= 0:
        raise ValueError("Invalid employee")

    if type(shift_id) is not int or shift_id <= 0:
        raise ValueError("Invalid shift")

    if not isinstance(now, datetime) or now.tzinfo is None:
        raise ValueError("Timezone required")

    start = _utc(started_at)
    end = _utc(ended_at)
    now = _utc(now)

    if end <= start or end > now:
        raise ValueError("Invalid closed shift")

    day = start.astimezone(LA).date()
    today = now.astimezone(LA).date()

    arguments = {
        "user_id": user_id,
        "shift_id": shift_id,
        "started_at": start,
        "ended_at": end,
    }

    if day != end.astimezone(LA).date():
        return build_shift_summary(
            **arguments,
            daily_reports=[],
        )

    path = (
        Path(app.instance_path)
        / "employee_time_policy.json"
    )

    settings = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.is_file()
        else DEFAULT_POLICY
    )

    paid_break = settings["paid_break_minutes"]

    if type(paid_break) is not int or not 0 <= paid_break <= 120:
        raise ValueError("Invalid paid break policy")

    data = get_attendance_dashboard_data(
        db,
        paid_break_minutes=paid_break,
        can_review=True,
        now=now,
        start_date=day,
        end_date=day,
    )

    rows = [
        row
        for row in data["daily_timesheets"]
        if row["user_id"] == user_id
        and row["date"] == day.isoformat()
    ]

    if len(rows) > 1:
        raise ValueError("Duplicate employee daily report")

    reports = [
        calculate_daily_report(row, today=today)
        for row in rows
    ]

    return build_shift_summary(
        **arguments,
        daily_reports=reports,
    )