from datetime import date, timedelta

from services.attendance_report_daily_v2 import (
    calculate_daily_report,
)

from services.mobile_time_buckets_v4327 import classify


HOUR_KEYS = (
    "total_seconds",
    "regular_seconds",
    "overtime_seconds",
    "double_time_seconds",
)

ATTENDANCE_KEYS = (
    "shift_seconds",
    "worked_seconds",
    "recorded_worked_seconds",
    "recorded_lunch_seconds",
    "auto_lunch_seconds",
    "lunch_seconds",
    "break_seconds",
)


def calculate_period_report(
    rows,
    *,
    first,
    last,
    today,
    context_start,
    context_end,
    include_open=False,
):
    for value in (
        first, last, today, context_start, context_end
    ):
        if type(value) is not date:
            raise ValueError("Invalid report date")

    if type(include_open) is not bool:
        raise ValueError("Invalid open shift policy")

    if first > last or last > today:
        raise ValueError("Invalid report period")

    if (last - first).days > 92:
        raise ValueError("Report period too long")

    monday = first - timedelta(days=first.weekday())
    sunday = last + timedelta(days=6 - last.weekday())
    required_end = min(sunday, today)

    if context_start != monday or context_end != required_end:
        raise ValueError("Incomplete workweek query context")

    grouped = {}
    seen = set()

    for row in rows:
        uid = row["user_id"]
        day = date.fromisoformat(row["date"])

        if type(uid) is not int or uid <= 0:
            raise ValueError("Invalid employee ID")

        if not context_start <= day <= context_end:
            raise ValueError("Attendance outside query context")

        key = (uid, day)

        if key in seen:
            raise ValueError("Duplicate employee workday")

        seen.add(key)

        employee = grouped.setdefault(uid, {
            "name": row["employee_name"],
            "days": {},
        })

        if employee["name"] != row["employee_name"]:
            raise ValueError("Inconsistent employee name")

        calculated = calculate_daily_report(
            row,
            today=today,
        )

        calculated["started"] = row.get("started", "")
        calculated["ended"] = row.get("ended", "")
        calculated["segments"] = len(
            calculated["accepted_shift_ids"]
        )

        calculated["included"] = bool(
            calculated["available"]
            and calculated["accepted_shift_ids"]
            and (include_open or not calculated["open"])
        )

        employee["days"][day] = calculated

    daily_output = []
    summaries = []

    grand = {
        key: 0
        for key in ATTENDANCE_KEYS + HOUR_KEYS
    }

    grand.update({
        "employees": 0,
        "days_total": 0,
        "days_included": 0,
        "days_excluded": 0,
        "partial": False,
        "contains_open_shift": False,
        "contains_auto_lunch_estimate": False,
        "payroll_approved": False,
    })

    for uid, employee in sorted(grouped.items()):
        days = employee["days"]

        selected = {
            day: item
            for day, item in days.items()
            if first <= day <= last
        }

        if not selected:
            continue

        context = {}
        partial_weeks = set()

        cursor = monday

        while cursor <= sunday:
            item = days.get(cursor)

            if item is None:
                seconds = 0
            elif item["included"]:
                seconds = item["worked_seconds"]
            else:
                seconds = 0

            if item is not None and (
                item["partial"]
                or item["open"]
                or not item["available"]
                or item["status"] == "Idle / Review"
            ):
                partial_weeks.add(
                    cursor - timedelta(days=cursor.weekday())
                )

            context[cursor.isoformat()] = seconds
            cursor += timedelta(days=1)

        # All dates are explicitly present.
        # Excluded days contribute zero to this preliminary
        # calculation, but are never represented as verified
        # zero-hour attendance in the report.
        classified = classify(
            context,
            context_complete=True,
        )

        # Existing classifier returns daily rows and totals.
        # Normalize only supported explicit result structures.
        if isinstance(classified, tuple) and len(classified) == 2:
            bucket_rows, bucket_totals = classified
        elif isinstance(classified, dict):
            bucket_rows = classified.get("days")
            if bucket_rows is None:
                bucket_rows = classified.get("daily_hours")
            bucket_totals = classified.get("totals")
        else:
            raise ValueError("Unsupported classifier response")

        if not isinstance(bucket_rows, list):
            raise ValueError("Missing classifier daily rows")

        buckets = {}

        for bucket in bucket_rows:
            key = bucket["date"]

            if type(key) is date:
                key = key.isoformat()

            if key in buckets:
                raise ValueError("Duplicate classified date")

            buckets[key] = bucket

        if set(buckets) != set(context):
            raise ValueError("Classifier context mismatch")

        summary = {
            key: 0
            for key in ATTENDANCE_KEYS + HOUR_KEYS
        }

        summary.update({
            "user_id": uid,
            "employee_name": employee["name"],
            "days_total": len(selected),
            "days_included": 0,
            "days_excluded": 0,
            "partial": False,
            "contains_open_shift": False,
            "contains_auto_lunch_estimate": False,
            "payroll_approved": False,
        })

        for day, original in sorted(selected.items()):
            item = dict(original)

            week = day - timedelta(days=day.weekday())

            item["weekly_context_partial"] = (
                week in partial_weeks
            )

            item["preliminary"] = bool(
                item["weekly_context_partial"]
                or item["partial"]
                or item["open"]
                or day == today
                or item.get("auto_lunch_seconds")
                or item["status"] == "Idle / Review"
            )

            if item["weekly_context_partial"]:
                summary["partial"] = True

            if item["partial"]:
                summary["partial"] = True

            if item["open"]:
                summary["contains_open_shift"] = True

            if item.get("auto_lunch_seconds"):
                summary["contains_auto_lunch_estimate"] = True

            if item["included"]:
                bucket = buckets[day.isoformat()]

                for key in HOUR_KEYS:
                    value = bucket[key]

                    if type(value) is not int or value < 0:
                        raise ValueError("Invalid classified hours")

                    item[key] = value

                if (
                    item["regular_seconds"]
                    + item["overtime_seconds"]
                    + item["double_time_seconds"]
                    != item["worked_seconds"]
                    or item["total_seconds"]
                    != item["worked_seconds"]
                ):
                    raise ValueError("Overtime reconciliation failed")

                for key in ATTENDANCE_KEYS + HOUR_KEYS:
                    summary[key] += item[key]

                summary["days_included"] += 1

            else:
                for key in HOUR_KEYS:
                    item[key] = None

                summary["days_excluded"] += 1

                if item["status"] != "No Active Shifts":
                    summary["partial"] = True

            daily_output.append(item)

        summary["available"] = bool(
            summary["days_included"]
            or not summary["partial"]
        )

        summary["status"] = (
            "Partial / Review"
            if summary["partial"]
            else "Calculated / Preliminary"
        )

        for key in ATTENDANCE_KEYS + HOUR_KEYS:
            grand[key] += summary[key]

        for key in (
            "days_total",
            "days_included",
            "days_excluded",
        ):
            grand[key] += summary[key]

        for key in (
            "partial",
            "contains_open_shift",
            "contains_auto_lunch_estimate",
        ):
            grand[key] = bool(grand[key] or summary[key])

        summaries.append(summary)

    grand["employees"] = len(summaries)

    grand["available"] = bool(
        grand["days_included"]
        or not grand["partial"]
    )

    grand["status"] = (
        "Partial / Review"
        if grand["partial"]
        else "Calculated / Preliminary"
    )

    for total in summaries + [grand]:
        if (
            total["regular_seconds"]
            + total["overtime_seconds"]
            + total["double_time_seconds"]
            != total["worked_seconds"]
        ):
            raise ValueError("Summary overtime mismatch")

        if (
            total["worked_seconds"]
            + total["lunch_seconds"]
            + total["break_seconds"]
            != total["shift_seconds"]
        ):
            raise ValueError("Summary attendance mismatch")

    return {
        "from": first.isoformat(),
        "to": last.isoformat(),
        "workweek_start": "monday",
        "include_open": include_open,
        "calculation_only": True,
        "payroll_approved": False,
        "daily": daily_output,
        "employees": summaries,
        "grand_total": grand,
    }
