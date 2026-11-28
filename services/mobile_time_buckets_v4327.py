"""WCCR_MOBILE_TIME_BUCKETS_V4327

Preliminary attendance time classification only.
No wage, payroll approval, payment or database access.

Input: daily WORKED seconds after authoritative attendance
normalization, with dates in America/Los_Angeles.

Workweek: Monday through Sunday.
Output: mutually exclusive regular/overtime/double-time seconds.

This limited classifier assumes ordinary California non-exempt
overtime rules. Exceptions, alternative schedules and special
classifications require separate review.
"""

from datetime import date, timedelta

DAY_8 = 8 * 3600
DAY_12 = 12 * 3600
WEEK_40 = 40 * 3600


class TimeBucketsError(ValueError):
    pass


def _date(value):
    if type(value) is date:
        return value
    if type(value) is str:
        try:
            result = date.fromisoformat(value)
            if result.isoformat() == value:
                return result
        except ValueError:
            pass
    raise TimeBucketsError("Invalid work date")


def classify(daily_seconds, *, context_complete=False):
    """Classify complete Monday-Sunday workweek context.

    daily_seconds: dict of ISO date -> integer worked seconds.
    Include all seven dates for each touched workweek, with
    authoritative zeroes for days without work.

    Incomplete context is rejected rather than treating
    missing days as zero.
    """
    if context_complete is not True:
        raise TimeBucketsError("Workweek context not verified")

    if not isinstance(daily_seconds, dict) or not daily_seconds:
        raise TimeBucketsError("Missing daily attendance")

    normalized = {}

    for key, seconds in daily_seconds.items():
        day = _date(key)
        if type(seconds) is not int or not 0 <= seconds <= 86400:
            raise TimeBucketsError("Invalid daily worked seconds")
        if day in normalized:
            raise TimeBucketsError("Duplicate work date")
        normalized[day] = seconds

    first = min(normalized)
    last = max(normalized)

    monday = first - timedelta(days=first.weekday())
    sunday = last + timedelta(days=6 - last.weekday())

    expected = {
        monday + timedelta(days=i)
        for i in range((sunday - monday).days + 1)
    }

    if set(normalized) != expected:
        raise TimeBucketsError("Incomplete Monday-Sunday context")

    result = []
    totals = {
        "total_seconds": 0,
        "regular_seconds": 0,
        "overtime_seconds": 0,
        "double_time_seconds": 0,
    }

    week_start = monday

    while week_start <= sunday:
        weekly_straight = 0
        consecutive = 0

        for offset in range(7):
            day = week_start + timedelta(days=offset)
            worked = normalized[day]

            if worked == 0:
                consecutive = 0
                regular = overtime = double_time = 0
            else:
                consecutive += 1

                if consecutive == 7:
                    regular = 0
                    overtime = min(worked, DAY_8)
                    double_time = max(0, worked - DAY_8)
                else:
                    double_time = max(0, worked - DAY_12)
                    daily_ot = min(
                        max(0, worked - DAY_8),
                        DAY_12 - DAY_8,
                    )
                    straight_candidate = min(worked, DAY_8)
                    available = max(
                        0, WEEK_40 - weekly_straight
                    )
                    regular = min(straight_candidate, available)
                    weekly_ot = straight_candidate - regular
                    overtime = daily_ot + weekly_ot
                    weekly_straight += straight_candidate

            if regular + overtime + double_time != worked:
                raise TimeBucketsError("Bucket reconciliation failed")

            entry = {
                "date": day.isoformat(),
                "total_seconds": worked,
                "regular_seconds": regular,
                "overtime_seconds": overtime,
                "double_time_seconds": double_time,
            }
            result.append(entry)

            for key in totals:
                totals[key] += entry[key]

        week_start += timedelta(days=7)

    if (
        totals["regular_seconds"]
        + totals["overtime_seconds"]
        + totals["double_time_seconds"]
        != totals["total_seconds"]
    ):
        raise TimeBucketsError("Total reconciliation failed")

    return {
        "status": "PRELIMINARY_TIME_ONLY",
        "workweek_start": "monday",
        "payroll_approved": False,
        "ready_for_payment": False,
        **totals,
        "days": result,
    }
