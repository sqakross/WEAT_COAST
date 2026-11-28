"""WCCR My Hours: isolated preliminary partial calculation."""

def select_daily_parts(row):
    parts = row["parts"]
    if not isinstance(parts, list) or not parts:
        raise ValueError("Invalid daily attendance parts")

    active = [
        p for p in parts
        if p.get("status") != "voided"
    ]

    excluded = set()
    seen = set()

    for p in active:
        sid = p["shift_id"]

        if type(sid) is not int or sid <= 0 or sid in seen:
            raise ValueError("Invalid shift identity")

        seen.add(sid)

        worked = p.get("worked")
        start = p["daily_start"]
        end = p["daily_end"]

        if (
            type(worked) is not int
            or not 0 <= worked <= 86400
            or p.get("requires_review")
            or p.get("unverified")
            or end <= start
        ):
            excluded.add(sid)

    # Exclude every participant in an overlap.
    # An unrelated shift on the same day remains eligible.
    for index, left in enumerate(active):
        for right in active[index + 1:]:
            if (
                left["daily_start"] < right["daily_end"]
                and right["daily_start"] < left["daily_end"]
            ):
                excluded.add(left["shift_id"])
                excluded.add(right["shift_id"])

    accepted = [
        p for p in active
        if p["shift_id"] not in excluded
    ]

    total = sum(p["worked"] for p in accepted)

    if not 0 <= total <= 86400:
        raise ValueError("Invalid partial daily total")

    return {
        "worked": total,
        "accepted_shift_ids": sorted(
            p["shift_id"] for p in accepted
        ),
        "excluded_shift_ids": sorted(excluded),
        "partial": bool(excluded),
        "contains_open_shift": any(
            p.get("open") for p in accepted
        ),
        "payroll_approved": False,
    }
