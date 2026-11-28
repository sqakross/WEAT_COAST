"""Administrative attendance operations.

All writes must use the existing attendance tables.
Administrative events never represent biometric verification.
"""

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import json

PACIFIC = ZoneInfo("America/Los_Angeles")


class AdminShiftError(ValueError):
    pass


def utc(value):
    if not isinstance(value, datetime):
        raise AdminShiftError("Invalid timestamp.")

    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)

    return value.astimezone(timezone.utc)


def local_to_utc(value):
    try:
        local = datetime.fromisoformat(value)
    except (ValueError, TypeError) as exc:
        raise AdminShiftError("Invalid local date/time.") from exc

    if local.tzinfo is not None:
        raise AdminShiftError("Expected Pacific local time.")

    candidates = set()

    for fold in (0, 1):
        candidate = local.replace(
            tzinfo=PACIFIC, fold=fold
        ).astimezone(timezone.utc)

        restored = candidate.astimezone(
            PACIFIC
        ).replace(tzinfo=None)

        if restored == local:
            candidates.add(candidate)

    if len(candidates) != 1:
        raise AdminShiftError(
            "Ambiguous or nonexistent Pacific local time."
        )

    return candidates.pop()


def overlaps(start, end, other_start, other_end):
    start = utc(start)
    end = utc(end)
    other_start = utc(other_start)

    if other_end is None:
        return other_start < end

    return (
        start < utc(other_end)
        and other_start < end
    )


def validate_input(
    start,
    end,
    reason,
    lunch_mode,
    periods,
    now=None,
):
    now = utc(now or datetime.now(timezone.utc))
    start = utc(start)
    end = utc(end)

    if not start < end:
        raise AdminShiftError(
            "Clock Out must be after Clock In."
        )

    if end > now:
        raise AdminShiftError(
            "Future shifts are not allowed."
        )

    if end - start > timedelta(hours=24):
        raise AdminShiftError(
            "Shift exceeds 24 hours."
        )

    reason = (reason or "").strip()

    if not 4 <= len(reason) <= 1000:
        raise AdminShiftError(
            "Reason must contain 4-1000 characters."
        )

    if lunch_mode not in (
        "policy", "manual", "none"
    ):
        raise AdminShiftError("Invalid lunch mode.")

    if not isinstance(periods, list):
        raise AdminShiftError("Invalid intervals.")

    if len(periods) > 50:
        raise AdminShiftError("Too many intervals.")

    normalized = []

    for item in periods:
        if not isinstance(item, dict):
            raise AdminShiftError("Invalid interval.")

        kind = item.get("kind")

        if kind not in ("Lunch", "Break"):
            raise AdminShiftError("Invalid interval type.")

        left = utc(item.get("start"))
        right = utc(item.get("end"))

        if not start <= left < right <= end:
            raise AdminShiftError(
                "Interval outside shift."
            )

        if kind == "Lunch" and lunch_mode != "manual":
            raise AdminShiftError(
                "Recorded lunch requires manual mode."
            )

        normalized.append({
            "kind": kind,
            "start": left,
            "end": right,
        })

    normalized.sort(
        key=lambda item: item["start"]
    )

    for previous, current in zip(
        normalized, normalized[1:]
    ):
        if current["start"] < previous["end"]:
            raise AdminShiftError(
                "Break/Lunch intervals overlap."
            )

    if lunch_mode == "manual" and not any(
        p["kind"] == "Lunch" for p in normalized
    ):
        raise AdminShiftError(
            "Recorded lunch interval required."
        )

    return {
        "start": start,
        "end": end,
        "reason": reason,
        "lunch_mode": lunch_mode,
        "periods": normalized,
    }



def _guard_saved_retro_lunch(conn, employee_id, start, end):
    """Prevent stale daily allocations after administrative additions."""
    # WCCR_ADMIN_RETRO_LUNCH_GUARD_V1
    from datetime import timedelta, timezone
    from zoneinfo import ZoneInfo

    if not conn.in_transaction:
        raise RuntimeError(
            "Attendance write transaction required."
        )

    if start.tzinfo is None or end.tzinfo is None:
        raise AdminShiftError(
            "Timezone-aware shift timestamps required."
        )

    if end <= start:
        raise AdminShiftError(
            "Invalid shift interval."
        )

    exists = conn.execute(
        "SELECT 1 FROM sqlite_master "
        "WHERE type='table' AND name=?",
        ("employee_time_retro_lunch_v1",)
    ).fetchone()

    if not exists:
        return

    pacific = ZoneInfo("America/Los_Angeles")

    first = start.astimezone(pacific).date()

    last = (
        end.astimezone(timezone.utc)
        - timedelta(microseconds=1)
    ).astimezone(pacific).date()

    conflict = conn.execute(
        "SELECT work_date "
        "FROM employee_time_retro_lunch_v1 "
        "WHERE user_id=? "
        "AND work_date>=? AND work_date<=? "
        "ORDER BY work_date LIMIT 1",
        (
            employee_id,
            first.isoformat(),
            last.isoformat(),
        )
    ).fetchone()

    if conflict is not None:
        raise AdminShiftError(
            "Recalculated Lunch exists for "
            + str(conflict[0])
            + ". Use Undo Lunch before adding a shift."
        )


def add_completed_shift(
    *,
    actor,
    employee_id,
    start,
    end,
    reason,
    lunch_mode,
    periods,
):
    from sqlalchemy import select, update
    from extensions import db
    from models import User
    from services.attendance_admin_permissions_v1 import (
        require_admin_shift_action,
    )
    from services.employee_time_tracking_service import (
        EmployeeTimeTrackingService,
    )
    from services.employee_time_tracking_models import (
        EmployeeShift,
        EmployeeTimeEvent,
        EmployeeTimeAudit,
    )
    from services.attendance_review_v73 import (
        AttendanceReviewRevision,
        validate_revision,
    )

    require_admin_shift_action(actor, "add_shift")

    if type(employee_id) is not int or employee_id < 1:
        raise AdminShiftError("Invalid employee.")

    data = validate_input(
        start, end, reason, lunch_mode, periods
    )

    validate_revision(
        data["start"],
        data["end"],
        data["periods"],
        data["reason"],
    )

    actor_id = actor.id

    try:
        # Obtain SQLite write lock before checking overlap.
        # No employee setting is actually changed.
        locked = db.session.execute(
            update(User)
            .where(User.id == employee_id)
            .values(
                employee_time_tracking_enabled=
                    User.employee_time_tracking_enabled
            )
            .execution_options(
                synchronize_session=False
            )
        )

        if locked.rowcount != 1:
            raise AdminShiftError("Employee not found.")

        require_admin_shift_action(actor, "add_shift")

        employee = db.session.get(
            User, employee_id,
            populate_existing=True
        )

        if (
            not employee.is_active
            or not EmployeeTimeTrackingService.eligible(
                employee
            )
        ):
            raise AdminShiftError(
                "Employee is not eligible for time tracking."
            )

        _guard_saved_retro_lunch(
            db.session.connection().connection.driver_connection,
            employee_id,
            data["start"],
            data["end"],
        )

        shifts = db.session.execute(
            select(EmployeeShift)
            .where(EmployeeShift.user_id == employee_id)
        ).scalars().all()

        revisions = {}

        if shifts:
            rows = db.session.execute(
                select(AttendanceReviewRevision)
                .where(
                    AttendanceReviewRevision.shift_id.in_(
                        [s.id for s in shifts]
                    )
                )
                .order_by(
                    AttendanceReviewRevision.revision.desc(),
                    AttendanceReviewRevision.id.desc()
                )
            ).scalars().all()

            # WCCR_ADMIN_SHIFT_OVERLAP_V2
            for row in rows:
                if row.status in ("pending", "approved"):
                    revisions.setdefault(
                        row.shift_id, []
                    ).append(row)

        for existing in shifts:
            if existing.status == "voided":
                continue

            intervals = [
                (existing.started_at, existing.ended_at)
            ]

            # Protect all pending and approved intervals.
            for revision in revisions.get(existing.id, []):
                intervals.append((
                    revision.started_at_utc,
                    revision.ended_at_utc,
                ))

            for left, right in intervals:
                if overlaps(
                    data["start"],
                    data["end"],
                    left,
                    right,
                ):
                    raise AdminShiftError(
                        "Overlapping shift: "
                        + str(existing.id)
                    )

        auto_lunch = (
            data["lunch_mode"] == "policy"
            and bool(employee.employee_auto_lunch_enabled)
        )

        shift = EmployeeShift(
            user_id=employee_id,
            started_at=data["start"],
            ended_at=data["end"],
            status="closed",
            requires_review=False,
            auto_lunch_enabled=auto_lunch,
        )

        db.session.add(shift)
        db.session.flush()

        note = (
            "Administrative Add Shift; actor_id="
            + str(actor_id)
        )

        def event(kind, when):
            db.session.add(EmployeeTimeEvent(
                shift_id=shift.id,
                user_id=employee_id,
                event_type=kind,
                occurred_at=when,
                note=note,
            ))

        event("LOGIN", data["start"])

        for period in data["periods"]:
            kind = period["kind"].upper()
            event(kind + "_START", period["start"])
            event(kind + "_END", period["end"])

        event("END_SHIFT", data["end"])

        db.session.add(EmployeeTimeAudit(
            shift_id=shift.id,
            changed_by_user_id=actor_id,
            field_name="administrative_add_shift",
            old_value=None,
            new_value=json.dumps({
                "employee_id": employee_id,
                "clock_in": data["start"].isoformat(),
                "clock_out": data["end"].isoformat(),
                "lunch_mode": data["lunch_mode"],
                "auto_lunch_enabled": auto_lunch,
                "periods": [
                    {
                        "kind": p["kind"],
                        "start": p["start"].isoformat(),
                        "end": p["end"].isoformat(),
                    }
                    for p in data["periods"]
                ],
                "source": "administrative",
            }),
            reason=data["reason"],
        ))

        db.session.flush()
        shift_id = shift.id
        db.session.commit()

        return shift_id

    except Exception:
        db.session.rollback()
        raise
