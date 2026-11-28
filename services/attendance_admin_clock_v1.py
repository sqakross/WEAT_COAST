"""WCCR administrative Clock In and Clock Out.

Uses existing attendance tables.
Does not impersonate mobile biometric authorization.
"""

from datetime import datetime, timezone
import json

from sqlalchemy import select, update

from extensions import db
from models import User

from services.attendance_admin_permissions_v1 import (
    require_admin_shift_action,
)

from services.attendance_admin_shift_v1 import (
    AdminShiftError,
    utc,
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
)


def validate_reason(reason):
    if not isinstance(reason, str):
        raise AdminShiftError("Reason is required.")

    reason = reason.strip()

    if not 4 <= len(reason) <= 1000:
        raise AdminShiftError(
            "Reason must contain 4-1000 characters."
        )

    return reason


def validate_id(value):
    if type(value) is not int or value < 1:
        raise AdminShiftError("Invalid identifier.")

    return value


def validate_clock_out(
    actual_shift_id,
    expected_shift_id,
    started_at,
    now,
):
    validate_id(expected_shift_id)

    if actual_shift_id != expected_shift_id:
        raise AdminShiftError(
            "Active shift changed. Refresh the page."
        )

    if utc(now) <= utc(started_at):
        raise AdminShiftError(
            "Clock Out must be after Clock In."
        )


def unfinished_pauses(event_types):
    opened = set()
    inconsistent = False

    for kind in event_types:
        if kind in ("LUNCH_START", "BREAK_START"):
            pause = kind.split("_")[0]

            if opened:
                inconsistent = True

            opened.add(pause)

        elif kind in ("LUNCH_END", "BREAK_END"):
            pause = kind.split("_")[0]

            if pause not in opened:
                inconsistent = True
            else:
                opened.remove(pause)

    return bool(opened) or inconsistent


def lock_employee(employee_id):
    validate_id(employee_id)

    # Serialize administrative attendance writes
    # using the same SQLite write lock as Add Shift.
    result = db.session.execute(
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

    if result.rowcount != 1:
        raise AdminShiftError("Employee not found.")

    return db.session.get(
        User,
        employee_id,
        populate_existing=True,
    )


def active_shift(employee_id):
    return db.session.execute(
        select(EmployeeShift)
        .where(
            EmployeeShift.user_id == employee_id,
            EmployeeShift.ended_at.is_(None),
        )
        .order_by(EmployeeShift.id.desc())
    ).scalars().first()


def ensure_no_overlap(employee_id, start, end=None,
                      exclude_shift_id=None):

    shifts = db.session.execute(
        select(EmployeeShift)
        .where(EmployeeShift.user_id == employee_id)
    ).scalars().all()

    for shift in shifts:
        if shift.id == exclude_shift_id:
            continue

        if shift.status == "voided":
            continue

        intervals = [
            (shift.started_at, shift.ended_at)
        ]

        revisions = db.session.execute(
            select(AttendanceReviewRevision)
            .where(
                AttendanceReviewRevision.shift_id
                    == shift.id,
                AttendanceReviewRevision.status.in_(
                    ("pending", "approved")
                ),
            )
        ).scalars().all()

        intervals.extend(
            (r.started_at_utc, r.ended_at_utc)
            for r in revisions
        )

        for left, right in intervals:
            left = utc(left)

            if right is not None:
                right = utc(right)

            if (
                (right is None or utc(start) < right)
                and
                (end is None or left < utc(end))
            ):
                raise AdminShiftError(
                    "Overlapping shift: "
                    + str(shift.id)
                )


def write_event(shift, actor_id, kind, now):
    db.session.add(EmployeeTimeEvent(
        shift_id=shift.id,
        user_id=shift.user_id,
        event_type=kind,
        occurred_at=now,
        note=(
            "Administrative "
            + kind
            + "; actor_id="
            + str(actor_id)
        ),
    ))


def write_audit(
    shift,
    actor_id,
    action,
    reason,
    old_value,
    new_value,
):
    db.session.add(EmployeeTimeAudit(
        shift_id=shift.id,
        changed_by_user_id=actor_id,
        field_name=action,
        old_value=(
            json.dumps(old_value)
            if old_value is not None
            else None
        ),
        new_value=json.dumps(new_value),
        reason=reason,
    ))


def clock_in(*, actor, employee_id, reason):
    require_admin_shift_action(actor, "clock_in")

    validate_id(employee_id)
    reason = validate_reason(reason)
    actor_id = actor.id

    try:
        employee = lock_employee(employee_id)

        require_admin_shift_action(
            actor, "clock_in"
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

        if active_shift(employee_id) is not None:
            raise AdminShiftError(
                "Employee already has an active shift."
            )

        now = datetime.now(timezone.utc)

        ensure_no_overlap(employee_id, now)

        auto_lunch = bool(
            employee.employee_auto_lunch_enabled
        )

        shift = EmployeeShift(
            user_id=employee_id,
            started_at=now,
            ended_at=None,
            status="open",
            requires_review=False,
            auto_lunch_enabled=auto_lunch,
        )

        db.session.add(shift)
        db.session.flush()

        write_event(
            shift, actor_id, "LOGIN", now
        )

        write_audit(
            shift,
            actor_id,
            "administrative_clock_in",
            reason,
            None,
            {
                "source": "administrative",
                "employee_id": employee_id,
                "clock_in": now.isoformat(),
                "auto_lunch_enabled": auto_lunch,
                "biometric_verified": False,
            },
        )

        db.session.flush()

        shift_id = shift.id

        db.session.commit()

        return shift_id

    except Exception:
        db.session.rollback()
        raise


def clock_out(
    *,
    actor,
    employee_id,
    expected_shift_id,
    reason,
):
    require_admin_shift_action(actor, "clock_out")

    validate_id(employee_id)
    validate_id(expected_shift_id)
    reason = validate_reason(reason)
    actor_id = actor.id

    try:
        lock_employee(employee_id)

        require_admin_shift_action(
            actor, "clock_out"
        )

        shift = active_shift(employee_id)

        if shift is None:
            raise AdminShiftError(
                "Employee has no active shift."
            )

        now = datetime.now(timezone.utc)

        validate_clock_out(
            shift.id,
            expected_shift_id,
            shift.started_at,
            now,
        )

        ensure_no_overlap(
            employee_id,
            shift.started_at,
            now,
            exclude_shift_id=shift.id,
        )

        events = db.session.execute(
            select(EmployeeTimeEvent)
            .where(
                EmployeeTimeEvent.shift_id == shift.id
            )
            .order_by(
                EmployeeTimeEvent.occurred_at,
                EmployeeTimeEvent.id,
            )
        ).scalars().all()

        pause_review = unfinished_pauses(
            [event.event_type for event in events]
        )

        previous = {
            "status": shift.status,
            "requires_review": bool(
                shift.requires_review
            ),
            "clock_out": None,
        }

        shift.ended_at = now

        # Administrative closure requires review.
        # Do not silently approve employee hours.
        # WCCR_ADMIN_CLOCK_STATUS_V2
        review_required = bool(
            shift.requires_review
            or pause_review
            or shift.status == 'pending_review'
        )
        shift.status = (
            'pending_review' if review_required
            else 'closed'
        )
        shift.requires_review = review_required

        # WCCR_ADMIN_CLOCK_PAUSE_V2
        if pause_review:
            write_event(
                shift, actor_id, "PAUSE_UNCLOSED", now
            )

        write_event(
            shift, actor_id, "END_SHIFT", now
        )

        write_audit(
            shift,
            actor_id,
            "administrative_clock_out",
            reason,
            previous,
            {
                "source": "administrative",
                "employee_id": employee_id,
                "clock_out": now.isoformat(),
                "requires_review": bool(shift.requires_review),
                "unfinished_pause": pause_review,
                "biometric_verified": False,
            },
        )

        db.session.flush()

        shift_id = shift.id

        db.session.commit()

        return shift_id

    except Exception:
        db.session.rollback()
        raise
