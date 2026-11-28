"""Administrative attendance HTTP validation."""

from datetime import date, time
from services.attendance_admin_shift_v1 import (
    AdminShiftError,
    local_to_utc,
    validate_input,
)
from services.attendance_admin_permissions_v1 import (
    require_admin_shift_action,
)
from services.employee_time_settings import (
    verify_csrf_token,
)

HTTP_ENABLED = False


def one(form, name):
    values = form.getlist(name)

    if len(values) != 1:
        raise AdminShiftError(
            "Invalid or duplicate field: " + name
        )

    value = values[0]

    if not isinstance(value, str):
        raise AdminShiftError("Invalid field: " + name)

    return value.strip()


def positive_id(value):
    if not isinstance(value, str) or not value.isascii():
        raise AdminShiftError("Invalid identifier.")

    if not value.isdigit() or len(value) > 10:
        raise AdminShiftError("Invalid identifier.")

    result = int(value)

    if result < 1:
        raise AdminShiftError("Invalid identifier.")

    return result


def parse_date(value):
    try:
        result = date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise AdminShiftError("Invalid work date.") from exc

    if result.isoformat() != value:
        raise AdminShiftError("Invalid work date.")

    return result


def parse_time(value):
    try:
        result = time.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise AdminShiftError("Invalid time.") from exc

    if (
        result.tzinfo is not None
        or result.strftime("%H:%M") != value
    ):
        raise AdminShiftError("Expected HH:MM time.")

    return result


def timestamp(day, value):
    day = parse_date(day)
    value = parse_time(value)

    return local_to_utc(
        day.isoformat() + "T" + value.strftime("%H:%M")
    )


def authorize(actor, employee_id, form, action):
    require_admin_shift_action(actor, action)

    token = one(form, "employee_time_csrf")

    if not verify_csrf_token(
        token, actor.id, employee_id
    ):
        raise PermissionError("Invalid CSRF token.")


def parse_add_shift(form, *, now=None):
    employee_id = positive_id(
        one(form, "employee_id")
    )

    work_date = one(form, "work_date")

    start = timestamp(
        work_date, one(form, "clock_in")
    )

    end = timestamp(
        work_date, one(form, "clock_out")
    )

    reason = one(form, "reason")
    lunch_mode = one(form, "lunch_mode")

    periods = []

    if lunch_mode == "manual":
        periods.append({
            "kind": "Lunch",
            "start": timestamp(
                work_date,
                one(form, "lunch_start")
            ),
            "end": timestamp(
                work_date,
                one(form, "lunch_end")
            ),
        })

    data = validate_input(
        start,
        end,
        reason,
        lunch_mode,
        periods,
        now=now,
    )

    return {
        "employee_id": employee_id,
        "start": data["start"],
        "end": data["end"],
        "reason": data["reason"],
        "lunch_mode": data["lunch_mode"],
        "periods": data["periods"],
    }
