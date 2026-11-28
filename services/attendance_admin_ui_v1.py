
"""Permission-aware administrative attendance controls."""

from datetime import datetime
from zoneinfo import ZoneInfo

from services.attendance_admin_permissions_v1 import (
    can_admin_shift_action,
)
from services.employee_time_settings import (
    make_csrf_token,
)


def build_admin_attendance_ui(
    db, actor, attendance_data, section
):
    from models import User
    from sqlalchemy import select
    from services.attendance_admin_http_v1 import (
        HTTP_ENABLED,
    )

    context = {
        "enabled": False,
        "add_shift": False,
        "clock_in": False,
        "clock_out": False,
        "employees": [],
        "clock_in_employees": [],
        "clock_out_tokens": {},
        "today": datetime.now(
            ZoneInfo("America/Los_Angeles")
        ).date().isoformat(),
    }

    if not HTTP_ENABLED or not attendance_data:
        return context

    if section not in (
        "overview", "attendance", "timesheets"
    ):
        return context

    context["add_shift"] = (
        section in ("overview", "timesheets")
        and can_admin_shift_action(actor, "add_shift")
    )

    context["clock_in"] = (
        section in ("overview", "attendance")
        and can_admin_shift_action(actor, "clock_in")
    )

    context["clock_out"] = (
        section in ("overview", "attendance")
        and can_admin_shift_action(actor, "clock_out")
    )

    context["enabled"] = any(
        context[key]
        for key in (
            "add_shift", "clock_in", "clock_out"
        )
    )

    if not context["enabled"]:
        return context

    active_users = {
        int(row["user_id"])
        for row in attendance_data.get("working", [])
        if row.get("open")
    }

    if context["add_shift"] or context["clock_in"]:
        # WCCR_ADMIN_UI_ACTIVE_PROPERTY_FIX_V1
        from sqlalchemy.orm import lazyload, load_only

        rows = db.session.execute(
            select(User).options(
                lazyload("*"),
                load_only(
                    User.employee_auto_lunch_enabled,
                    User.employee_time_tracking_enabled,
                    User.id,
                    User.role,
                    User.username,
                ),
            ).where(
                User.role != "technician",
                User.employee_time_tracking_enabled.is_(True),
            ).order_by(
                User.username, User.id
            )
        ).scalars().all()

        for user in rows:
            if not user.is_active:
                continue

            user_id = user.id
            username = user.username
            auto_lunch = user.employee_auto_lunch_enabled
            employee = {
                "id": int(user_id),
                "name": username,
                "auto_lunch": bool(auto_lunch),
                "csrf": make_csrf_token(
                    actor.id, user_id
                ),
            }

            if context["add_shift"]:
                context["employees"].append(employee)

            if (
                context["clock_in"]
                and int(user_id) not in active_users
            ):
                context["clock_in_employees"].append(
                    employee
                )

    if context["clock_out"]:
        for row in attendance_data.get("working", []):
            if not row.get("open"):
                continue

            shift_id = int(row["shift_id"])
            user_id = int(row["user_id"])

            context["clock_out_tokens"][shift_id] = (
                make_csrf_token(actor.id, user_id)
            )

    return context
