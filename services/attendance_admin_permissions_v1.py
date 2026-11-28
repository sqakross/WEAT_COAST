"""WCCR administrative shift permissions.

Independent server-side authorization for administrative
shift creation, Clock In and Clock Out.
"""

ADMIN_SHIFT_PERMISSIONS = {
    "add_shift": "erp.attendance.add_shift",
    "clock_in": "erp.attendance.clock_in",
    "clock_out": "erp.attendance.clock_out",
}


def can_admin_shift_action(actor, action):
    from services.erp_permission_registry import ERP_PERMISSION_CODES
    from services.erp_access_service import ErpAccessService

    if actor is None:
        return False

    if not getattr(actor, "is_authenticated", False):
        return False

    if not getattr(actor, "is_active", False):
        return False

    user_id = getattr(actor, "id", None)

    if type(user_id) is not int or user_id < 1:
        return False

    if not isinstance(action, str):
        return False

    permission = ADMIN_SHIFT_PERMISSIONS.get(action)

    if permission is None:
        return False

    if permission not in ERP_PERMISSION_CODES:
        return False

    role = (
        getattr(actor, "role", "") or ""
    ).strip().lower()

    if role == "superadmin":
        return True

    return (
        ErpAccessService.get_override(
            actor, permission
        ) == ErpAccessService.EFFECT_ALLOW
    )


def require_admin_shift_action(actor, action):
    if not can_admin_shift_action(actor, action):
        raise PermissionError(
            "Administrative shift permission denied."
        )

    return True
