
# WCCR_UNIFIED_USER_ROLE_POLICY_V1

from services.erp_access_service import ErpAccessService

ROLE_OPTIONS = (
    ("superadmin", "Superadmin"),
    ("admin", "Admin"),
    ("manager", "Manager"),
    ("accounting", "Accounting"),
    ("technician", "Technician"),
    ("delivery", "Delivery"),
    ("user", "User"),
    ("viewer", "Viewer"),
)

VALID_ROLES = frozenset(
    value for value, caption in ROLE_OPTIONS
)


def normalized_role(user):
    return (
        getattr(user, "role", "") or ""
    ).strip().lower()


def active_actor(actor):
    return (
        actor is not None
        and bool(getattr(actor, "is_authenticated", False))
        and bool(getattr(actor, "is_active", False))
    )


def can_manage_roles(actor):

    if not active_actor(actor):
        return False

    role = normalized_role(actor)

    if role == "superadmin":
        return True

    if role != "admin":
        return False

    if not ErpAccessService.is_allowed(
        actor,
        "erp.users.access",
        default_allowed=True,
    ):
        return False

    if not ErpAccessService.is_allowed(
        actor,
        "erp.users.edit",
        default_allowed=True,
    ):
        return False

    return (
        ErpAccessService.get_override(
            actor,
            "erp.users.change_role",
        ) == "ALLOW"
    )


def can_edit_target_role(actor, target):
    if not can_manage_roles(actor):
        return False

    from services.primary_superadmin_v1 import (
        can_assign_role_boundary,
    )

    return any(
        can_assign_role_boundary(actor, target, role)
        for role, caption in ROLE_OPTIONS
    )


def assignable_roles(actor, target):
    if not can_manage_roles(actor):
        return ()

    from services.primary_superadmin_v1 import (
        can_assign_role_boundary,
    )

    return tuple(
        (value, caption)
        for value, caption in ROLE_OPTIONS
        if can_assign_role_boundary(
            actor, target, value
        )
    )


def validate_role_change(
    actor,
    target,
    new_role,
    *,
    expected_role,
    has_open_shift,
    superadmin_count,
):

    if new_role not in VALID_ROLES:
        raise ValueError("Invalid role")

    if expected_role not in VALID_ROLES:
        raise ValueError("Invalid expected role")

    old_role = normalized_role(target)

    if old_role != expected_role:
        raise ValueError(
            "Employee role changed. Reload and try again."
        )

    allowed = {
        value for value, caption
        in assignable_roles(actor, target)
    }

    if new_role not in allowed:
        raise PermissionError(
            "Change User Roles permission is required"
        )

    if new_role == old_role:
        return False

    if (
        old_role == "superadmin"
        and new_role != "superadmin"
        and superadmin_count <= 1
    ):
        raise ValueError(
            "Cannot remove the last Superadmin"
        )

    if (
        new_role == "technician"
        and old_role != "technician"
        and has_open_shift
    ):
        raise ValueError(
            "Employee must finish the active shift "
            "before changing role to Technician"
        )

    return True
