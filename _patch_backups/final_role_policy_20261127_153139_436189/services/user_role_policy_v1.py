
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

    if target is None:
        return False

    actor_id = getattr(actor, "id", None)
    target_id = getattr(target, "id", None)

    if actor_id is None or target_id is None:
        return False

    if actor_id == target_id:
        return False

    target_role = normalized_role(target)

    if target_role not in VALID_ROLES:
        return False

    if (
        normalized_role(actor) == "admin"
        and target_role == "superadmin"
    ):
        return False

    return True


def assignable_roles(actor, target):

    if not can_edit_target_role(actor, target):
        return ()

    if normalized_role(actor) == "superadmin":
        return ROLE_OPTIONS

    return tuple(
        (value, caption)
        for value, caption in ROLE_OPTIONS
        if value != "superadmin"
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
