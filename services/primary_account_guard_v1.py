"""Primary account protection."""

from services.primary_superadmin_v1 import (
    is_primary_superadmin,
    is_protected_owner,
)

VALID_ROLES = frozenset({
    "superadmin", "admin", "manager",
    "accounting", "technician",
    "delivery", "user", "viewer",
})


def role_of(user):
    return str(
        getattr(user, "role", "") or ""
    ).strip().lower()


def active(user):
    return bool(
        getattr(user, "is_authenticated", False)
        and getattr(user, "is_active", False)
    )


def creation_allowed(actor, requested_role):
    if not active(actor):
        return False

    requested_role = str(
        requested_role or ""
    ).strip().lower()

    if requested_role not in VALID_ROLES:
        return False

    # Admin creation remains staged until
    # restricted delegation is certified.
    if role_of(actor) != "superadmin":
        return False

    if requested_role == "superadmin":
        return is_primary_superadmin(actor)

    return True


def account_allowed(actor, target, action):
    # WCCR_PRIMARY_ONLY_ACCESS_MANAGEMENT
    if action == 'access':
        if not is_primary_superadmin(actor):
            return False
    if not active(actor):
        return False

    if action not in {
        "password", "delete", "edit", "access"
    }:
        return False

    actor_role = role_of(actor)
    target_role = role_of(target)

    actor_id = getattr(actor, "id", None)
    target_id = getattr(target, "id", None)

    if type(actor_id) is not int or actor_id <= 0:
        return False

    if type(target_id) is not int or target_id <= 0:
        return False

    same_user = actor_id == target_id

    if action == "password" and same_user:
        return True

    protected_owner = is_protected_owner(target)

    if action == "delete":
        if same_user or protected_owner:
            return False

    if protected_owner or target_role == "superadmin":
        return (
            actor_role == "superadmin"
            and is_primary_superadmin(actor)
        )

    if action == "password":
        return actor_role in {
            "admin", "superadmin"
        }

    if action == "access":
        return actor_role == "superadmin"

    if action == "edit":
        # Preserve independent Payroll permissions.
        # Existing route checks remain mandatory.
        return True

    return actor_role in {
        "admin", "superadmin"
    }
