"""Central Primary Superadmin security policy."""

from pathlib import Path
import json

POLICY_VERSION = 1

CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "instance"
    / "primary_superadmin.json"
)

ROLES = frozenset({
    "superadmin",
    "admin",
    "manager",
    "accounting",
    "technician",
    "delivery",
    "user",
    "viewer",
})


def read_owner_id():
    try:
        data = json.loads(
            CONFIG_PATH.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as error:
        raise RuntimeError(
            "Primary Superadmin configuration unavailable"
        ) from error

    if (
        not isinstance(data, dict)
        or set(data) != {
            "version",
            "primary_superadmin_id",
        }
        or type(data["version"]) is not int
        or data["version"] != POLICY_VERSION
    ):
        raise RuntimeError(
            "Invalid Primary Superadmin configuration"
        )

    owner_id = data["primary_superadmin_id"]

    if type(owner_id) is not int or owner_id <= 0:
        raise RuntimeError(
            "Invalid Primary Superadmin identity"
        )

    return owner_id


def role_of(user):
    return str(
        getattr(user, "role", "") or ""
    ).strip().lower()


def user_id(user):
    value = getattr(user, "id", None)

    if type(value) is int and value > 0:
        return value

    return None


def active_actor(actor):
    return bool(
        actor is not None
        and user_id(actor) is not None
        and getattr(actor, "is_authenticated", False)
        and getattr(actor, "is_active", False)
    )


def is_primary_superadmin(actor):
    owner_id = read_owner_id()

    return bool(
        active_actor(actor)
        and role_of(actor) == "superadmin"
        and user_id(actor) == owner_id
    )


def is_protected_owner(target):
    return user_id(target) == read_owner_id()


def superadmin_status(user):
    owner_id = read_owner_id()

    if user_id(user) == owner_id:
        if role_of(user) != "superadmin":
            raise RuntimeError(
                "Primary owner role integrity violation"
            )

        return "PRIMARY"

    if role_of(user) == "superadmin":
        return "DELEGATED"

    return None


def can_enter_user_management(actor):
    return bool(
        active_actor(actor)
        and role_of(actor) in {
            "admin",
            "superadmin",
        }
    )


def can_manage_target_security(actor, target):
    owner_id = read_owner_id()

    if not can_enter_user_management(actor):
        return False

    if (
        user_id(target) is None
        or role_of(target) not in ROLES
    ):
        return False

    actor_role = role_of(actor)

    primary = (
        actor_role == "superadmin"
        and user_id(actor) == owner_id
    )

    if (
        user_id(target) == owner_id
        or role_of(target) == "superadmin"
    ):
        return primary

    return True


def can_assign_role_boundary(actor, target, new_role):
    if (
        not isinstance(new_role, str)
        or new_role not in ROLES
    ):
        return False

    if not can_manage_target_security(actor, target):
        return False

    if user_id(actor) == user_id(target):
        return False

    if is_protected_owner(target):
        return False

    if new_role == "superadmin":
        return is_primary_superadmin(actor)

    return True


def can_create_role_boundary(actor, new_role):
    if (
        not isinstance(new_role, str)
        or new_role not in ROLES
        or not can_enter_user_management(actor)
    ):
        return False

    if new_role == "superadmin":
        return is_primary_superadmin(actor)

    return True


def can_delete_target_boundary(actor, target):
    if not can_manage_target_security(actor, target):
        return False

    if user_id(actor) == user_id(target):
        return False

    return not is_protected_owner(target)


def can_transfer_ownership(actor, target):
    return bool(
        is_primary_superadmin(actor)
        and user_id(target) is not None
        and user_id(target) != user_id(actor)
        and role_of(target) == "superadmin"
        and getattr(target, "is_active", False)
    )
