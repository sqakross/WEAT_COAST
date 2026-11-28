
"""Internal access profile mutation primitives.

Not an authorization boundary.
Must not be exposed directly through HTTP.
Caller must enforce delegation policy and audit.
"""

# WCCR_USER_ACCESS_PROFILE_WRITE_V1

from datetime import datetime, timezone
from sqlalchemy import text

from services.user_access_profile_v1 import (
    read_access_profile,
    AccessProfile,
)


def _require_transaction(session):
    connection = session.connection()

    if connection.dialect.name != "sqlite":
        raise RuntimeError("Unsupported database")

    raw = connection.connection.driver_connection

    if not raw.in_transaction:
        raise RuntimeError(
            "Access profile requires a write transaction"
        )


def _validate_ids(actor_id, target_id):
    for uid in (actor_id, target_id):
        if type(uid) is not int or uid < 1:
            raise ValueError("Invalid employee ID")

    if actor_id == target_id:
        raise PermissionError(
            "Own access profile cannot be replaced"
        )


def _clear_profile(session, target_id):
    params = {"uid": target_id}

    session.execute(
        text(
            "DELETE FROM erp_access_override "
            "WHERE user_id=:uid"
        ),
        params,
    )

    session.execute(
        text(
            "DELETE FROM user_permission "
            "WHERE user_id=:uid"
        ),
        params,
    )

    session.execute(
        text(
            "DELETE FROM user_warehouse_access "
            "WHERE user_id=:uid"
        ),
        params,
    )


def stage_copy_admin_profile(
    session,
    *,
    actor_id,
    target_id,
):
    _validate_ids(actor_id, target_id)
    _require_transaction(session)

    actor = read_access_profile(
        session, actor_id
    )

    target = read_access_profile(
        session, target_id
    )

    if actor.role != "admin":
        raise PermissionError(
            "Copy source must be Admin"
        )

    if target.role != "admin":
        raise PermissionError(
            "Copy destination must be Admin"
        )

    if actor == target:
        return target

    now = datetime.now(
        timezone.utc
    ).replace(tzinfo=None)

    params = {
        "actor": actor_id,
        "target": target_id,
        "now": now,
    }

    _clear_profile(session, target_id)

    session.execute(
        text(
            "INSERT INTO erp_access_override "
            "(user_id, permission_code, effect, "
            "created_at, created_by_id, "
            "updated_at, updated_by_id) "
            "SELECT :target, permission_code, effect, "
            ":now, :actor, :now, :actor "
            "FROM erp_access_override "
            "WHERE user_id=:actor"
        ),
        params,
    )

    session.execute(
        text(
            "INSERT INTO user_permission "
            "(user_id, permission_id, "
            "granted_by_id, granted_at) "
            "SELECT :target, permission_id, "
            ":actor, :now "
            "FROM user_permission "
            "WHERE user_id=:actor"
        ),
        params,
    )

    session.execute(
        text(
            "INSERT INTO user_warehouse_access "
            "(user_id, warehouse_id, "
            "is_default, is_active, "
            "created_at, created_by_id) "
            "SELECT :target, warehouse_id, "
            "is_default, is_active, "
            ":now, :actor "
            "FROM user_warehouse_access "
            "WHERE user_id=:actor"
        ),
        params,
    )

    after = read_access_profile(
        session, target_id
    )

    if after != actor:
        raise RuntimeError(
            "Copied Admin profile does not match source"
        )

    return after


def stage_clear_individual_access(
    session,
    *,
    actor_id,
    target_id,
):
    _validate_ids(actor_id, target_id)
    _require_transaction(session)

    actor = read_access_profile(
        session, actor_id
    )

    target = read_access_profile(
        session, target_id
    )

    if actor.role not in {
        "admin", "superadmin"
    }:
        raise PermissionError(
            "Administrative actor required"
        )

    if target.role in {
        "admin", "superadmin"
    }:
        raise PermissionError(
            "Privileged profile reset is prohibited"
        )

    _clear_profile(session, target_id)

    after = read_access_profile(
        session, target_id
    )

    expected = AccessProfile(
        role=target.role,
        erp_overrides=(),
        appliance_permissions=(),
        warehouse_access=(),
    )

    if after != expected:
        raise RuntimeError(
            "Individual access reset failed"
        )

    return after
