# WCCR_FINAL_ATOMIC_POLICY_LIFECYCLE_V1

from services.primary_superadmin_v1 import (
    is_primary_superadmin,
)

from services.user_delegation_policy_store_v1 import (
    stage_clear_policy,
    read_policy,
    require_transaction,
)


def stage_primary_policy_cleanup(
    session,
    *,
    actor,
    target_id,
    audit_id,
    source,
):
    if not is_primary_superadmin(actor):
        raise PermissionError(
            "Primary authorization required"
        )

    if type(target_id) is not int or target_id <= 0:
        raise ValueError("Invalid target ID")

    if type(audit_id) is not int or audit_id <= 0:
        raise ValueError("Invalid audit ID")

    if actor.id == target_id:
        raise PermissionError("Self assignment denied")

    if source not in {
        "create_user",
        "manage_users",
        "employee_settings",
    }:
        raise ValueError("Invalid assignment source")

    session.flush()

    connection = session.connection()

    if connection.dialect.name != "sqlite":
        raise RuntimeError("Unsupported database")

    raw = connection.connection.driver_connection

    require_transaction(raw)

    row = raw.execute(
        '''
        SELECT
            actor_user_id,
            actor_role,
            target_user_id,
            new_role,
            source
        FROM user_role_assignment_audit_v1
        WHERE id = ?
        ''',
        (audit_id,),
    ).fetchone()

    if row is None:
        raise RuntimeError("Assignment audit missing")

    if (
        row[0] != actor.id
        or row[1] != "superadmin"
        or row[2] != target_id
        or row[4] != source
    ):
        raise PermissionError(
            "Primary assignment audit mismatch"
        )

    latest = raw.execute(
        '''
        SELECT id
        FROM user_role_assignment_audit_v1
        WHERE target_user_id = ?
        ORDER BY id DESC
        LIMIT 1
        ''',
        (target_id,),
    ).fetchone()

    if latest is None or latest[0] != audit_id:
        raise PermissionError("Stale assignment audit")

    target = raw.execute(
        "SELECT role FROM user WHERE id = ?",
        (target_id,),
    ).fetchone()

    if target is None or target[0] != row[3]:
        raise RuntimeError("Target role mismatch")

    if source == "create_user":
        if read_policy(raw, target_id) is not None:
            raise RuntimeError(
                "Unexpected policy on newly created employee"
            )

        return 0

    removed = stage_clear_policy(raw, target_id)

    if read_policy(raw, target_id) is not None:
        raise RuntimeError("Policy cleanup failed")

    return removed
