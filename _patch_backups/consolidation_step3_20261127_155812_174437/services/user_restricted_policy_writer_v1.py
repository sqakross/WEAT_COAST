# WCCR_FINAL_RESTRICTED_POLICY_WRITER_V1

from services.primary_superadmin_v1 import (
    is_primary_superadmin,
)

from services.user_delegation_policy_store_v1 import (
    validate_id,
    validate_policy,
    require_transaction,
    read_policy,
)

from services.user_delegation_integrity_v1 import (
    stage_verified_policy,
)

ACTIVATION_ENABLED = False

ORDINARY_ROLES = frozenset({
    "admin",
    "manager",
    "accounting",
    "technician",
    "delivery",
    "user",
    "viewer",
})


def _stage_restricted_policy(
    connection,
    *,
    actor,
    target_id,
    assigned_role,
    audit_id,
    policy,
):
    require_transaction(connection)

    validate_id(actor.id)
    validate_id(target_id)
    validate_id(audit_id)

    if not actor.is_active or not actor.is_authenticated:
        raise PermissionError("Inactive assigning employee")

    if actor.role not in ("admin", "superadmin"):
        raise PermissionError("Unauthorized assigning role")

    if is_primary_superadmin(actor):
        raise PermissionError(
            "Primary must use Primary policy lifecycle"
        )

    if actor.id == target_id:
        raise PermissionError("Self delegation denied")

    if assigned_role not in ORDINARY_ROLES:
        raise PermissionError("Protected target role")

    normalized = validate_policy(policy)

    if normalized.get("scope_version") != 1:
        raise PermissionError("Extended policy required")

    if normalized["certified_operations"]:
        raise PermissionError("Premature certification")

    actor_row = connection.execute(
        "SELECT role FROM user WHERE id = ?",
        (actor.id,),
    ).fetchone()

    if actor_row is None or actor_row[0] != actor.role:
        raise PermissionError("Assigning employee role mismatch")

    audit = connection.execute(
        '''
        SELECT actor_role, source
        FROM user_role_assignment_audit_v1
        WHERE id = ?
        ''',
        (audit_id,),
    ).fetchone()

    if audit is None or audit[0] != actor.role:
        raise PermissionError("Assignment actor mismatch")

    if audit[1] not in (
        "create_user",
        "manage_users",
        "employee_settings",
    ):
        raise PermissionError("Invalid assignment source")

    stage_verified_policy(
        connection,
        user_id=target_id,
        assigned_by_id=actor.id,
        assigned_role=assigned_role,
        assignment_audit_id=audit_id,
        policy=normalized,
    )

    stored = read_policy(connection, target_id)

    if stored is None:
        raise RuntimeError("Delegation policy missing")

    if stored["policy"] != normalized:
        raise RuntimeError("Delegation policy mismatch")

    return stored


def stage_restricted_policy(
    connection,
    *,
    actor,
    target_id,
    assigned_role,
    audit_id,
    policy,
):
    if not ACTIVATION_ENABLED:
        raise PermissionError(
            "Restricted delegation is not activated"
        )

    return _stage_restricted_policy(
        connection,
        actor=actor,
        target_id=target_id,
        assigned_role=assigned_role,
        audit_id=audit_id,
        policy=policy,
    )
