# WCCR_DELEGATION_POLICY_INTEGRITY_V1

from services.user_delegation_policy_store_v1 import (
    read_policy,
    stage_policy,
    validate_id,
    validate_policy,
    require_transaction,
)

VALID_SOURCES = frozenset({
    "manage_users",
    "employee_settings",
    "create_user",
})


def verify_assignment_reference(
    connection,
    *,
    user_id,
    assigned_by_id,
    assigned_role,
    assignment_audit_id,
):
    validate_id(user_id)
    validate_id(assigned_by_id)
    validate_id(assignment_audit_id)

    if user_id == assigned_by_id:
        raise PermissionError("Self delegation denied")

    row = connection.execute(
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
        (assignment_audit_id,),
    ).fetchone()

    if row is None:
        raise PermissionError(
            "Assignment audit not found"
        )

    actor_id, actor_role, target_id, role, source = row

    if (
        actor_id != assigned_by_id
        or actor_role not in ("admin", "superadmin")
        or target_id != user_id
        or role != assigned_role
        or source not in VALID_SOURCES
    ):
        raise PermissionError(
            "Delegation audit reference mismatch"
        )

    latest = connection.execute(
        '''
        SELECT id
        FROM user_role_assignment_audit_v1
        WHERE target_user_id = ?
        ORDER BY id DESC
        LIMIT 1
        ''',
        (user_id,),
    ).fetchone()

    if latest is None or latest[0] != assignment_audit_id:
        raise PermissionError(
            "Stale assignment audit reference"
        )

    target = connection.execute(
        "SELECT role FROM user WHERE id = ?",
        (user_id,),
    ).fetchone()

    if target is None:
        raise PermissionError(
            "Delegated employee not found"
        )

    if target[0] != assigned_role:
        raise PermissionError(
            "Delegated employee role mismatch"
        )

    return True


def stage_verified_policy(
    connection,
    *,
    user_id,
    assigned_by_id,
    assigned_role,
    assignment_audit_id,
    policy,
):
    require_transaction(connection)

    normalized = validate_policy(policy)

    actor = connection.execute(
        "SELECT role FROM user WHERE id = ?",
        (validate_id(assigned_by_id),),
    ).fetchone()

    if actor is None or actor[0] not in ("admin", "superadmin"):
        raise PermissionError(
            "Assigning Admin is no longer authorized"
        )

    verify_assignment_reference(
        connection,
        user_id=user_id,
        assigned_by_id=assigned_by_id,
        assigned_role=assigned_role,
        assignment_audit_id=assignment_audit_id,
    )

    stage_policy(
        connection,
        user_id=user_id,
        assigned_by_id=assigned_by_id,
        assigned_role=assigned_role,
        assignment_audit_id=assignment_audit_id,
        policy=normalized,
    )

    return read_verified_policy(
        connection,
        user_id,
    )


def read_verified_policy(connection, user_id):
    validate_id(user_id)

    stored = read_policy(connection, user_id)

    latest = connection.execute(
        '''
        SELECT id, actor_role
        FROM user_role_assignment_audit_v1
        WHERE target_user_id = ?
        ORDER BY id DESC
        LIMIT 1
        ''',
        (user_id,),
    ).fetchone()

    if stored is None:
        if latest is not None and latest[1] == "admin":
            raise PermissionError(
                "Required delegation policy missing"
            )

        return None

    verify_assignment_reference(
        connection,
        user_id=stored["user_id"],
        assigned_by_id=stored["assigned_by_id"],
        assigned_role=stored["assigned_role"],
        assignment_audit_id=stored["assignment_audit_id"],
    )

    return stored
