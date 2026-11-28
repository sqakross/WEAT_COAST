# WCCR_PERSISTENT_DELEGATION_POLICY_V1

import json
from datetime import datetime, timezone

TABLE_NAME = "user_delegation_policy_v1"

VALID_ROLES = frozenset({
    "admin",
    "manager",
    "accounting",
    "technician",
    "delivery",
    "user",
    "viewer",
})

POLICY_VERSION = 1

ACTIVATION_ENABLED = False

SCHEMA = '''
CREATE TABLE user_delegation_policy_v1 (
    user_id INTEGER PRIMARY KEY,
    assigned_by_id INTEGER NOT NULL,
    assigned_role TEXT NOT NULL,
    assignment_audit_id INTEGER NOT NULL UNIQUE,
    policy_version INTEGER NOT NULL,
    policy_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    CHECK (user_id > 0),
    CHECK (assigned_by_id > 0),
    CHECK (user_id <> assigned_by_id),
    CHECK (assignment_audit_id > 0),
    CHECK (policy_version = 1),
    CHECK (assigned_role IN (
        'admin', 'manager', 'accounting',
        'technician', 'delivery', 'user', 'viewer'
    ))
)
'''


def validate_id(value):
    if type(value) is not int or value <= 0:
        raise ValueError("Invalid identifier")
    return value


def validate_policy(policy):
    if type(policy) is not dict:
        raise ValueError("Invalid delegation policy")

    if set(policy) != {
        "version",
        "certified_operations",
    }:
        raise ValueError("Invalid policy fields")

    if (
        type(policy["version"]) is not int
        or policy["version"] != POLICY_VERSION
    ):
        raise ValueError("Invalid policy version")

    operations = policy["certified_operations"]

    if type(operations) is not list:
        raise ValueError("Invalid operation collection")

    for operation in operations:
        if (
            type(operation) is not str
            or not operation
            or len(operation) > 256
            or operation != operation.strip()
        ):
            raise ValueError("Invalid operation identifier")

    if len(set(operations)) != len(operations):
        raise ValueError("Duplicate operation identifier")

    return {
        "version": POLICY_VERSION,
        "certified_operations": sorted(operations),
    }


def require_transaction(connection):
    if not connection.in_transaction:
        raise RuntimeError("Active transaction required")


def stage_policy(
    connection,
    *,
    user_id,
    assigned_by_id,
    assigned_role,
    assignment_audit_id,
    policy,
):
    require_transaction(connection)

    validate_id(user_id)
    validate_id(assigned_by_id)
    validate_id(assignment_audit_id)

    if user_id == assigned_by_id:
        raise PermissionError("Self delegation denied")

    if assigned_role not in VALID_ROLES:
        raise ValueError("Invalid delegated role")

    normalized = validate_policy(policy)

    payload = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
    )

    now = datetime.now(timezone.utc).isoformat(
        timespec="microseconds"
    )

    connection.execute(
        '''
        INSERT INTO user_delegation_policy_v1 (
            user_id,
            assigned_by_id,
            assigned_role,
            assignment_audit_id,
            policy_version,
            policy_json,
            created_at_utc
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(user_id) DO UPDATE SET
            assigned_by_id=excluded.assigned_by_id,
            assigned_role=excluded.assigned_role,
            assignment_audit_id=excluded.assignment_audit_id,
            policy_version=excluded.policy_version,
            policy_json=excluded.policy_json,
            created_at_utc=excluded.created_at_utc
        ''',
        (
            user_id,
            assigned_by_id,
            assigned_role,
            assignment_audit_id,
            POLICY_VERSION,
            payload,
            now,
        ),
    )


def read_policy(connection, user_id):
    validate_id(user_id)

    row = connection.execute(
        '''
        SELECT
            assigned_by_id,
            assigned_role,
            assignment_audit_id,
            policy_version,
            policy_json
        FROM user_delegation_policy_v1
        WHERE user_id = ?
        ''',
        (user_id,),
    ).fetchone()

    if row is None:
        return None

    actor_id, role, audit_id, version, payload = row

    validate_id(actor_id)
    validate_id(audit_id)

    if actor_id == user_id:
        raise RuntimeError("Invalid stored assigning actor")

    if role not in VALID_ROLES:
        raise RuntimeError("Invalid stored delegated role")

    if version != POLICY_VERSION:
        raise RuntimeError("Unsupported stored policy version")

    policy = validate_policy(json.loads(payload))

    return {
        "user_id": user_id,
        "assigned_by_id": actor_id,
        "assigned_role": role,
        "assignment_audit_id": audit_id,
        "policy": policy,
    }


def stage_clear_policy(connection, user_id):
    require_transaction(connection)
    validate_id(user_id)

    cursor = connection.execute(
        '''
        DELETE FROM user_delegation_policy_v1
        WHERE user_id = ?
        ''',
        (user_id,),
    )

    return cursor.rowcount


def operation_is_certified(
    stored_policy,
    *,
    current_role,
    operation,
):
    if not ACTIVATION_ENABLED:
        return False

    if stored_policy is None:
        return False

    if current_role != stored_policy["assigned_role"]:
        return False

    policy = validate_policy(stored_policy["policy"])

    return operation in policy["certified_operations"]
