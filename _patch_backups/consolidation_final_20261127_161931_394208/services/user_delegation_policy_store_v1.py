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


def _validate_legacy_policy(policy):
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


# WCCR_FINAL_POLICY_EXTENSION_V1

EXTENDED_POLICY_FIELDS = frozenset({
    "version",
    "certified_operations",
    "scope_version",
    "allowed_erp_permissions",
    "allowed_appliance_permissions",
    "allowed_warehouses",
    "default_warehouse_id",
})


def _validate_resource_ids(values):
    if type(values) is not list:
        raise ValueError("Invalid resource collection")

    for value in values:
        validate_id(value)

    if len(values) != len(set(values)):
        raise ValueError("Duplicate resource identifier")

    return sorted(values)


def validate_policy(policy):
    if type(policy) is not dict:
        raise ValueError("Invalid delegation policy")

    if set(policy) == {
        "version",
        "certified_operations",
    }:
        return _validate_legacy_policy(policy)

    if set(policy) != EXTENDED_POLICY_FIELDS:
        raise ValueError("Invalid extended policy fields")

    if (
        type(policy["scope_version"]) is not int
        or policy["scope_version"] != 1
    ):
        raise ValueError("Invalid scope version")

    legacy = _validate_legacy_policy({
        "version": policy["version"],
        "certified_operations":
            policy["certified_operations"],
    })

    from services.erp_permission_registry import (
        ERP_PERMISSION_CODES,
    )

    from services.user_restricted_delegation_v1 import (
        is_protected_permission,
    )

    codes = policy["allowed_erp_permissions"]

    if type(codes) is not list:
        raise ValueError("Invalid ERP permission collection")

    for code in codes:
        if type(code) is not str:
            raise ValueError("Invalid ERP permission")

        if code not in ERP_PERMISSION_CODES:
            raise ValueError("Unknown ERP permission")

        if is_protected_permission(code):
            raise PermissionError(
                "Protected ERP permission cannot be delegated"
            )

    if len(codes) != len(set(codes)):
        raise ValueError("Duplicate ERP permission")

    appliances = _validate_resource_ids(
        policy["allowed_appliance_permissions"]
    )

    warehouses = _validate_resource_ids(
        policy["allowed_warehouses"]
    )

    default = policy["default_warehouse_id"]

    if default is not None:
        validate_id(default)

        if default not in warehouses:
            raise PermissionError(
                "Default warehouse outside allowed scope"
            )

    # Certification is deliberately prohibited until
    # runtime enforcement has passed production tests.
    if legacy["certified_operations"]:
        raise PermissionError(
            "Extended policy certification is not activated"
        )

    return {
        **legacy,
        "scope_version": 1,
        "allowed_erp_permissions": sorted(codes),
        "allowed_appliance_permissions": appliances,
        "allowed_warehouses": warehouses,
        "default_warehouse_id": default,
    }


def build_extended_policy(
    *,
    allowed_erp_permissions,
    allowed_appliance_permissions,
    allowed_warehouses,
    default_warehouse_id=None,
):
    return validate_policy({
        "version": POLICY_VERSION,
        "certified_operations": [],
        "scope_version": 1,
        "allowed_erp_permissions":
            list(allowed_erp_permissions),
        "allowed_appliance_permissions":
            list(allowed_appliance_permissions),
        "allowed_warehouses":
            list(allowed_warehouses),
        "default_warehouse_id":
            default_warehouse_id,
    })
