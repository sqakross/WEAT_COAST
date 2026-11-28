"""Transactional role assignment audit.

Schema installation must be performed separately.
Audit writes must share the role-change transaction.
"""

# WCCR_USER_ROLE_ASSIGNMENT_AUDIT_V1

import json
from datetime import datetime, timezone
from dataclasses import asdict
from sqlalchemy import text

from services.user_access_profile_v1 import AccessProfile
from services.user_role_policy_v1 import VALID_ROLES

TABLE_NAME = "user_role_assignment_audit_v1"

VALID_SOURCES = frozenset({
    "manage_users",
    "employee_settings",
    "create_user",
})

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS user_role_assignment_audit_v1 (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at_utc TEXT NOT NULL,
    actor_user_id INTEGER NOT NULL,
    actor_username TEXT NOT NULL,
    actor_role TEXT NOT NULL,
    target_user_id INTEGER NOT NULL,
    target_username TEXT NOT NULL,
    old_role TEXT,
    new_role TEXT NOT NULL,
    source TEXT NOT NULL,
    before_profile_json TEXT,
    after_profile_json TEXT NOT NULL,
    restrictions_json TEXT NOT NULL,
    CHECK(actor_role IN ('admin', 'superadmin')),
    CHECK(actor_user_id > 0),
    CHECK(target_user_id > 0),
    CHECK(actor_user_id != target_user_id),
    CHECK(source IN (
        'manage_users',
        'employee_settings',
        'create_user'
    ))
)
"""

INDEX_SQL = (
    """
    CREATE INDEX IF NOT EXISTS
    ix_role_audit_v1_actor
    ON user_role_assignment_audit_v1(actor_user_id, id)
    """,
    """
    CREATE INDEX IF NOT EXISTS
    ix_role_audit_v1_target
    ON user_role_assignment_audit_v1(target_user_id, id)
    """,
    """
    CREATE INDEX IF NOT EXISTS
    ix_role_audit_v1_created
    ON user_role_assignment_audit_v1(created_at_utc)
    """,
)

TRIGGER_SQL = (
    """
    CREATE TRIGGER IF NOT EXISTS
    role_audit_v1_no_update
    BEFORE UPDATE ON user_role_assignment_audit_v1
    BEGIN
        SELECT RAISE(ABORT, 'Role audit is append-only');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS
    role_audit_v1_no_delete
    BEFORE DELETE ON user_role_assignment_audit_v1
    BEGIN
        SELECT RAISE(ABORT, 'Role audit is append-only');
    END
    """,
)

def encode_json(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

def encode_profile(profile):
    if not isinstance(profile, AccessProfile):
        raise TypeError("AccessProfile required")

    if profile.role not in VALID_ROLES:
        raise ValueError("Invalid profile role")

    return encode_json(asdict(profile))

def validate_id(value):
    if type(value) is not int or value <= 0:
        raise ValueError("Invalid employee ID")

    return value

def validate_username(value):
    if not isinstance(value, str):
        raise ValueError("Invalid username")

    value = value.strip()

    if not value or len(value) > 512:
        raise ValueError("Invalid username")

    return value

def require_transaction(session):
    connection = session.connection()

    if connection.dialect.name != "sqlite":
        raise RuntimeError("Unsupported audit database")

    raw = connection.connection.driver_connection

    if not raw.in_transaction:
        raise RuntimeError(
            "Role audit requires an active transaction"
        )

def append_role_assignment(
    session,
    *,
    actor_id,
    actor_username,
    actor_role,
    target_id,
    target_username,
    before_profile,
    after_profile,
    source,
    restrictions,
):
    require_transaction(session)

    validate_id(actor_id)
    validate_id(target_id)

    actor_username = validate_username(actor_username)
    target_username = validate_username(target_username)

    if actor_id == target_id:
        raise PermissionError("Self assignment prohibited")

    if actor_role not in {"admin", "superadmin"}:
        raise PermissionError("Invalid audit actor")

    if source not in VALID_SOURCES:
        raise ValueError("Invalid audit source")

    if not isinstance(restrictions, dict):
        raise ValueError("Invalid restriction data")

    after_json = encode_profile(after_profile)

    if before_profile is None:
        if source != "create_user":
            raise ValueError("Previous profile required")

        old_role = None
        before_json = None

    else:
        if source == "create_user":
            raise ValueError("Unexpected previous profile")

        before_json = encode_profile(before_profile)
        old_role = before_profile.role

        if old_role == after_profile.role:
            raise ValueError("No role change to audit")

    if actor_role == "admin" and (
        old_role == "superadmin"
        or after_profile.role == "superadmin"
    ):
        raise PermissionError(
            "Admin cannot assign or demote Superadmin"
        )

    cursor = session.execute(
        text("""
            INSERT INTO user_role_assignment_audit_v1 (
                created_at_utc,
                actor_user_id,
                actor_username,
                actor_role,
                target_user_id,
                target_username,
                old_role,
                new_role,
                source,
                before_profile_json,
                after_profile_json,
                restrictions_json
            ) VALUES (
                :created_at_utc,
                :actor_user_id,
                :actor_username,
                :actor_role,
                :target_user_id,
                :target_username,
                :old_role,
                :new_role,
                :source,
                :before_profile_json,
                :after_profile_json,
                :restrictions_json
            )
        """),
        {
            "created_at_utc": datetime.now(
                timezone.utc
            ).isoformat(timespec="microseconds"),

            "actor_user_id": actor_id,
            "actor_username": actor_username,
            "actor_role": actor_role,
            "target_user_id": target_id,
            "target_username": target_username,
            "old_role": old_role,
            "new_role": after_profile.role,
            "source": source,
            "before_profile_json": before_json,
            "after_profile_json": after_json,
            "restrictions_json": encode_json(restrictions),
        }
    )

    if cursor.rowcount != 1:
        raise RuntimeError("Role audit insert failed")

    return int(cursor.lastrowid)

def read_role_assignments(
    session,
    *,
    actor,
    delegated_only=True,
    limit=100,
    before_id=None,
):
    if not (
        getattr(actor, "is_authenticated", False)
        and getattr(actor, "is_active", False)
        and getattr(actor, "role", None) == "superadmin"
    ):
        raise PermissionError("Superadmin required")

    actor_id = validate_id(getattr(actor, "id", None))

    # Verify the current database role, not just the
    # potentially stale authenticated object.
    actual_role = session.execute(
        text("SELECT role FROM user WHERE id=:uid"),
        {"uid": actor_id},
    ).scalar_one_or_none()

    if actual_role != "superadmin":
        raise PermissionError("Superadmin required")

    if type(delegated_only) is not bool:
        raise ValueError("Invalid audit filter")

    if type(limit) is not int or not 1 <= limit <= 200:
        raise ValueError("Invalid audit limit")

    conditions = []
    params = {"limit": limit}

    if delegated_only:
        conditions.append("actor_role != 'superadmin'")

    if before_id is not None:
        validate_id(before_id)
        conditions.append("id < :before_id")
        params["before_id"] = before_id

    sql = "SELECT * FROM user_role_assignment_audit_v1"

    if conditions:
        sql += " WHERE " + " AND ".join(conditions)

    sql += " ORDER BY id DESC LIMIT :limit"

    rows = session.execute(
        text(sql), params
    ).mappings().all()

    return tuple(dict(row) for row in rows)
