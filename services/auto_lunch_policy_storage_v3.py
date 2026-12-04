from dataclasses import asdict
from datetime import datetime, timezone
import json

from services.auto_lunch_policy_v3 import (
    AutoLunchPolicy,
    DEFAULT_POLICY,
)

TABLE = "employee_time_auto_lunch_policy_v3"


def require_transaction(conn):
    if not conn.in_transaction:
        raise RuntimeError("Active transaction required")


def create_schema(conn):
    require_transaction(conn)

    conn.execute(
        '''
        CREATE TABLE IF NOT EXISTS
        employee_time_auto_lunch_policy_v3 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            policy_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            created_by_user_id INTEGER,
            previous_version_id INTEGER,
            reason TEXT NOT NULL,
            FOREIGN KEY(previous_version_id)
                REFERENCES employee_time_auto_lunch_policy_v3(id),
            CHECK (
                created_by_user_id IS NULL
                OR created_by_user_id > 0
            )
        )
        '''
    )

    conn.execute(
        '''
        CREATE TRIGGER IF NOT EXISTS
        wccr_auto_lunch_policy_v3_no_update
        BEFORE UPDATE ON employee_time_auto_lunch_policy_v3
        BEGIN
            SELECT RAISE(ABORT, 'Policy versions are immutable');
        END
        '''
    )

    conn.execute(
        '''
        CREATE TRIGGER IF NOT EXISTS
        wccr_auto_lunch_policy_v3_no_delete
        BEFORE DELETE ON employee_time_auto_lunch_policy_v3
        BEGIN
            SELECT RAISE(ABORT, 'Policy versions are immutable');
        END
        '''
    )


def encode_policy(policy):
    if not isinstance(policy, AutoLunchPolicy):
        raise ValueError("Invalid policy object")

    return json.dumps(
        asdict(policy),
        sort_keys=True,
        separators=(",", ":"),
    )


def decode_policy(value):
    data = json.loads(value)

    if not isinstance(data, dict):
        raise ValueError("Invalid stored policy")

    if set(data) != set(asdict(DEFAULT_POLICY)):
        raise ValueError("Invalid stored policy keys")

    return AutoLunchPolicy(**data)


def utc_stamp():
    return datetime.now(timezone.utc).isoformat(
        timespec="microseconds"
    )


def validate_version_id(value):
    if type(value) is not int or value < 1:
        raise ValueError("Invalid policy version ID")

    return value


def load_version(conn, version_id):
    validate_version_id(version_id)

    row = conn.execute(
        '''
        SELECT id, policy_json, created_at,
               created_by_user_id,
               previous_version_id, reason
        FROM employee_time_auto_lunch_policy_v3
        WHERE id=?
        ''',
        (version_id,)
    ).fetchone()

    if row is None:
        raise ValueError("Policy version not found")

    return {
        "id": row[0],
        "policy": decode_policy(row[1]),
        "created_at": row[2],
        "created_by_user_id": row[3],
        "previous_version_id": row[4],
        "reason": row[5],
    }


def load_current(conn):
    row = conn.execute(
        '''
        SELECT id
        FROM employee_time_auto_lunch_policy_v3
        ORDER BY id DESC LIMIT 1
        '''
    ).fetchone()

    if row is None:
        raise RuntimeError("Policy storage not initialized")

    return load_version(conn, row[0])


def initialize_default(conn):
    require_transaction(conn)
    create_schema(conn)

    conn.execute(
        '''
        INSERT INTO employee_time_auto_lunch_policy_v3
        (
            policy_json, created_at,
            created_by_user_id,
            previous_version_id, reason
        )
        SELECT ?, ?, NULL, NULL, ?
        WHERE NOT EXISTS (
            SELECT 1
            FROM employee_time_auto_lunch_policy_v3
        )
        ''',
        (
            encode_policy(DEFAULT_POLICY),
            utc_stamp(),
            "Initial WCCR default policy",
        )
    )

    return load_current(conn)


def save_version(
    conn,
    *,
    policy,
    actor_id,
    expected_version_id,
    reason,
    verified_authorized,
):
    require_transaction(conn)

    if verified_authorized is not True:
        raise PermissionError("Policy management denied")

    if type(actor_id) is not int or actor_id < 1:
        raise ValueError("Invalid administrator ID")

    validate_version_id(expected_version_id)

    if not isinstance(reason, str):
        raise ValueError("Invalid change reason")

    reason = reason.strip()

    if not reason or len(reason) > 1000:
        raise ValueError("Invalid change reason")

    encoded = encode_policy(policy)
    current = load_current(conn)

    if current["id"] != expected_version_id:
        raise RuntimeError("Stale policy version")

    if encoded == encode_policy(current["policy"]):
        return current

    cursor = conn.execute(
        '''
        INSERT INTO employee_time_auto_lunch_policy_v3
        (
            policy_json, created_at,
            created_by_user_id,
            previous_version_id, reason
        )
        SELECT ?, ?, ?, ?, ?
        WHERE ? = (
            SELECT MAX(id)
            FROM employee_time_auto_lunch_policy_v3
        )
        ''',
        (
            encoded,
            utc_stamp(),
            actor_id,
            expected_version_id,
            reason,
            expected_version_id,
        )
    )

    if cursor.rowcount != 1:
        raise RuntimeError("Concurrent policy change")

    return load_version(conn, cursor.lastrowid)


def list_versions(conn):
    rows = conn.execute(
        '''
        SELECT id
        FROM employee_time_auto_lunch_policy_v3
        ORDER BY id DESC
        '''
    ).fetchall()

    return [
        load_version(conn, row[0])
        for row in rows
    ]
