
import sqlite3

TABLE = "mobile_replacement_policy_v4379"

SCHEMA = '''
CREATE TABLE IF NOT EXISTS mobile_replacement_policy_v4379 (
    user_id INTEGER PRIMARY KEY CHECK(user_id > 0),
    state TEXT NOT NULL CHECK(
        state IN ('blocked', 'allowed', 'consumed')
    ),
    changed_at TEXT NOT NULL,
    changed_by INTEGER NOT NULL CHECK(changed_by > 0)
)
'''

def initialize(conn):
    conn.execute(SCHEMA)

def state(conn, user_id):
    row = conn.execute(
        "SELECT state FROM " + TABLE + " WHERE user_id=?",
        (user_id,)
    ).fetchone()
    return row[0] if row else None

def registration_allowed(conn, user_id):
    active = conn.execute(
        "SELECT 1 FROM mobile_registered_devices "
        "WHERE user_id=? AND status='active'",
        (user_id,)
    ).fetchone()

    if active:
        return False

    policy = state(conn, user_id)

    if policy is not None:
        return policy == "allowed"

    history = conn.execute(
        "SELECT 1 FROM mobile_registered_devices "
        "WHERE user_id=?",
        (user_id,)
    ).fetchone()

    return history is None

def set_policy(conn, user_id, actor_id, action, timestamp):
    if not conn.in_transaction:
        raise RuntimeError("Transaction required")

    if type(user_id) is not int or user_id <= 0:
        raise ValueError("Invalid employee")

    if type(actor_id) is not int or actor_id <= 0:
        raise ValueError("Invalid administrator")

    if actor_id == user_id:
        raise ValueError("Self authorization forbidden")

    if action not in ("block", "replace", "allow"):
        raise ValueError("Invalid action")

    active = conn.execute(
        "SELECT 1 FROM mobile_registered_devices "
        "WHERE user_id=? AND status='active'",
        (user_id,)
    ).fetchone()

    if active:
        raise RuntimeError("Active phone must be revoked first")

    history = conn.execute(
        "SELECT 1 FROM mobile_registered_devices "
        "WHERE user_id=?",
        (user_id,)
    ).fetchone()

    if history is None:
        raise ValueError("No registration history")

    new_state = "blocked" if action == "block" else "allowed"

    conn.execute(
        "INSERT INTO " + TABLE +
        " (user_id,state,changed_at,changed_by) "
        "VALUES (?,?,?,?) "
        "ON CONFLICT(user_id) DO UPDATE SET "
        "state=excluded.state, "
        "changed_at=excluded.changed_at, "
        "changed_by=excluded.changed_by",
        (user_id, new_state, timestamp, actor_id)
    )

def consume_permission(conn, user_id):
    if not conn.in_transaction:
        raise RuntimeError("Transaction required")

    policy = state(conn, user_id)

    if policy == "allowed":
        result = conn.execute(
            "UPDATE " + TABLE +
            " SET state='consumed' "
            "WHERE user_id=? AND state='allowed'",
            (user_id,)
        )

        if result.rowcount != 1:
            raise RuntimeError("Replacement conflict")

    elif policy is not None:
        raise RuntimeError("Registration not authorized")
