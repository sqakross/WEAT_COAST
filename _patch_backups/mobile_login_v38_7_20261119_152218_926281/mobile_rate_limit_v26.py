"""WCCR V2.6 shared SQLite mobile login rate limiter.

Staged component. Does not modify production until explicitly
initialized and connected to the HTTP Blueprint.
"""

import hashlib
import sqlite3
import time

WINDOW_SECONDS = 300
MAX_ATTEMPTS = 5

SCHEMA = """
CREATE TABLE IF NOT EXISTS mobile_login_limits_v26 (
    identity_hash TEXT PRIMARY KEY,
    window_start INTEGER NOT NULL,
    attempts INTEGER NOT NULL
)
"""


def identity_key(remote_address, username):
    if not isinstance(remote_address, str):
        raise ValueError("Invalid remote address")
    if not isinstance(username, str):
        raise ValueError("Invalid username")

    remote = remote_address.strip()
    name = username.strip().casefold()

    if not remote or not name:
        raise ValueError("Empty identity")
    if len(remote) > 128 or len(name) > 256:
        raise ValueError("Identity too long")

    return hashlib.sha256(
        (remote + "\x00" + name).encode("utf-8")
    ).hexdigest()


def create_schema(conn):
    conn.execute(SCHEMA)
    conn.commit()


def check_and_record(
    database_path,
    remote_address,
    username,
    *,
    now=None,
):
    """Atomically consume an attempt. True means blocked.

    Database errors propagate; caller must fail closed.
    """
    key = identity_key(remote_address, username)
    timestamp = int(time.time() if now is None else now)

    conn = sqlite3.connect(
        str(database_path),
        timeout=10,
        isolation_level=None,
    )
    try:
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("BEGIN IMMEDIATE")

        row = conn.execute(
            "SELECT window_start, attempts "
            "FROM mobile_login_limits_v26 "
            "WHERE identity_hash=?",
            (key,),
        ).fetchone()

        if row is None or timestamp - row[0] >= WINDOW_SECONDS:
            conn.execute(
                "INSERT INTO mobile_login_limits_v26 "
                "(identity_hash, window_start, attempts) "
                "VALUES (?, ?, 1) "
                "ON CONFLICT(identity_hash) DO UPDATE SET "
                "window_start=excluded.window_start, "
                "attempts=1",
                (key, timestamp),
            )
            blocked = False
        elif row[1] >= MAX_ATTEMPTS:
            blocked = True
        else:
            conn.execute(
                "UPDATE mobile_login_limits_v26 "
                "SET attempts=attempts+1 "
                "WHERE identity_hash=?",
                (key,),
            )
            blocked = False

        conn.execute("COMMIT")
        return blocked
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()