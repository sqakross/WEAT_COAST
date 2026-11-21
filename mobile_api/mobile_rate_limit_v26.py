"""WCCR V2.6 shared SQLite mobile login rate limiter.

Staged component. Does not modify production until explicitly
initialized and connected to the HTTP Blueprint.
"""

import hashlib
import sqlite3
import time

WINDOW_SECONDS = 300
MAX_ATTEMPTS = 5
IP_MAX_FAILURES_V388 = 30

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

# WCCR_MOBILE_LOGIN_V38_7_FAILURE_ONLY
# Failed-password counters are separate from session throttling.

def _login_failure_keys(remote_address, username):
    return (
        identity_key(remote_address, "__wccr_login_failures_ip_v388__"),
        identity_key(remote_address, "login-failure:" + username),
    )


def login_failure_blocked(database_path, remote_address, username, *, now=None):
    # WCCR_MOBILE_LOGIN_V38_8
    timestamp = int(time.time() if now is None else now)
    ip_key, user_key = _login_failure_keys(remote_address, username)
    conn = sqlite3.connect(
        "file:" + __import__("pathlib").Path(database_path).resolve().as_posix()
        + "?mode=ro",
        uri=True,
        timeout=10,
    )
    try:
        conn.execute("PRAGMA query_only=ON")
        rows = conn.execute(
            "SELECT identity_hash, window_start, attempts "
            "FROM mobile_login_limits_v26 "
            "WHERE identity_hash IN (?, ?)",
            (ip_key, user_key),
        ).fetchall()
        limits = {
            ip_key: IP_MAX_FAILURES_V388,
            user_key: MAX_ATTEMPTS,
        }
        return any(
            timestamp >= window_start
            and timestamp - window_start < WINDOW_SECONDS
            and attempts >= limits[key]
            for key, window_start, attempts in rows
        )
    finally:
        conn.close()


def record_login_failure(database_path, remote_address, username, *, now=None):
    timestamp = int(time.time() if now is None else now)
    keys = _login_failure_keys(remote_address, username)
    conn = sqlite3.connect(
        str(database_path), timeout=10, isolation_level=None
    )
    try:
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("BEGIN IMMEDIATE")
        for key in keys:
            row = conn.execute(
                "SELECT window_start, attempts "
                "FROM mobile_login_limits_v26 WHERE identity_hash=?",
                (key,),
            ).fetchone()
            if (
                row is None
                or timestamp < row[0]
                or timestamp - row[0] >= WINDOW_SECONDS
            ):
                conn.execute(
                    "INSERT INTO mobile_login_limits_v26 "
                    "(identity_hash, window_start, attempts) "
                    "VALUES (?, ?, 1) "
                    "ON CONFLICT(identity_hash) DO UPDATE SET "
                    "window_start=excluded.window_start, attempts=1",
                    (key, timestamp),
                )
            else:
                conn.execute(
                    "UPDATE mobile_login_limits_v26 "
                    "SET attempts=attempts+1 WHERE identity_hash=?",
                    (key,),
                )
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def clear_login_failure(database_path, remote_address, username):
    # Clear only the authenticated user's failures, not IP-wide failures.
    key = _login_failure_keys(remote_address, username)[1]
    conn = sqlite3.connect(str(database_path), timeout=10)
    try:
        conn.execute(
            "DELETE FROM mobile_login_limits_v26 WHERE identity_hash=?",
            (key,),
        )
        conn.commit()
    finally:
        conn.close()
