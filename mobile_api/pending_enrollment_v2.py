import sqlite3
import uuid
from datetime import datetime, timedelta, timezone

class EnrollmentError(ValueError):
    pass

def now():
    return datetime.now(timezone.utc)

def create_schema(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS mobile_pending_enrollment_v2 (
            request_id TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            device_id TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            decided_by INTEGER
        )
    """)
    conn.commit()

def create_request(conn, user_id, device_id):
    if type(user_id) is not int or user_id <= 0:
        raise EnrollmentError("Invalid authenticated employee")
    if type(device_id) is not str:
        raise EnrollmentError("Invalid device")
    try:
        parsed = uuid.UUID(device_id)
    except (ValueError, AttributeError):
        raise EnrollmentError("Invalid device") from None
    if parsed.version != 4 or str(parsed) != device_id:
        raise EnrollmentError("Invalid device")

    request_id = str(uuid.uuid4())
    timestamp = now()

    conn.execute("""
        INSERT INTO mobile_pending_enrollment_v2
        (request_id, user_id, device_id, status, created_at, expires_at)
        VALUES (?, ?, ?, 'pending', ?, ?)
    """, (
        request_id, user_id, device_id,
        timestamp.isoformat(),
        (timestamp + timedelta(hours=24)).isoformat()
    ))
    conn.commit()
    return request_id

def decide(conn, request_id, actor_id, approve):
    if type(actor_id) is not int or actor_id <= 0:
        raise EnrollmentError("Invalid administrator")
    if type(approve) is not bool:
        raise EnrollmentError("Invalid decision")

    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute("""
            SELECT user_id, status, expires_at
            FROM mobile_pending_enrollment_v2
            WHERE request_id = ?
        """, (request_id,)).fetchone()

        if row is None or row[1] != "pending":
            raise EnrollmentError("Request unavailable")

        if row[0] == actor_id:
            raise EnrollmentError("Self approval forbidden")

        if datetime.fromisoformat(row[2]) <= now():
            raise EnrollmentError("Request expired")

        status = "approved" if approve else "rejected"
        conn.execute("""
            UPDATE mobile_pending_enrollment_v2
            SET status = ?, decided_by = ?
            WHERE request_id = ? AND status = 'pending'
        """, (status, actor_id, request_id))
        conn.commit()
        return status
    except BaseException:
        conn.rollback()
        raise