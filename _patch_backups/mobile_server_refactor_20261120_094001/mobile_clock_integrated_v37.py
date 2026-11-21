"""WCCR V37 mobile clock integrated security.

STAGED ONLY.
No Flask routes.
No production attendance writes.
"""

import hashlib
import sqlite3
import time
from contextlib import closing

from mobile_api.mobile_session_v369 import (
    valid_session,
    consume_nonce,
)
from mobile_api.mobile_clock_guard_v37 import (
    check_location,
    check_signed_request,
    MobileClockGuardError,
)


class MobileClockSecurityError(ValueError):
    def __init__(self, message, status=403):
        super().__init__(message)
        self.status = status


def lookup_mobile_identity(conn, token, device_id):
    if not isinstance(token, str) or not token:
        raise MobileClockSecurityError("Invalid session", 401)

    if not isinstance(device_id, str) or not device_id:
        raise MobileClockSecurityError("Invalid device", 400)

    token_hash = hashlib.sha256(
        token.encode("utf-8")
    ).hexdigest()

    row = conn.execute(
        """
        SELECT s.user_id, d.public_key, d.key_algorithm
        FROM mobile_sessions_v369 s
        JOIN mobile_registered_devices d
          ON d.user_id=s.user_id
         AND d.device_id=s.device_id
        WHERE s.session_hash=?
          AND s.device_id=?
          AND s.revoked=0
          AND s.expires_at>?
          AND d.status='active'
        LIMIT 1
        """,
        (token_hash, device_id, int(time.time())),
    ).fetchone()

    if row is None:
        raise MobileClockSecurityError("Unauthorized", 401)

    return {
        "user_id": row[0],
        "public_key": row[1],
        "algorithm": row[2],
        "device_id": device_id,
    }


def validate_mobile_clock(
    conn, *,
    token, device_id, method, path,
    timestamp, nonce, signature, body,
    location_data, policy=None,
):
    """Validate only. Does not consume nonce or write attendance."""

    identity = lookup_mobile_identity(
        conn, token, device_id
    )

    if not valid_session(
        conn, token,
        identity["user_id"],
        device_id,
    ):
        raise MobileClockSecurityError(
            "Session expired", 401
        )

    try:
        proof = check_signed_request(
            method,
            path,
            identity["user_id"],
            device_id,
            timestamp,
            nonce,
            token,
            body,
            identity["algorithm"],
            identity["public_key"],
            signature,
        )
    except MobileClockGuardError as exc:
        raise MobileClockSecurityError(
            "Invalid device proof", 403
        ) from exc

    try:
        location = check_location(
            location_data, policy
        )
    except MobileClockGuardError as exc:
        raise MobileClockSecurityError(
            str(exc), 403
        ) from exc

    if location.get("allowed") is not True:
        raise MobileClockSecurityError(
            "Mobile clock location not authorized",
            403,
        )

    return {
        "user_id": identity["user_id"],
        "device_id": device_id,
        "nonce": proof["nonce"],
        "request_hash": proof["request_hash"],
        "location": location,
        "verified": True,
    }


def consume_verified_nonce(conn, token, nonce):
    """Call only within a caller-controlled SQLite transaction."""

    if not consume_nonce(conn, token, nonce):
        raise MobileClockSecurityError(
            "Request already used", 409
        )

    return True
