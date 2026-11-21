"""WCCR V37 Mobile Clock API.

STAGED ONLY.
Not registered in app.py.
No attendance writes enabled.
"""

import base64
import hashlib
import sqlite3
import time
from contextlib import closing

from flask import Blueprint, jsonify, request, current_app

from extensions import db
from models import User
from services.employee_time_tracking_service import EmployeeTimeTrackingService
from mobile_api.device_crypto_v2 import verify_versioned_signature
from mobile_api.mobile_session_v369 import valid_session, consume_nonce
from mobile_api.mobile_clock_security_v37 import (
    validate_request_metadata,
    canonical_clock_message,
    verify_clock_signature,
)

mobile_clock_v37_bp = Blueprint("mobile_clock_v37", __name__)


def _error(message, status):
    return jsonify({"error": message}), status


def _connection():
    path = db.engine.url.database
    if not path or db.engine.dialect.name != "sqlite":
        raise RuntimeError("SQLite database unavailable")
    conn = sqlite3.connect(path, timeout=10)
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _authenticate_clock_request(*, max_body_bytes=4096):
    # WCCR_V38_9_6_2_2_SIGNED_LIMIT
    if type(max_body_bytes) is not int or not 1 <= max_body_bytes <= 131072:
        return None, _error("Invalid request limit", 400)
    if request.content_length is not None and request.content_length > max_body_bytes:
        return None, _error("Request too large", 413)
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return None, _error("Unauthorized", 401)

    token = auth[7:].strip()
    if not token or len(token) > 4096:
        return None, _error("Unauthorized", 401)

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return None, _error("JSON required", 400)

    device_id = data.get("device_id")
    if not isinstance(device_id, str) or len(device_id) > 128:
        return None, _error("Invalid device", 400)

    stamp = request.headers.get("X-WCCR-Timestamp", "")
    nonce = request.headers.get("X-WCCR-Nonce", "")
    signature = request.headers.get("X-WCCR-Signature", "")

    if not validate_request_metadata(stamp, nonce, signature):
        return None, _error("Invalid request proof", 400)

    body = request.get_data(cache=True)
    if len(body) > max_body_bytes:
        return None, _error("Request too large", 413)

    with closing(_connection()) as conn:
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
            (
                hashlib.sha256(token.encode("utf-8")).hexdigest(),
                device_id,
                int(time.time()),
            ),
        ).fetchone()

        if row is None:
            return None, _error("Unauthorized", 401)

        user_id, public_key, algorithm = row
        user = db.session.get(User, user_id)

        if not EmployeeTimeTrackingService.eligible(user):
            return None, _error("Unauthorized", 401)

        message = canonical_clock_message(
            "POST", request.path, user_id, device_id,
            stamp, nonce, token, body,
        )

        if not verify_clock_signature(
            algorithm, public_key, message, signature
        ):
            return None, _error("Invalid device proof", 403)

        conn.execute("BEGIN IMMEDIATE")
        try:
            if not valid_session(conn, token, user_id, device_id):
                conn.rollback()
                return None, _error("Session expired", 401)

            if not consume_nonce(conn, token, nonce):
                conn.rollback()
                return None, _error("Request already used", 409)

            conn.commit()
        except BaseException:
            conn.rollback()
            raise

    return {"user": user, "data": data}, None


@mobile_clock_v37_bp.post("/api/mobile/v2/clock/in")
def mobile_clock_in_v37():
    return _error("Clock API not activated", 503)


@mobile_clock_v37_bp.post("/api/mobile/v2/clock/out")
def mobile_clock_out_v37():
    return _error("Clock API not activated", 503)
