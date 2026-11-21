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



# WCCR_CLOCK_API_INTEGRATION_V1
def _clock_action(action):
    import uuid
    from mobile_api.mobile_clock_integrated_v37 import (
        validate_mobile_clock,
        consume_verified_nonce,
        MobileClockSecurityError,
    )
    from mobile_api.mobile_clock_biometric_gate_v37 import (
        reject_client_authorization_flags,
        require_biometric_proof,
        MobileBiometricGateError,
    )
    from mobile_api.mobile_clock_atomic_v37 import (
        execute_atomic,
        stable_payload_hash,
        MobileClockAtomicError,
    )
    from mobile_api.mobile_clock_idempotency_v37 import (
        MobileClockIdempotencyError,
    )
    from mobile_api.mobile_clock_attendance_adapter_v37 import (
        clock_in,
        clock_out,
        AttendanceAdapterError,
    )

    if request.content_length is not None and request.content_length > 4096:
        return _error("Request too large", 413)

    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return _error("Unauthorized", 401)

    token = auth[7:].strip()
    if not token or len(token) > 4096:
        return _error("Unauthorized", 401)

    raw = request.get_data(cache=True)
    if not raw or len(raw) > 4096:
        return _error("Invalid request size", 400)

    data = request.get_json(silent=True)
    if type(data) is not dict:
        return _error("JSON required", 400)

    try:
        reject_client_authorization_flags(data)

        device_id = data.get("device_id")
        operation_id = data.get("operation_id")
        issued_at_ms = data.get("issued_at_ms")
        biometric_signature = data.get("biometric_signature_b64")
        location = data.get("location")

        if not isinstance(device_id, str) or not device_id:
            return _error("Invalid device", 400)

        if not isinstance(operation_id, str):
            return _error("Invalid operation ID", 400)

        parsed = uuid.UUID(operation_id)
        if parsed.version != 4 or str(parsed) != operation_id:
            return _error("Invalid operation ID", 400)

        if type(issued_at_ms) is not int:
            return _error("Invalid biometric timestamp", 400)

        if not isinstance(biometric_signature, str):
            return _error("Biometric signature required", 400)

        if type(location) is not dict:
            return _error("Location required", 400)

        stamp = request.headers.get("X-WCCR-Timestamp", "")
        nonce = request.headers.get("X-WCCR-Nonce", "")
        signature = request.headers.get("X-WCCR-Signature", "")

        with closing(_connection()) as conn:
            verified = validate_mobile_clock(
                conn,
                token=token,
                device_id=device_id,
                method="POST",
                path=request.path,
                timestamp=stamp,
                nonce=nonce,
                signature=signature,
                body=raw,
                location_data=location,
            )

            user_id = verified["user_id"]
            user = db.session.get(User, user_id)

            if not EmployeeTimeTrackingService.eligible(user):
                return _error("Unauthorized", 401)

            require_biometric_proof(
                conn=conn,
                user_id=user_id,
                device_id=device_id,
                action=action,
                operation_id=operation_id,
                request_body=raw,
                token=token,
                issued_at_ms=issued_at_ms,
                signature_b64=biometric_signature,
            )

            if action == "out":
                expected_shift_id = data.get("expected_shift_id")
                if type(expected_shift_id) is not int or expected_shift_id < 1:
                    return _error("Expected shift ID required", 400)

            auto_lunch = bool(
                getattr(user, "employee_auto_lunch_enabled", False)
            )

            request_hash = stable_payload_hash(raw)

            def attendance(transaction):
                consume_verified_nonce(transaction, token, nonce)

                if action == "in":
                    return clock_in(
                        transaction,
                        user_id=user_id,
                        auto_lunch_enabled=auto_lunch,
                        verified_eligible=True,
                        verified_authorized=True,
                    )

                return clock_out(
                    transaction,
                    user_id=user_id,
                    expected_shift_id=expected_shift_id,
                    verified_eligible=True,
                    verified_authorized=True,
                )

            result = execute_atomic(
                conn,
                operation_id=operation_id,
                user_id=user_id,
                device_id=device_id,
                action=action,
                request_hash=request_hash,
                attendance_callback=attendance,
            )

        response = jsonify({
            "success": True,
            "operation_status": result["status"],
            **result["result"],
        })
        response.headers["Cache-Control"] = "no-store"
        return response

    except (
        MobileClockSecurityError,
        MobileBiometricGateError,
        MobileClockAtomicError,
        MobileClockIdempotencyError,
    ) as exc:
        return _error(str(exc), getattr(exc, "status", 403))

    except (AttendanceAdapterError, ValueError, TypeError) as exc:
        return _error(str(exc), 409)

    except Exception:
        current_app.logger.exception("Mobile Clock API failure")
        return _error("Clock service unavailable", 503)


@mobile_clock_v37_bp.post("/api/mobile/v2/clock/in")
def mobile_clock_in_v37():
    return _clock_action("in")


@mobile_clock_v37_bp.post("/api/mobile/v2/clock/out")
def mobile_clock_out_v37():
    return _clock_action("out")

