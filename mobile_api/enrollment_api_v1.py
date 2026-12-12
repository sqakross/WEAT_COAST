"""WCCR administrative mobile enrollment API.

NOT REGISTERED in app.py.
Browser session authentication only.
Not an Android device authentication API.
"""

import base64
import hmac
import secrets
import sqlite3
import threading
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request, session
from flask_login import current_user
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired

from mobile_api.atomic_enrollment_v1 import (
    AtomicEnrollmentError,
    begin_enrollment,
    confirm_enrollment,
    revoke_device,
)
from mobile_api.enrollment_policy import EnrollmentAccessDenied, require_enrollment_admin

mobile_enrollment_bp = Blueprint("mobile_enrollment", __name__)

_MAX_JSON = 8192
_LIMIT_WINDOW = 60
_LIMIT_COUNT = 12
_lock = threading.Lock()
_attempts = defaultdict(list)


def _error(message, status):
    return jsonify({"ok": False, "error": message}), status


def _authorized():
    try:
        require_enrollment_admin(current_user, "register")
        return True
    except EnrollmentAccessDenied:
        return False


def _csrf_serializer():
    return URLSafeTimedSerializer(
        current_app.secret_key,
        salt="wccr-mobile-admin-enrollment-v1",
    )


def _csrf_token():
    sid = session.get("_id")
    if not sid:
        return None
    return _csrf_serializer().dumps({
        "uid": current_user.id,
        "sid": sid,
    })


def _csrf_valid():
    token = request.headers.get("X-WCCR-CSRF", "")

    # WCCR_FINGERPRINT_DUAL_CSRF_V1
    if (
        not token
        and request.method == "POST"
        and request.path ==
            "/api/mobile/admin/v2/terminals/fingerprints"
        and (request.endpoint or "").rsplit(".", 1)[-1]
            == "wccr_fingerprint_management_v1"
        and request.mimetype ==
            "application/x-www-form-urlencoded"
    ):
        values = request.form.getlist("wccr_admin_csrf")
        if len(values) != 1:
            return False
        token = values[0]
    if not token or len(token) > 2048:
        return False
    try:
        data = _csrf_serializer().loads(token, max_age=900)
    except (BadSignature, SignatureExpired):
        return False
    return (
        isinstance(data, dict)
        and data.get("uid") == current_user.id
        and data.get("sid") == session.get("_id")
        and bool(session.get("_id"))
    )


def _rate_allowed():
    key = (str(current_user.id), request.remote_addr or "")
    limit = _LIMIT_COUNT

    # WCCR_FINGERPRINT_READ_RATE_V1
    # Only authenticated fingerprint status reads
    # receive a separate bounded request budget.
    if (
        request.method == "GET"
        and request.path ==
            "/api/mobile/admin/v2/terminals/fingerprints"
        and (request.endpoint or "").rsplit(".", 1)[-1]
            == "wccr_fingerprint_management_v1"
    ):
        key = key + ("fingerprint_status_read",)
        limit = 60
    now = time.monotonic()
    with _lock:
        values = [
            t for t in _attempts[key]
            if now - t < _LIMIT_WINDOW
        ]
        if len(values) >= limit:
            _attempts[key] = values
            return False
        values.append(now)
        _attempts[key] = values
        return True


def _json():
    if request.content_length is None:
        raise ValueError("Content-Length required")
    if request.content_length > _MAX_JSON:
        raise ValueError("JSON payload too large")
    if not request.is_json:
        raise ValueError("JSON required")
    data = request.get_json(silent=True)
    if type(data) is not dict:
        raise ValueError("JSON object required")
    return data


def _fields(data, required, optional=()):
    if set(data) - set(required) - set(optional):
        raise ValueError("Unknown fields")
    if not set(required).issubset(data):
        raise ValueError("Missing fields")


def _positive_id(value):
    if type(value) is not int or value <= 0:
        raise ValueError("Invalid employee ID")
    return value


def _decode(value, limit):
    if type(value) is not str or len(value) > limit * 2:
        raise ValueError("Invalid base64 field")
    try:
        raw = base64.b64decode(value, validate=True)
    except Exception:
        raise ValueError("Invalid base64 field") from None
    if not raw or len(raw) > limit:
        raise ValueError("Invalid decoded field length")
    return raw


def _employee(user_id):
    from models import User
    from services.employee_time_tracking_service import EmployeeTimeTrackingService

    user = User.query.filter_by(id=user_id).first()
    if user is None or not EmployeeTimeTrackingService.eligible(user):
        raise ValueError("Employee unavailable or My Time disabled")
    return user


def _connection():
    # Use Flask-SQLAlchemy's configured SQLite DB, not a guessed path.
    from extensions import db
    engine = db.engine
    if engine.dialect.name != "sqlite":
        raise RuntimeError("Unsupported database dialect")
    path = engine.url.database
    if not path or path == ":memory:":
        raise RuntimeError("SQLite file database required")
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@mobile_enrollment_bp.before_request
def _guard():
    if not _authorized():
        return _error("Forbidden", 403)

    if not _rate_allowed():
        return _error("Too many requests", 429)

    if request.method != "GET" and not _csrf_valid():
        return _error("Invalid CSRF token", 403)


@mobile_enrollment_bp.get("/api/mobile/admin/csrf")
def csrf():
    token = _csrf_token()
    if not token:
        return _error("Session identifier unavailable", 403)
    response = jsonify({"ok": True, "csrf_token": token})
    response.headers["Cache-Control"] = "no-store"
    return response


@mobile_enrollment_bp.post("/api/mobile/admin/enrollment/begin")
def begin():
    try:
        data = _json()
        _fields(data, ("user_id", "device_id", "public_key_der"))
        user_id = _positive_id(data["user_id"])
        _employee(user_id)
        public_key = _decode(data["public_key_der"], 256)

        with closing(_connection()) as conn:
            result = begin_enrollment(
                conn, current_user, user_id,
                data["device_id"], public_key,
            )

        return jsonify({
            "ok": True,
            "challenge_id": result["challenge_id"],
            "nonce": base64.b64encode(result["nonce"]).decode("ascii"),
            "expires_at": result["expires_at"],
        })
    except (ValueError, AtomicEnrollmentError) as exc:
        return _error(str(exc), 400)
    except sqlite3.IntegrityError:
        return _error("Enrollment conflict", 409)


@mobile_enrollment_bp.post("/api/mobile/admin/enrollment/confirm")
def confirm():
    try:
        data = _json()
        _fields(data, (
            "user_id", "device_id", "challenge_id",
            "public_key_der", "signature_der",
        ))
        user_id = _positive_id(data["user_id"])
        _employee(user_id)
        public_key = _decode(data["public_key_der"], 256)
        signature = _decode(data["signature_der"], 256)

        with closing(_connection()) as conn:
            result = confirm_enrollment(
                conn, current_user,
                data["challenge_id"], user_id,
                data["device_id"], public_key, signature,
            )

        return jsonify({"ok": True, **result})
    except (ValueError, AtomicEnrollmentError) as exc:
        return _error(str(exc), 400)
    except sqlite3.IntegrityError:
        return _error("Enrollment conflict", 409)


@mobile_enrollment_bp.post("/api/mobile/admin/device/revoke")
def revoke():
    try:
        data = _json()
        if "action" in data:
            _fields(data, ("user_id", "device_id", "reason", "action"))
        else:
            _fields(data, ("user_id", "device_id", "reason"))

        action = data.get("action", "block")
        if action not in ("block", "replace", "allow"):
            raise ValueError("Invalid phone action")
        user_id = _positive_id(data["user_id"])

        # Revocation must work even when My Time is disabled.
        from models import User
        if User.query.filter_by(id=user_id).first() is None:
            raise ValueError("Employee not found")

        reason = data["reason"]
        if type(reason) is not str or not 1 <= len(reason.strip()) <= 500:
            raise ValueError("Invalid reason")

        with closing(_connection()) as conn:
            revoke_device(
                conn, current_user, user_id,
                data["device_id"], reason, action=action,
            )

        return jsonify({"ok": True, "revoked": True})
    except (ValueError, AtomicEnrollmentError) as exc:
        return _error(str(exc), 400)


@mobile_enrollment_bp.get("/api/mobile/admin/devices/<int:user_id>")
def devices(user_id):
    try:
        _employee(_positive_id(user_id))
        with closing(_connection()) as conn:
            rows = conn.execute(
                """
                SELECT device_id, status, key_algorithm,
                       registered_at, revoked_at, revocation_reason
                FROM mobile_registered_devices
                WHERE user_id=?
                ORDER BY registered_at DESC
                """,
                (user_id,),
            ).fetchall()

        return jsonify({
            "ok": True,
            "devices": [dict(row) for row in rows],
        })
    except ValueError as exc:
        return _error(str(exc), 400)


@mobile_enrollment_bp.errorhandler(sqlite3.Error)
def _sqlite_error(exc):
    # Never disclose SQL statements or database paths to clients.
    current_app.logger.error(
        "Mobile enrollment SQLite failure: %s",
        type(exc).__name__,
    )
    response = jsonify({
        "ok": False,
        "error": "Database temporarily unavailable",
    })
    response.status_code = 503
    response.headers["Cache-Control"] = "no-store"
    return response
