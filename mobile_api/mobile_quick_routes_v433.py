# WCCR_V433_SQLITE_TOKEN_FIX_V1
# WCCR_V433_QUICK_API_ACTIVE_V1
"""Opt-in biometric Quick Login for an already registered device."""

import base64
import binascii
import secrets
import sqlite3
import time
from contextlib import closing

from flask import current_app, jsonify, request
from itsdangerous import BadSignature, SignatureExpired

from mobile_api import mobile_quick_login_v433 as quick
from mobile_api import mobile_quick_enrollment_v433 as enroll


def register(bp, auth):

    # WCCR_V433_QUICK_TOKEN_SCOPE_V1
    # Quick authentication is not authorization to enroll or replace devices.
    # Restrict the quick-issued enrollment token to session bootstrap
    # and explicitly permitted read/status operations.
    _quick_allowed_post_v433 = frozenset({
        "/api/mobile/v2/session/challenge",
        "/api/mobile/v2/session/activate",
        "/api/mobile/v2/device/status",
        "/api/mobile/v2/quick-login/disable",
    })

    @bp.before_request
    def _quick_token_scope_guard_v433():
        bearer = request.headers.get("Authorization", "")
        if not bearer.startswith("Bearer "):
            return None

        token = bearer[7:].strip()
        if not token:
            return None

        try:
            payload = auth["_serializer"]().loads(
                token,
                max_age=auth["TOKEN_AGE"],
            )
        except (BadSignature, SignatureExpired):
            # Leave invalid-token handling to the existing endpoint.
            return None

        if not isinstance(payload, dict):
            return None

        if payload.get("auth_method") != "quick":
            return None

        path = request.path
        method = request.method

        # Read-only requests are allowed. POST is fail-closed
        # except for the explicit bootstrap/status allowlist.
        if method in ("GET", "HEAD", "OPTIONS"):
            return None

        if method == "POST" and path in _quick_allowed_post_v433:
            return None

        return error("Password login required for this operation", 403)

    def error(message, status):
        return auth["_error"](message, status)

    def json_data():
        if not request.is_json:
            return None
        value = request.get_json(silent=True)
        return value if isinstance(value, dict) else None

    def device_ok(conn, uid, did):
        return (
            auth["_v369_device_id"](did)
            and auth["_v369_active_device"](conn, uid, did)
        )

    def password_user():
        user = auth["_token_user"]()
        if user is None:
            return None

        bearer = request.headers.get("Authorization", "")
        if not bearer.startswith("Bearer "):
            return None

        try:
            payload = auth["_serializer"]().loads(
                bearer[7:].strip(),
                max_age=auth["TOKEN_AGE"],
            )
        except (BadSignature, SignatureExpired):
            return None

        if payload.get("auth_method") != "password":
            return None

        return user

    def decode(value, maximum=512):
        if not isinstance(value, str) or not value or len(value) > maximum:
            raise ValueError("Invalid encoding")
        return base64.b64decode(value, validate=True)

    def response(value):
        result = jsonify(value)
        result.headers["Cache-Control"] = "no-store"
        return result

    def connect():
        conn = auth["_connection"]()
        try:
            # Explicit initialization on first Quick Login request only.
            quick.create_schema(conn)
            enroll.create_schema(conn)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS
                mobile_quick_attempts_v433 (
                    identity TEXT PRIMARY KEY,
                    window_start INTEGER NOT NULL,
                    attempts INTEGER NOT NULL
                )
            """)
            conn.commit()
            return conn
        except BaseException:
            conn.close()
            raise

    def limited(conn, action):
        # Apply to every unauthenticated request, not just failures.
        identity = (request.remote_addr or "unknown")[:128]
        identity = action + ":" + identity
        now = int(time.time())
        window = now - 300

        conn.execute("BEGIN IMMEDIATE")
        conn.execute("""
            INSERT INTO mobile_quick_attempts_v433
                (identity, window_start, attempts)
            VALUES (?, ?, 1)
            ON CONFLICT(identity) DO UPDATE SET
                window_start=CASE
                    WHEN window_start<? THEN excluded.window_start
                    ELSE window_start END,
                attempts=CASE
                    WHEN window_start<? THEN 1
                    ELSE attempts+1 END
        """, (identity, now, window, window))

        row = conn.execute("""
            SELECT attempts FROM mobile_quick_attempts_v433
            WHERE identity=?
        """, (identity,)).fetchone()
        conn.commit()
        return row[0] > 20

    @bp.post("/api/mobile/v2/quick-login/enroll/challenge")
    def quick_enroll_challenge_v433():
        user = password_user()
        if user is None:
            return error("Password login required", 401)

        data = json_data()
        if data is None:
            return error("Invalid JSON", 400)

        did = data.get("device_id")
        try:
            der = decode(data.get("public_key"), 1024)
            if not auth["_v369_device_id"](did):
                return error("Invalid device", 400)

            with closing(connect()) as conn:
                if not device_ok(conn, user.id, did):
                    return error("Device not active", 403)
                result = enroll.new_challenge(conn, user.id, did, der)
                conn.commit()

            return response(result)
        except (ValueError, TypeError, binascii.Error):
            return error("Invalid public key", 400)
        except (sqlite3.Error, RuntimeError):
            current_app.logger.exception("Quick enrollment challenge failed")
            return error("Service unavailable", 503)

    @bp.post("/api/mobile/v2/quick-login/enroll/activate")
    def quick_enroll_activate_v433():
        user = password_user()
        if user is None:
            return error("Password login required", 401)

        data = json_data()
        if data is None:
            return error("Invalid JSON", 400)

        did = data.get("device_id")
        try:
            der = decode(data.get("public_key"), 1024)
            signature = decode(data.get("signature"))
            cid = data.get("challenge_id")
            challenge = data.get("challenge")

            if not auth["_v369_device_id"](did):
                return error("Invalid device", 400)

            with closing(connect()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    if not device_ok(conn, user.id, did):
                        conn.rollback()
                        return error("Device not active", 403)

                    verified = enroll.verify_and_consume(
                        conn, user.id, did, der,
                        cid, challenge, signature,
                    )
                    if not verified:
                        conn.rollback()
                        return error("Invalid enrollment proof", 403)

                    quick.enable_grant(conn, user.id, did, der)
                    conn.commit()
                except BaseException:
                    conn.rollback()
                    raise

            return response({"enabled": True})
        except (ValueError, TypeError, binascii.Error):
            return error("Invalid request", 400)
        except (sqlite3.Error, RuntimeError):
            current_app.logger.exception("Quick enrollment activation failed")
            return error("Service unavailable", 503)

    @bp.post("/api/mobile/v2/quick-login/challenge")
    def quick_login_challenge_v433():
        data = json_data()
        if data is None:
            return error("Invalid JSON", 400)

        uid = data.get("user_id")
        did = data.get("device_id")

        if type(uid) is not int or uid <= 0:
            return error("Invalid request", 400)
        if not auth["_v369_device_id"](did):
            return error("Invalid request", 400)

        try:
            with closing(connect()) as conn:
                if limited(conn, "challenge"):
                    return error("Too many attempts", 429)

                if not device_ok(conn, uid, did):
                    return error("Authentication failed", 403)

                result = quick.new_challenge(conn, uid, did)
                conn.commit()

            if result is None:
                return error("Authentication failed", 403)

            return response(result)
        except (sqlite3.Error, RuntimeError):
            current_app.logger.exception("Quick challenge failed")
            return error("Service unavailable", 503)

    @bp.post("/api/mobile/v2/quick-login/verify")
    def quick_login_verify_v433():
        data = json_data()
        if data is None:
            return error("Invalid JSON", 400)

        uid = data.get("user_id")
        did = data.get("device_id")

        if type(uid) is not int or uid <= 0:
            return error("Invalid request", 400)
        if not auth["_v369_device_id"](did):
            return error("Invalid request", 400)

        try:
            signature = decode(data.get("signature"))
            cid = data.get("challenge_id")
            challenge = data.get("challenge")

            with closing(connect()) as conn:
                if limited(conn, "verify"):
                    return error("Too many attempts", 429)

                conn.execute("BEGIN IMMEDIATE")
                try:
                    if not device_ok(conn, uid, did):
                        conn.rollback()
                        return error("Authentication failed", 403)

                    user = auth["db"].session.get(auth["User"], uid)
                    if not auth["EmployeeTimeTrackingService"].eligible(user):
                        conn.rollback()
                        return error("Authentication failed", 403)

                    if not quick.verify_and_consume(
                        conn, uid, did, cid, challenge, signature
                    ):
                        conn.rollback()
                        return error("Authentication failed", 403)

                    token = auth["_serializer"]().dumps({
                        "uid": uid,
                        "purpose": "enrollment",
                        "auth_method": "quick",
                        "jti": secrets.token_hex(16),
                    })

                    # Existing token registry, same as password login.
                    conn.commit()

                    # Token registry uses another SQLite connection.
                    # Never call it while holding BEGIN IMMEDIATE.
                    auth["issue_token"](
                        auth["_rate_limit_db_path"](),
                        token, uid, auth["TOKEN_AGE"],
                    )
                except BaseException:
                    conn.rollback()
                    raise

            return response({
                "access_token": token,
                "token_type": "Bearer",
                "expires_in": auth["TOKEN_AGE"],
                "user_id": uid,
            })
        except (ValueError, TypeError, binascii.Error):
            return error("Invalid request", 400)
        except (sqlite3.Error, RuntimeError):
            current_app.logger.exception("Quick verification failed")
            return error("Service unavailable", 503)

    @bp.post("/api/mobile/v2/quick-login/disable")
    def quick_login_disable_v433():
        user = auth["_token_user"]()
        if user is None:
            return error("Unauthorized", 401)

        data = json_data()
        if data is None:
            return error("Invalid JSON", 400)

        did = data.get("device_id")
        if not auth["_v369_device_id"](did):
            return error("Invalid device", 400)

        try:
            with closing(connect()) as conn:
                if not device_ok(conn, user.id, did):
                    return error("Device not active", 403)
                quick.disable_grant(conn, user.id, did)
                conn.commit()

            return response({"enabled": False})
        except (sqlite3.Error, RuntimeError):
            current_app.logger.exception("Quick disable failed")
            return error("Service unavailable", 503)
