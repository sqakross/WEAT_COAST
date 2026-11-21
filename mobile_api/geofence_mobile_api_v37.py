"""WCCR V37 STEP 3.35C - Signed mobile geofence policy endpoint."""

import base64
import binascii
import hashlib
import sqlite3
import time
from contextlib import closing

from flask import current_app, jsonify, request

from mobile_api.device_crypto_v2 import verify_versioned_signature
from mobile_api.geofence_policy_v37 import (
    GeofencePolicyError,
    load_policy,
)
from mobile_api.mobile_session_v369 import consume_nonce



# WCCR_MOBILE_V37_STEP336L4
def _wccr_auth401_diagnostic(api, reason):
    import datetime
    import pathlib
    try:
        allowed_api = {"GEOFENCE", "SESSION"}
        allowed_reason = {
            "BEARER_MISSING",
            "TOKEN_INVALID_FORMAT",
            "TIMESTAMP_OUT_OF_RANGE",
            "SESSION_DEVICE_LOOKUP_FAILED",
            "EMPLOYEE_NOT_ELIGIBLE",
        }
        if api not in allowed_api or reason not in allowed_reason:
            return
        path = (
            pathlib.Path(__file__).resolve().parent.parent /
            "WCCR_MOBILE_V37_AUTH_401_DIAGNOSTIC.txt"
        )
        stamp = datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat()
        with path.open("a", encoding="utf-8") as handle:
            handle.write(
                stamp + " API=" + api +
                " REASON=" + reason + "\n"
            )
    except OSError:
        pass


def register_mobile_geofence_v37(blueprint, connection_factory):
    """Register signed read-only geofence endpoint."""

    @blueprint.get("/api/mobile/v2/geofence/policy")
    def mobile_geofence_policy_v37():
        def error(message, status):
            response = jsonify({"error": message})
            response.headers["Cache-Control"] = "no-store"
            return response, status

        authorization = request.headers.get("Authorization", "")
        if not authorization.startswith("Bearer "):
            _wccr_auth401_diagnostic('GEOFENCE', 'BEARER_MISSING')
            return error("Unauthorized", 401)

        token = authorization[7:].strip()
        if not token or len(token) > 4096:
            _wccr_auth401_diagnostic('GEOFENCE', 'TOKEN_INVALID_FORMAT')
            return error("Unauthorized", 401)

        did = request.args.get("device_id", "")
        try:
            import uuid
            parsed = uuid.UUID(did)
            if parsed.version != 4 or str(parsed) != did:
                raise ValueError()
        except (ValueError, TypeError, AttributeError):
            return error("Invalid device ID", 400)

        stamp = request.headers.get("X-WCCR-Timestamp", "")
        nonce = request.headers.get("X-WCCR-Nonce", "")
        signature = request.headers.get("X-WCCR-Signature", "")

        if (
            not stamp.isascii()
            or not stamp.isdecimal()
            or len(stamp) > 16
            or not nonce.isascii()
            or not 16 <= len(nonce) <= 128
            or not all(c.isalnum() or c in "-_" for c in nonce)
            or len(signature) > 256
        ):
            return error("Invalid request proof", 400)

        now = int(time.time())
        if abs(now - int(stamp)) > 90:
            _wccr_auth401_diagnostic('GEOFENCE', 'TIMESTAMP_OUT_OF_RANGE')
            return error("Request expired", 401)

        try:
            proof = base64.b64decode(signature, validate=True)
        except (ValueError, binascii.Error):
            return error("Invalid signature", 400)

        if not 8 <= len(proof) <= 80:
            return error("Invalid signature", 400)

        token_hash = hashlib.sha256(
            token.encode("utf-8")
        ).hexdigest()

        try:
            with closing(connection_factory()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        """
                        SELECT s.user_id, d.public_key,
                               d.key_algorithm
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
                        (token_hash, did, now),
                    ).fetchone()

                    if row is None:
                        # WCCR_MOBILE_V37_STEP336M1
                        try:
                            _m_token = conn.execute(
                                'SELECT COUNT(*) FROM mobile_sessions_v369 '
                                'WHERE session_hash=?', (token_hash,)
                            ).fetchone()[0]
                            _m_pair = conn.execute(
                                'SELECT COUNT(*) FROM mobile_sessions_v369 '
                                'WHERE session_hash=? AND device_id=?',
                                (token_hash, did)
                            ).fetchone()[0]
                            _m_valid = conn.execute(
                                'SELECT COUNT(*) FROM mobile_sessions_v369 '
                                'WHERE session_hash=? AND device_id=? '
                                'AND revoked=0 AND expires_at>?',
                                (token_hash, did, now)
                            ).fetchone()[0]
                            _m_device = conn.execute(
                                'SELECT COUNT(*) FROM mobile_registered_devices '
                                'WHERE device_id=? AND status=?',
                                (did, 'active')
                            ).fetchone()[0]
                            import datetime as _m_dt
                            import pathlib as _m_path
                            _m_file = (
                                _m_path.Path(__file__).resolve().parent.parent /
                                'WCCR_MOBILE_V37_SESSION_LOOKUP_DIAGNOSTIC.txt'
                            )
                            with _m_file.open('a', encoding='utf-8') as _m_out:
                                _m_out.write(
                                    _m_dt.datetime.now(_m_dt.timezone.utc).isoformat()
                                    + ' API=GEOFENCE'
                                    + ' TOKEN_MATCH=' + str(bool(_m_token))
                                    + ' DEVICE_MATCH=' + str(bool(_m_pair))
                                    + ' SESSION_ACTIVE=' + str(bool(_m_valid))
                                    + ' DEVICE_ACTIVE=' + str(bool(_m_device))
                                    + '\n'
                                )
                        except Exception:
                            pass
                        conn.rollback()
                        _wccr_auth401_diagnostic('GEOFENCE', 'SESSION_DEVICE_LOOKUP_FAILED')
                        return error("Unauthorized", 401)

                    uid, public_key, algorithm = row

                    from models import User
                    from extensions import db
                    from services.employee_time_tracking_service import (
                        EmployeeTimeTrackingService,
                    )

                    user = db.session.get(User, uid)
                    if (
                        user is None
                        or not EmployeeTimeTrackingService.eligible(user)
                    ):
                        conn.rollback()
                        _wccr_auth401_diagnostic('GEOFENCE', 'EMPLOYEE_NOT_ELIGIBLE')
                        return error("Unauthorized", 401)

                    message = (
                        "WCCR-MOBILE-REQUEST-V1\n"
                        "GET\n"
                        "/api/mobile/v2/geofence/policy\n"
                        + str(uid) + "\n"
                        + did + "\n"
                        + stamp + "\n"
                        + nonce + "\n"
                        + token_hash + "\n"
                        + hashlib.sha256(b"").hexdigest()
                    ).encode("utf-8")

                    try:
                        verified = verify_versioned_signature(
                            algorithm,
                            public_key,
                            message,
                            proof,
                        )
                    except Exception:
                        verified = False

                    if not verified:
                        conn.rollback()
                        return error("Invalid device proof", 403)

                    if not consume_nonce(conn, token, nonce):
                        conn.rollback()
                        return error("Request already used", 409)

                    conn.commit()

                except Exception:
                    conn.rollback()
                    raise

            policy = load_policy()
            if not policy["enabled"]:
                return error("Warehouse geofence disabled", 503)

            response = jsonify({
                "version": policy["version"],
                "enabled": policy["enabled"],
                "latitude": policy["latitude"],
                "longitude": policy["longitude"],
                "radius_m": policy["radius_m"],
                "accuracy_max_m": policy["accuracy_max_m"],
                "server_time": int(time.time()),
            })
            response.headers["Cache-Control"] = "no-store"
            return response

        except GeofencePolicyError:
            current_app.logger.exception(
                "Invalid stored mobile geofence policy"
            )
            return error("Geofence configuration unavailable", 503)
        except (sqlite3.Error, RuntimeError):
            current_app.logger.exception(
                "Mobile geofence verification unavailable"
            )
            return error("Geofence service unavailable", 503)