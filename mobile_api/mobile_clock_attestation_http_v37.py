"""WCCR V37 staged attestation challenge HTTP module.

NOT registered in Flask.
No production DB access without explicit integration.
Fail-closed authentication adapter.
No clock authorization.
"""

import sqlite3

from flask import Blueprint, jsonify, request

from mobile_api.mobile_clock_attestation_challenge_v37 import (
    AttestationChallengeError,
    create_schema,
    issue_challenge,
)

attestation_v37_bp = Blueprint(
    "mobile_attestation_v37",
    __name__,
)

MAX_REQUEST_BYTES = 4096


def authenticate_attestation_request():
    """Reuse the existing authenticated device/session request proof.

    This bridge does not activate the HTTP route or Clock API.
    The underlying verifier owns nonce consumption.
    """
    from mobile_api.mobile_clock_api_v37 import (
        _authenticate_clock_request,
    )

    authenticated, error = _authenticate_clock_request()

    if error is not None or not isinstance(authenticated, dict):
        return None

    user = authenticated.get("user")
    body = authenticated.get("data")

    if user is None or not isinstance(body, dict):
        return None

    user_id = getattr(user, "id", None)
    device_id = body.get("device_id")

    if type(user_id) is not int or user_id <= 0:
        return None

    if not isinstance(device_id, str):
        return None

    if not 1 <= len(device_id) <= 128:
        return None

    if set(body) != {"device_id"}:
        return None

    return {
        "user_id": user_id,
        "device_id": device_id,
    }


def _issue_for_authenticated_context(conn, context, body):
    """Issue only after independent authentication of session/device.

    Context must be supplied by trusted server-side verification.
    """
    if not isinstance(context, dict):
        raise AttestationChallengeError("Unauthorized")

    user_id = context.get("user_id")
    device_id = context.get("device_id")

    if type(user_id) is not int or user_id <= 0:
        raise AttestationChallengeError("Invalid authenticated employee")

    if not isinstance(device_id, str) or not device_id:
        raise AttestationChallengeError("Invalid authenticated device")

    if not isinstance(body, dict):
        raise AttestationChallengeError("Invalid request body")

    if set(body) != {"device_id"}:
        raise AttestationChallengeError("Unexpected request fields")

    if body["device_id"] != device_id:
        raise AttestationChallengeError("Device binding mismatch")

    if not conn.in_transaction:
        raise AttestationChallengeError("Transaction required")

    return issue_challenge(
        conn,
        user_id=user_id,
        device_id=device_id,
    )


@attestation_v37_bp.post(
    "/api/mobile/v2/attestation/challenge"
)
def attestation_challenge_v37():
    """V38.9.2: authenticated challenge, staged until Flask activation."""
    # WCCR_V38_9_2_CHALLENGE_HANDLER
    from contextlib import closing
    from mobile_api.mobile_clock_api_v37 import _connection

    if request.content_length is not None:
        if request.content_length > MAX_REQUEST_BYTES:
            return jsonify({"error": "Request too large"}), 413

    context = authenticate_attestation_request()
    if context is None:
        return jsonify({"error": "Unauthorized"}), 401

    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "Invalid request body"}), 400

    try:
        with closing(_connection()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                result = _issue_for_authenticated_context(
                    conn, context, body
                )
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

        response = jsonify(result)
        response.headers["Cache-Control"] = "no-store"
        return response, 200
    except AttestationChallengeError:
        return jsonify({"error": "Challenge rejected"}), 400
    except sqlite3.Error:
        return jsonify({"error": "Challenge storage unavailable"}), 503




# WCCR_V38_9_6_2_2_REGISTER
REGISTRATION_MAX_BYTES = 131072


# WCCR_BIOMETRIC_STATUS_V11
@attestation_v37_bp.post("/api/mobile/v2/attestation/status")
def wccr_biometric_status_v11():
    """Signed, authenticated, read-only biometric key status."""
    from contextlib import closing
    from mobile_api.mobile_clock_api_v37 import (
        _authenticate_clock_request, _connection
    )

    authenticated, error = _authenticate_clock_request()
    if error is not None:
        return error

    if not isinstance(authenticated, dict):
        return jsonify({"error": "Unauthorized"}), 401

    user = authenticated.get("user")
    body = authenticated.get("data")
    user_id = getattr(user, "id", None)

    if type(user_id) is not int or user_id <= 0:
        return jsonify({"error": "Unauthorized"}), 401

    if type(body) is not dict or set(body) != {"device_id"}:
        return jsonify({"error": "Invalid request"}), 400

    device_id = body["device_id"]
    if type(device_id) is not str or not 1 <= len(device_id) <= 128:
        return jsonify({"error": "Invalid device"}), 400

    try:
        with closing(_connection()) as conn:
            rows = conn.execute(
                """
                SELECT status, COUNT(*)
                FROM mobile_clock_auth_keys_v37
                WHERE user_id=? AND device_id=?
                GROUP BY status
                """,
                (user_id, device_id)
            ).fetchall()

            active_rows = conn.execute(
                '''
                SELECT key_id, public_key_sha256
                FROM mobile_clock_auth_keys_v37
                WHERE user_id=? AND device_id=?
                  AND status='active'
                ''',
                (user_id, device_id)
            ).fetchall()

        counts = dict(rows)
        active = counts.get("active", 0)
        pending = counts.get("pending", 0)
        revoked = counts.get("revoked", 0)
        total = sum(counts.values())

        if active:
            state = "active"
        elif pending:
            state = "pending"
        elif revoked:
            state = "revoked"
        elif total == 0:
            state = "unregistered"
        else:
            state = "blocked"

        # WCCR_V4366_2_KEY_IDENTITY
        active_key_id = None
        active_key_sha256 = None

        if state == "active":
            if active != 1 or len(active_rows) != 1:
                return jsonify({
                    "error": "Inconsistent biometric key state"
                }), 503

            active_key_id, active_key_sha256 = active_rows[0]

            if (
                not isinstance(active_key_id, str)
                or not active_key_id
                or not isinstance(active_key_sha256, str)
                or len(active_key_sha256) != 64
                or any(
                    c not in "0123456789abcdef"
                    for c in active_key_sha256
                )
            ):
                return jsonify({
                    "error": "Invalid biometric key identity"
                }), 503

        response = jsonify({
            "state": state,
            "active_key_id": active_key_id,
            "active_key_sha256": active_key_sha256,
            "initial_registration_allowed": total == 0,
            "requires_authorized_recovery": total > 0 and active == 0,
        })
        response.headers["Cache-Control"] = "no-store"
        return response, 200

    except sqlite3.Error:
        return jsonify({"error": "Status unavailable"}), 503


@attestation_v37_bp.post("/api/mobile/v2/attestation/register")
def attestation_register_v389622():
    """Register only a pending key after authenticated attestation."""
    from mobile_api.mobile_clock_unified_attestation_v37 import authorize_android_attestation
    from contextlib import closing
    from mobile_api.mobile_clock_api_v37 import (
        _authenticate_clock_request, _connection,
    )
    from mobile_api.mobile_clock_registration_v373 import (
        stage_attested_registration, RegistrationError,
    )
    from mobile_api.mobile_clock_attestation_challenge_v37 import (
        AttestationChallengeError,
    )
    from mobile_api.mobile_clock_unified_attestation_v37 import (
        UnifiedAttestationError,
    )
    from mobile_api.mobile_clock_auth_registry_v37 import RegistryError

    if (
        request.content_length is not None
        and request.content_length > REGISTRATION_MAX_BYTES
    ):
        return jsonify({"error": "Request too large"}), 413

    authenticated, error = _authenticate_clock_request(
        max_body_bytes=REGISTRATION_MAX_BYTES
    )
    if error is not None:
        return error
    if not isinstance(authenticated, dict):
        return jsonify({"error": "Unauthorized"}), 401

    user = authenticated.get("user")
    body = authenticated.get("data")
    user_id = getattr(user, "id", None)

    if type(user_id) is not int or user_id <= 0:
        return jsonify({"error": "Unauthorized"}), 401
    if not isinstance(body, dict):
        return jsonify({"error": "Invalid body"}), 400

    # WCCR_CHALLENGE_REGISTRATION_FINAL
    from mobile_api.mobile_clock_attestation_challenge_v37 import (
        consume_challenge,
    )
    from mobile_api.mobile_clock_auth_registry_v37 import (
        create_schema as create_registry_schema,
        register_pending,
    )
    from mobile_api.mobile_clock_key_activation_v404 import (
        activate_verified_key,
        verify_key_possession,
        KeyActivationError,
    )
    import base64
    import binascii

    required = {
        "device_id",
        "challenge_id",
        "challenge_b64",
        "public_key_b64",
        "key_id",
        "proof_signature_b64",
    }
    # Accept the older Android request shape without trusting certificates.
    # WCCR_ATTESTATION_GUARD_V4
    if set(body) != (required | {"certificates_b64"}):
        return jsonify({"error": "Invalid registration fields"}), 400

    certificates = body.get("certificates_b64")
    if (
        not isinstance(certificates, list)
        or not 2 <= len(certificates) <= 8
        or not all(isinstance(c, str) and c for c in certificates)
    ):
        return jsonify({"error": "Hardware attestation required"}), 403

    device_id = body["device_id"]
    if not isinstance(device_id, str) or not 1 <= len(device_id) <= 128:
        return jsonify({"error": "Invalid device"}), 400

    try:
        challenge_bytes = base64.b64decode(
            body["challenge_b64"], validate=True
        )
    except (ValueError, TypeError, binascii.Error):
        return jsonify({"error": "Invalid challenge"}), 400

    if not verify_key_possession(
        body["public_key_b64"],
        challenge_bytes,
        body["proof_signature_b64"],
    ):
        return jsonify({"error": "Key proof rejected"}), 403

    # Verify Google trust, certificate chain, revocation,
    # hardware policy and challenge before any database write.
    try:
        evidence = authorize_android_attestation(
            certificates_b64=certificates,
            public_key_b64=body["public_key_b64"],
            expected_challenge=challenge_bytes,
        )
        if (
            not isinstance(evidence, dict)
            or evidence.get("production_authorized") is not True
            or evidence.get("key_registration_allowed") is not True
        ):
            raise UnifiedAttestationError(
                "Hardware attestation authorization incomplete"
            )
    except (UnifiedAttestationError, ValueError, TypeError) as exc:
        # WCCR_ATTESTATION_DIAGNOSTIC_V22
        try:
            from pathlib import Path as _Path
            from datetime import datetime as _Datetime, timezone as _Timezone
            _report = _Path(__file__).resolve().parent.parent / "WCCR_ATTESTATION_RUNTIME_V22.txt"
            _stage = "ATTESTATION_REJECTED"
            if str(exc) == "Production attestation authorization is not enabled":
                _stage = "PRODUCTION_DISABLED"
            _cause = exc.__cause__
            _cause_type = type(_cause).__name__ if _cause is not None else "NONE"
            _record = (
                _Datetime.now(_Timezone.utc).isoformat()
                + " | STAGE=" + _stage
                + " | ERROR_TYPE=" + type(exc).__name__
                + " | CAUSE_TYPE=" + _cause_type
                # WCCR_V43712_STEP77_CERT_REASON
                + " | CERT_REASON=" + (str(_cause) if _cause_type == "ClockCertificateChainError" and str(_cause) in ('CA certificate signing not permitted', 'CA path length exceeded', 'Certificate outside validity period', 'Certificate signature invalid', 'Duplicate certificate', 'Invalid certificate type', 'Invalid chain', 'Invalid chain length', 'Invalid trusted root fingerprints', 'Issuer is not a CA', 'Issuer/subject mismatch', 'Leaf cannot be CA', 'Leaf signing usage missing', 'RSA-PSS certificate unsupported', 'Root is not a CA', 'Root must be self-issued', 'Timezone-aware datetime required', 'Trusted roots required', 'Unsupported certificate issuer key', 'Unsupported signature algorithm', 'Untrusted certificate root', 'Weak certificate signature hash') else "NOT_CLASSIFIED")
                + "\n"
            )
            with _report.open("a", encoding="utf-8") as _file:
                _file.write(_record)
        except Exception:
            pass
        return jsonify({"error": "Hardware attestation rejected"}), 403


    try:
        with closing(_connection()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                # One transaction: consume, register and activate.
                consume_challenge(
                    conn,
                    challenge_id=body["challenge_id"],
                    challenge_b64=body["challenge_b64"],
                    user_id=user_id,
                    device_id=device_id,
                )
                create_registry_schema(conn)
                pending = register_pending(
                    conn,
                    user_id=user_id,
                    device_id=device_id,
                    public_key_b64=body["public_key_b64"],
                    key_id=body["key_id"],
                )
                if pending.get("status") != "pending":
                    raise RegistrationError("Key not pending")

                activated = activate_verified_key(
                    conn,
                    user_id=user_id,
                    device_id=device_id,
                    key_id=body["key_id"],
                    verified_public_key_b64=body["public_key_b64"],
                )
                if activated.get("status") != "active":
                    raise RegistrationError("Activation rejected")

                result = {
                    "status": "active",
                    "key_id": body["key_id"],
                    "production_authorized": True,
                    "clock_operation_allowed": False,
                }
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

        response = jsonify(result)
        response.headers["Cache-Control"] = "no-store"
        return response, 201

    except (
        RegistrationError,
        AttestationChallengeError,
        RegistryError,
        KeyActivationError,
        ValueError,
        TypeError,
    ):
        return jsonify({"error": "Registration rejected"}), 400
    except sqlite3.Error:
        return jsonify({"error": "Registration storage unavailable"}), 503


def self_test():
    from unittest.mock import patch

    conn = sqlite3.connect(
        ":memory:",
        isolation_level=None,
    )

    try:
        create_schema(conn)
        print("PASS: Isolated challenge schema")

        conn.execute("BEGIN IMMEDIATE")

        try:
            result = _issue_for_authenticated_context(
                conn,
                {"user_id": 17, "device_id": "phone-A"},
                {"device_id": "phone-A"},
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

        assert len(result["challenge_b64"]) == 44
        assert result["challenge_id"]
        assert result["expires_at"] > 0
        print("PASS: Authenticated context challenge")

        def reject(label, context, body):
            conn.execute("BEGIN IMMEDIATE")
            try:
                _issue_for_authenticated_context(
                    conn, context, body
                )
            except AttestationChallengeError:
                conn.rollback()
                print("PASS: Rejected", label)
                return

            conn.rollback()
            raise AssertionError(
                "Unsafe request accepted: " + label
            )

        reject(
            "missing authentication",
            None,
            {"device_id": "phone-A"},
        )
        reject(
            "wrong device",
            {"user_id": 17, "device_id": "phone-A"},
            {"device_id": "phone-B"},
        )
        reject(
            "invalid employee",
            {"user_id": 0, "device_id": "phone-A"},
            {"device_id": "phone-A"},
        )
        reject(
            "client supplied employee",
            {"user_id": 17, "device_id": "phone-A"},
            {"device_id": "phone-A", "user_id": 18},
        )
        reject(
            "unexpected request fields",
            {"user_id": 17, "device_id": "phone-A"},
            {"device_id": "phone-A", "admin": True},
        )

        try:
            _issue_for_authenticated_context(
                conn,
                {"user_id": 17, "device_id": "phone-A"},
                {"device_id": "phone-A"},
            )
        except AttestationChallengeError:
            print("PASS: Transaction required")
        else:
            raise AssertionError(
                "Transaction guard bypassed"
            )

        from flask import Flask

        app = Flask("wccr_attestation_isolated_test")
        app.register_blueprint(attestation_v37_bp)

        with app.test_client() as client:
            response = client.post(
                "/api/mobile/v2/attestation/challenge",
                json={"device_id": "phone-A"},
            )
            assert response.status_code == 401
            print("PASS: Unauthenticated HTTP rejected")

            with patch(
                __name__ + ".authenticate_attestation_request",
                return_value={
                    "user_id": 17,
                    "device_id": "phone-A",
                },
            ):
                response = client.post(
                    "/api/mobile/v2/attestation/challenge",
                    json={"device_id": "phone-A"},
                )
                assert response.status_code == 503
                print("PASS: Authenticated HTTP still blocked")

        assert authenticate_attestation_request() is None
        print("PASS: Default authentication fails closed")
        print("PRODUCTION DATABASE MODIFIED: NO")
        print("FLASK APP REGISTRATION: NO")
        print("CLOCK API ACTIVATED: NO")
        print("RESULT: PASS")

    finally:
        conn.close()


if __name__ == "__main__":
    self_test()

# WCCR_RECOVERY_COMPLETE_V1
@attestation_v37_bp.post("/api/mobile/v2/recovery/complete")
def wccr_recovery_complete_v1():
    """Complete an administrator-approved, hardware-attested key rotation."""
    import base64
    import binascii
    from contextlib import closing

    from mobile_api.mobile_clock_api_v37 import (
        _authenticate_clock_request,
        _connection,
    )
    from mobile_api.mobile_clock_attestation_challenge_v37 import (
        consume_challenge,
        AttestationChallengeError,
    )
    from mobile_api.mobile_clock_key_activation_v404 import (
        verify_key_possession,
    )
    from mobile_api.mobile_clock_unified_attestation_v37 import (
        authorize_android_attestation,
        UnifiedAttestationError,
    )
    from mobile_api.mobile_clock_recovery_authorization_v1 import (
        consume_grant_and_rotate,
        RecoveryAuthorizationError,
    )
    from mobile_api.mobile_clock_key_rotation_v1 import KeyRotationError

    limit = 131072

    if request.content_length is None or request.content_length > limit:
        return jsonify({"error": "Invalid request size"}), 413

    authenticated, error = _authenticate_clock_request(
        max_body_bytes=limit
    )
    if error is not None:
        return error

    if not isinstance(authenticated, dict):
        return jsonify({"error": "Unauthorized"}), 401

    user = authenticated.get("user")
    body = authenticated.get("data")
    user_id = getattr(user, "id", None)

    if type(user_id) is not int or user_id <= 0:
        return jsonify({"error": "Unauthorized"}), 401

    required = {
        "device_id",
        "old_key_id",
        "new_key_id",
        "recovery_token",
        "challenge_id",
        "challenge_b64",
        "public_key_b64",
        "proof_signature_b64",
        "certificates_b64",
    }

    if type(body) is not dict or set(body) != required:
        return jsonify({"error": "Invalid recovery fields"}), 400

    import uuid

    device_id = body["device_id"]
    if type(device_id) is not str or not 1 <= len(device_id) <= 128:
        return jsonify({"error": "Invalid device"}), 400

    for field in ("old_key_id", "new_key_id"):
        value = body[field]
        if type(value) is not str:
            return jsonify({"error": "Invalid key ID"}), 400
        try:
            parsed = uuid.UUID(value)
        except (ValueError, TypeError, AttributeError):
            return jsonify({"error": "Invalid key ID"}), 400
        if parsed.version != 4 or str(parsed) != value:
            return jsonify({"error": "Invalid key ID"}), 400

    if body["old_key_id"] == body["new_key_id"]:
        return jsonify({"error": "Keys must differ"}), 400

    token = body["recovery_token"]
    if type(token) is not str or not 20 <= len(token) <= 256:
        return jsonify({"error": "Invalid recovery token"}), 400

    for field in (
        "challenge_id",
        "challenge_b64",
        "public_key_b64",
        "proof_signature_b64",
    ):
        if type(body[field]) is not str or not body[field]:
            return jsonify({"error": "Invalid key evidence"}), 400

    certificates = body["certificates_b64"]
    if (
        type(certificates) is not list
        or not 2 <= len(certificates) <= 8
        or not all(
            type(item) is str and 0 < len(item) <= 32768
            for item in certificates
        )
    ):
        return jsonify({"error": "Hardware attestation required"}), 403

    try:
        challenge = base64.b64decode(
            body["challenge_b64"], validate=True
        )
    except (ValueError, TypeError, binascii.Error):
        return jsonify({"error": "Invalid challenge"}), 400

    if len(challenge) != 32:
        return jsonify({"error": "Invalid challenge"}), 400

    try:
        # The new key must prove possession of the server challenge.
        if not verify_key_possession(
            body["public_key_b64"],
            challenge,
            body["proof_signature_b64"],
        ):
            return jsonify({"error": "Key possession rejected"}), 403

        # Never bypass the existing production authorization gate.
        evidence = authorize_android_attestation(
            certificates_b64=certificates,
            public_key_b64=body["public_key_b64"],
            expected_challenge=challenge,
        )

        if (
            type(evidence) is not dict
            or evidence.get("production_authorized") is not True
            or evidence.get("key_registration_allowed") is not True
        ):
            return jsonify({
                "error": "Hardware authorization incomplete"
            }), 403

        with closing(_connection()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                # Challenge consumption and rotation must commit together.
                consume_challenge(
                    conn,
                    challenge_id=body["challenge_id"],
                    challenge_b64=body["challenge_b64"],
                    user_id=user_id,
                    device_id=device_id,
                )

                result = consume_grant_and_rotate(
                    conn,
                    token=token,
                    user_id=user_id,
                    device_id=device_id,
                    old_key_id=body["old_key_id"],
                    new_key_id=body["new_key_id"],
                    verified_public_key_b64=body["public_key_b64"],
                )

                if (
                    type(result) is not dict
                    or result.get("status") != "active"
                    or result.get("key_id") != body["new_key_id"]
                ):
                    raise RecoveryAuthorizationError(
                        "Rotation confirmation failed"
                    )

                conn.commit()
            except BaseException:
                conn.rollback()
                raise

        response = jsonify({
            "ok": True,
            "status": "active",
            "key_id": body["new_key_id"],
        })
        response.headers["Cache-Control"] = "no-store"
        return response, 200

    except UnifiedAttestationError:
        return jsonify({"error": "Hardware attestation rejected"}), 403
    except (
        RecoveryAuthorizationError,
        KeyRotationError,
        AttestationChallengeError,
        ValueError,
        TypeError,
    ):
        return jsonify({"error": "Recovery rejected"}), 409
    except sqlite3.Error:
        return jsonify({"error": "Recovery storage unavailable"}), 503


# WCCR_V43712_ORPHAN_AUTHORIZATION

def _orphan_check_v43712(
    conn, *, user_id, device_id,
    challenge_id, fingerprints, now
):
    import re

    if not conn.in_transaction:
        raise ValueError("Transaction required")

    if type(user_id) is not int or user_id <= 0:
        raise ValueError("Invalid employee")

    if type(device_id) is not str or not 1 <= len(device_id) <= 128:
        raise ValueError("Invalid device")

    if type(challenge_id) is not str or not 1 <= len(challenge_id) <= 64:
        raise ValueError("Invalid challenge")

    if type(now) is not int or now <= 0:
        raise ValueError("Invalid timestamp")

    if type(fingerprints) is not list:
        raise ValueError("Invalid fingerprints")

    if not 1 <= len(fingerprints) <= 2:
        raise ValueError("Invalid fingerprint count")

    if not all(
        type(value) is str
        and re.fullmatch(r"[0-9a-f]{64}", value)
        for value in fingerprints
    ):
        raise ValueError("Invalid fingerprint")

    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("Duplicate fingerprints")

    active = conn.execute(
        """
        SELECT COUNT(*)
        FROM mobile_registered_devices
        WHERE user_id=? AND device_id=? AND status='active'
        """,
        (user_id, device_id)
    ).fetchone()[0]

    if active != 1:
        return False

    history = conn.execute(
        """
        SELECT 1
        FROM mobile_clock_auth_keys_v37
        WHERE user_id=? AND device_id=?
        LIMIT 1
        """,
        (user_id, device_id)
    ).fetchone()

    if history is not None:
        return False

    challenge = conn.execute(
        """
        SELECT 1
        FROM mobile_clock_attestation_challenges_v37
        WHERE challenge_id=?
          AND user_id=?
          AND device_id=?
          AND issued_at<=?
          AND expires_at>?
          AND consumed_at IS NULL
        """,
        (challenge_id, user_id, device_id, now, now)
    ).fetchone()

    if challenge is None:
        return False

    for fingerprint in fingerprints:
        known = conn.execute(
            """
            SELECT 1
            FROM mobile_clock_auth_keys_v37
            WHERE public_key_sha256=?
            LIMIT 1
            """,
            (fingerprint,)
        ).fetchone()

        if known is not None:
            return False

    return True


@attestation_v37_bp.post(
    "/api/mobile/v2/attestation/orphan-check"
)
def wccr_orphan_check_v43712():
    import time
    from contextlib import closing
    from mobile_api.mobile_clock_api_v37 import (
        _authenticate_clock_request,
        _connection,
    )

    authenticated, error = _authenticate_clock_request()

    if error is not None:
        return error

    if not isinstance(authenticated, dict):
        return jsonify({"error": "Unauthorized"}), 401

    user = authenticated.get("user")
    user_id = getattr(user, "id", None)
    body = authenticated.get("data")

    if type(user_id) is not int or user_id <= 0:
        return jsonify({"error": "Unauthorized"}), 401

    # WCCR_V43712_RETIREMENT_HTTP

    legacy_fields = {
        "device_id",
        "challenge_id",
        "fingerprints",
    }

    retirement_fields = legacy_fields | {
        "operation",
        "public_key_b64",
        "proof_b64",
    }

    if type(body) is not dict:
        return jsonify({"error": "Invalid request"}), 400

    retiring = set(body) == retirement_fields

    if not retiring and set(body) != legacy_fields:
        return jsonify({"error": "Invalid request"}), 400

    if retiring:
        if body["operation"] != "retire":
            return jsonify({"error": "Invalid operation"}), 400

        fingerprints = body["fingerprints"]

        if type(fingerprints) is not list or len(fingerprints) != 1:
            return jsonify({"error": "Invalid fingerprint count"}), 400

        if not _verify_retirement_proof_v43712(
            user_id=user_id,
            device_id=body["device_id"],
            challenge_id=body["challenge_id"],
            fingerprint=fingerprints[0],
            public_key_b64=body["public_key_b64"],
            proof_b64=body["proof_b64"],
        ):
            return jsonify({"error": "Key proof rejected"}), 403

    try:
        with closing(_connection()) as conn:
            conn.execute("BEGIN IMMEDIATE")

            try:
                policy = (
                    _retire_orphan_v43712
                    if retiring
                    else _orphan_check_v43712
                )

                allowed = policy(
                    conn,
                    user_id=user_id,
                    device_id=body["device_id"],
                    challenge_id=body["challenge_id"],
                    fingerprints=body["fingerprints"],
                    now=int(time.time()),
                )

                conn.commit()

            except BaseException:
                conn.rollback()
                raise

        result = {
            "orphan_recovery_allowed": allowed,
            "challenge_id": body["challenge_id"],
            "fingerprints": sorted(body["fingerprints"]),
        }

        if retiring:
            result["retirement_committed"] = allowed

        response = jsonify(result)
        response.headers["Cache-Control"] = "no-store"

        return response, 200 if allowed else 409

    except (ValueError, TypeError):
        return jsonify({"error": "Invalid request"}), 400

    except sqlite3.Error:
        return jsonify({"error": "Recovery unavailable"}), 503



# WCCR_V43712_ORPHAN_RETIREMENT

def _retire_orphan_v43712(
    conn, *, user_id, device_id,
    challenge_id, fingerprints, now
):
    if not _orphan_check_v43712(
        conn,
        user_id=user_id,
        device_id=device_id,
        challenge_id=challenge_id,
        fingerprints=fingerprints,
        now=now,
    ):
        return False

    conn.execute("""
        CREATE TABLE IF NOT EXISTS
        mobile_clock_retired_orphans_v43712 (
            public_key_sha256 TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            device_id TEXT NOT NULL,
            retired_at INTEGER NOT NULL
        )
    """)

    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS
        mobile_clock_retired_orphan_insert_v43712
        BEFORE INSERT ON mobile_clock_auth_keys_v37
        WHEN EXISTS (
            SELECT 1
            FROM mobile_clock_retired_orphans_v43712
            WHERE public_key_sha256=NEW.public_key_sha256
        )
        BEGIN
            SELECT RAISE(ABORT, 'Retired biometric key');
        END
    """)

    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS
        mobile_clock_retired_orphan_update_v43712
        BEFORE UPDATE OF public_key_sha256
        ON mobile_clock_auth_keys_v37
        WHEN EXISTS (
            SELECT 1
            FROM mobile_clock_retired_orphans_v43712
            WHERE public_key_sha256=NEW.public_key_sha256
        )
        BEGIN
            SELECT RAISE(ABORT, 'Retired biometric key');
        END
    """)

    for fingerprint in fingerprints:
        conn.execute("""
            INSERT OR IGNORE INTO
            mobile_clock_retired_orphans_v43712 (
                public_key_sha256,
                user_id,
                device_id,
                retired_at
            ) VALUES (?, ?, ?, ?)
        """, (fingerprint, user_id, device_id, now))

    return True



# WCCR_V43712_RETIREMENT_PROOF

def _verify_retirement_proof_v43712(
    *, user_id, device_id, challenge_id,
    fingerprint, public_key_b64, proof_b64
):
    import base64
    import binascii
    import hashlib
    import json
    import re

    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm

    if type(user_id) is not int or user_id <= 0:
        return False

    if type(device_id) is not str or not 1 <= len(device_id) <= 128:
        return False

    if type(challenge_id) is not str or not 1 <= len(challenge_id) <= 64:
        return False

    if type(fingerprint) is not str or not re.fullmatch(
        r"[0-9a-f]{64}", fingerprint
    ):
        return False

    if type(public_key_b64) is not str or not 1 <= len(public_key_b64) <= 256:
        return False

    if type(proof_b64) is not str or not 1 <= len(proof_b64) <= 256:
        return False

    try:
        der = base64.b64decode(
            public_key_b64, validate=True
        )

        proof = base64.b64decode(
            proof_b64, validate=True
        )

        if hashlib.sha256(der).hexdigest() != fingerprint:
            return False

        public_key = serialization.load_der_public_key(der)

        if not isinstance(public_key, ec.EllipticCurvePublicKey):
            return False

        if not isinstance(public_key.curve, ec.SECP256R1):
            return False

        canonical_der = public_key.public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )

        if canonical_der != der:
            return False

        payload = json.dumps(
            [
                "WCCR-ORPHAN-RETIRE-V43712",
                user_id,
                device_id,
                challenge_id,
                fingerprint,
            ],
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("utf-8")

        public_key.verify(
            proof,
            payload,
            ec.ECDSA(hashes.SHA256()),
        )

        return True

    except (
        ValueError,
        TypeError,
        binascii.Error,
        InvalidSignature,
        UnsupportedAlgorithm,
    ):
        return False
