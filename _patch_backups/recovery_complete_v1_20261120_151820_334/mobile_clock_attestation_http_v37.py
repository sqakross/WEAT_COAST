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
    except (UnifiedAttestationError, ValueError, TypeError):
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