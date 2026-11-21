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
    """Disabled until verified auth and database adapters are installed."""

    # Never issue a challenge using an unverified request.
    context = authenticate_attestation_request()

    if context is None:
        return jsonify({"error": "Unauthorized"}), 401

    # Deliberate activation barrier.
    # Authentication integration and production DB transaction
    # must be implemented and tested before removing this barrier.
    return jsonify({
        "error": "Attestation API not activated"
    }), 503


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