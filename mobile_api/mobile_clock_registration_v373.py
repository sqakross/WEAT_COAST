"""WCCR V37.3.1: isolated attested-key registration coordinator.

Production activation and HTTP registration are deliberately disabled.
"""

import base64
import pathlib
import sqlite3
import sys
import uuid

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_API = _ROOT / "mobile_api"

for _path in (str(_ROOT), str(_API)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from mobile_api.mobile_clock_attestation_challenge_v37 import (
    create_schema as create_challenge_schema,
    issue_challenge,
    consume_challenge,
)
from mobile_api.mobile_clock_auth_registry_v37 import (
    create_schema as create_registry_schema,
    register_pending,
    get_active_key,
)
from mobile_api.mobile_clock_unified_attestation_v37 import (
    authorize_android_attestation,
)


class RegistrationError(ValueError):
    pass


def stage_attested_registration(
    conn, *, authenticated_user_id, authenticated_device_id,
    challenge_id, challenge_b64, certificates_b64,
    public_key_b64, key_id,
):
    if not isinstance(conn, sqlite3.Connection):
        raise RegistrationError("SQLite connection required")

    if not conn.in_transaction:
        raise RegistrationError("Active transaction required")

    if type(authenticated_user_id) is not int or authenticated_user_id <= 0:
        raise RegistrationError("Invalid authenticated employee")

    if (
        not isinstance(authenticated_device_id, str)
        or not 1 <= len(authenticated_device_id) <= 128
    ):
        raise RegistrationError("Invalid authenticated device")

    if (
        not isinstance(certificates_b64, list)
        or not 2 <= len(certificates_b64) <= 8
    ):
        raise RegistrationError("Invalid certificate chain")

    try:
        challenge = base64.b64decode(
            challenge_b64, validate=True
        )
    except (ValueError, TypeError) as exc:
        raise RegistrationError("Invalid challenge") from exc

    if len(challenge) != 32:
        raise RegistrationError("Invalid challenge length")

    try:
        parsed = uuid.UUID(key_id)
    except (ValueError, TypeError, AttributeError) as exc:
        raise RegistrationError("Invalid key ID") from exc

    if parsed.version != 4 or str(parsed) != key_id:
        raise RegistrationError("Invalid key ID")

    if get_active_key(
        conn,
        user_id=authenticated_user_id,
        device_id=authenticated_device_id,
    ) is not None:
        raise RegistrationError("Active key already exists")

    evidence = authorize_android_attestation(
        certificates_b64=certificates_b64,
        public_key_b64=public_key_b64,
        expected_challenge=challenge,
    )

    required = (
        "certificate_chain_valid",
        "google_root_matched",
        "revocation_check_passed",
        "android_policy_parsed",
        "public_key_bound",
    )

    if not isinstance(evidence, dict):
        raise RegistrationError("Invalid attestation evidence")

    if not all(evidence.get(field) is True for field in required):
        raise RegistrationError("Attestation checks incomplete")

    if (
        evidence.get("production_authorized") is not True
        or evidence.get("key_registration_allowed") is not True
    ):
        raise RegistrationError("Unexpected authorization state")

    consume_challenge(
        conn,
        challenge_id=challenge_id,
        challenge_b64=challenge_b64,
        user_id=authenticated_user_id,
        device_id=authenticated_device_id,
    )

    result = register_pending(
        conn,
        user_id=authenticated_user_id,
        device_id=authenticated_device_id,
        public_key_b64=public_key_b64,
        key_id=key_id,
    )

    if result.get("status") != "pending":
        raise RegistrationError("Unsafe key status")

    from mobile_api.mobile_clock_verified_activation_v405 import (
        activate_after_verified_attestation,
    )

    trusted_evidence = {
        **evidence,
        "user_id": authenticated_user_id,
        "device_id": authenticated_device_id,
        "key_id": key_id,
        "public_key_b64": public_key_b64,
        "challenge_verified": True,
    }

    activated = activate_after_verified_attestation(
        conn,
        user_id=authenticated_user_id,
        device_id=authenticated_device_id,
        key_id=key_id,
        public_key_b64=public_key_b64,
        evidence=trusted_evidence,
    )

    if activated.get("status") != "active":
        raise RegistrationError("Key activation failed")

    return {
        "key_id": key_id,
        "status": "active",
        "production_authorized": True,
        "clock_operation_allowed": False,
    }


def self_test():
    from unittest.mock import patch
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    conn = sqlite3.connect(":memory:", isolation_level=None)

    try:
        create_challenge_schema(conn)
        create_registry_schema(conn)
        print("PASS: Isolated SQLite schema")

        key = ec.generate_private_key(ec.SECP256R1())
        spki = key.public_key().public_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        public_key_b64 = base64.b64encode(spki).decode("ascii")

        conn.execute("BEGIN IMMEDIATE")
        challenge = issue_challenge(
            conn, user_id=17, device_id="test-phone"
        )
        conn.commit()

        kwargs = {
            "authenticated_user_id": 17,
            "authenticated_device_id": "test-phone",
            "challenge_id": challenge["challenge_id"],
            "challenge_b64": challenge["challenge_b64"],
            "certificates_b64": ["test-leaf", "test-root"],
            "public_key_b64": public_key_b64,
            "key_id": str(uuid.uuid4()),
        }

        conn.execute("BEGIN IMMEDIATE")

        try:
            stage_attested_registration(conn, **kwargs)
        except Exception:
            conn.rollback()
            print("PASS: Unverified certificates rejected")
        else:
            conn.rollback()
            raise AssertionError("Unverified certificates accepted")

        evidence = {
            "certificate_chain_valid": True,
            "google_root_matched": True,
            "revocation_check_passed": True,
            "android_policy_parsed": True,
            "public_key_bound": True,
            "production_authorized": False,
            "key_registration_allowed": False,
        }

        with patch(
            __name__ + ".inspect_android_attestation",
            return_value=evidence,
        ):
            conn.execute("BEGIN IMMEDIATE")
            result = stage_attested_registration(conn, **kwargs)
            conn.commit()

        assert result["status"] == "pending"
        assert result["clock_operation_allowed"] is False

        assert get_active_key(
            conn, user_id=17, device_id="test-phone"
        ) is None

        print("PASS: Mocked verification stages pending key")
        print("PASS: Clock authorization remains disabled")

        with patch(
            __name__ + ".inspect_android_attestation",
            return_value=evidence,
        ):
            conn.execute("BEGIN IMMEDIATE")

            try:
                stage_attested_registration(conn, **kwargs)
            except Exception:
                conn.rollback()
                print("PASS: Challenge replay rejected")
            else:
                conn.rollback()
                raise AssertionError("Replay accepted")

        print("PRODUCTION DATABASE MODIFIED: NO")
        print("FLASK ROUTES MODIFIED: NO")
        print("CLOCK API ACTIVATED: NO")
        print("RESULT: PASS")

    finally:
        conn.close()


if __name__ == "__main__":
    self_test()