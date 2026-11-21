"""WCCR V40.5 - verified activation gate.

No HTTP endpoint. No automatic activation.
Attestation verification must be supplied by a trusted server caller.
"""

import sqlite3

from mobile_api.mobile_clock_key_activation_v404 import (
    activate_verified_key,
    KeyActivationError,
)


class VerifiedActivationError(ValueError):
    pass


_REQUIRED_EVIDENCE = (
    "certificate_chain_valid",
    "google_root_matched",
    "revocation_check_passed",
    "android_policy_parsed",
    "public_key_bound",
    "production_authorized",
    "key_registration_allowed",
)


def activate_after_verified_attestation(
    conn, *,
    user_id,
    device_id,
    key_id,
    public_key_b64,
    evidence,
):
    if not isinstance(evidence, dict):
        raise VerifiedActivationError(
            "Server attestation evidence required"
        )

    for field in _REQUIRED_EVIDENCE:
        if evidence.get(field) is not True:
            raise VerifiedActivationError(
                "Attestation authorization missing: " + field
            )

    if evidence.get("user_id") != user_id:
        raise VerifiedActivationError(
            "Employee binding mismatch"
        )

    if evidence.get("device_id") != device_id:
        raise VerifiedActivationError(
            "Device binding mismatch"
        )

    if evidence.get("key_id") != key_id:
        raise VerifiedActivationError(
            "Key binding mismatch"
        )

    if evidence.get("public_key_b64") != public_key_b64:
        raise VerifiedActivationError(
            "Public key evidence mismatch"
        )

    if evidence.get("challenge_verified") is not True:
        raise VerifiedActivationError(
            "Server challenge not verified"
        )

    return activate_verified_key(
        conn,
        user_id=user_id,
        device_id=device_id,
        key_id=key_id,
        verified_public_key_b64=public_key_b64,
    )


def self_test():
    conn = sqlite3.connect(":memory:")

    try:
        conn.execute(
            """
            CREATE TABLE mobile_clock_auth_keys_v37 (
                user_id INTEGER,
                device_id TEXT,
                key_id TEXT,
                public_key_b64 TEXT,
                status TEXT,
                activated_at INTEGER
            )
            """
        )
        conn.commit()

        conn.execute(
            """
            INSERT INTO mobile_clock_auth_keys_v37
            VALUES (1,'device-1','key-1','public-1',
                    'pending',NULL)
            """
        )
        conn.commit()
        conn.execute("BEGIN IMMEDIATE")

        evidence = {
            "certificate_chain_valid": True,
            "google_root_matched": True,
            "revocation_check_passed": True,
            "android_policy_parsed": True,
            "public_key_bound": True,
            "production_authorized": False,
            "key_registration_allowed": False,
            "challenge_verified": True,
            "user_id": 1,
            "device_id": "device-1",
            "key_id": "key-1",
            "public_key_b64": "public-1",
        }

        try:
            activate_after_verified_attestation(
                conn,
                user_id=1,
                device_id="device-1",
                key_id="key-1",
                public_key_b64="public-1",
                evidence=evidence,
            )
        except VerifiedActivationError:
            print("PASS: Unauthorized attestation rejected")
        else:
            raise AssertionError(
                "Unauthorized attestation accepted"
            )

        evidence["production_authorized"] = True

        try:
            activate_after_verified_attestation(
                conn,
                user_id=1,
                device_id="device-1",
                key_id="key-1",
                public_key_b64="public-1",
                evidence=evidence,
            )
        except VerifiedActivationError:
            print("PASS: Missing registration authorization rejected")
        else:
            raise AssertionError(
                "Missing authorization accepted"
            )

        evidence["key_registration_allowed"] = True
        evidence["device_id"] = "wrong-device"

        try:
            activate_after_verified_attestation(
                conn,
                user_id=1,
                device_id="device-1",
                key_id="key-1",
                public_key_b64="public-1",
                evidence=evidence,
            )
        except VerifiedActivationError:
            print("PASS: Wrong device rejected")
        else:
            raise AssertionError(
                "Wrong device accepted"
            )

        conn.rollback()

        print("PASS: Activation gate tests")
        print("PASS: No production database writes")
        print("RESULT: PASS")

    finally:
        conn.close()


if __name__ == "__main__":
    self_test()