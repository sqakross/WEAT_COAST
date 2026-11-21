"""WCCR V37.5.3 - isolated Samsung attestation diagnostic.

No Flask routes.
No database writes.
No device enrollment.
No attendance operations.
"""

import base64
import binascii
import json

MAX_PAYLOAD_BYTES = 32768
MAX_CERTIFICATES = 8


class DiagnosticError(ValueError):
    pass


def _decode_base64(value, field, minimum, maximum):
    if not isinstance(value, str):
        raise DiagnosticError(field + ": string required")

    try:
        decoded = base64.b64decode(
            value,
            validate=True,
        )
    except (binascii.Error, ValueError) as exc:
        raise DiagnosticError(
            field + ": invalid Base64"
        ) from exc

    if not minimum <= len(decoded) <= maximum:
        raise DiagnosticError(
            field + ": invalid decoded size"
        )

    return decoded


def parse_payload(raw):
    if not isinstance(raw, bytes):
        raise DiagnosticError("Bytes required")

    if not 1 <= len(raw) <= MAX_PAYLOAD_BYTES:
        raise DiagnosticError("Invalid payload size")

    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise DiagnosticError("Invalid JSON") from exc

    if not isinstance(data, dict):
        raise DiagnosticError("JSON object required")

    required = {
        "challenge_b64",
        "public_key_b64",
        "certificates_b64",
    }

    if set(data) != required:
        raise DiagnosticError("Unexpected JSON fields")

    challenge = _decode_base64(
        data["challenge_b64"],
        "challenge",
        32,
        32,
    )

    _decode_base64(
        data["public_key_b64"],
        "public_key",
        50,
        256,
    )

    certificates = data["certificates_b64"]

    if not isinstance(certificates, list):
        raise DiagnosticError(
            "Certificates must be a list"
        )

    if not 2 <= len(certificates) <= MAX_CERTIFICATES:
        raise DiagnosticError(
            "Invalid certificate count"
        )

    for index, certificate in enumerate(certificates):
        _decode_base64(
            certificate,
            "certificate_" + str(index),
            100,
            16384,
        )

    return data, challenge


def validate_attestation(raw):
    from mobile_api.mobile_clock_unified_attestation_v37 import (
        inspect_android_attestation,
    )

    data, challenge = parse_payload(raw)

    result = inspect_android_attestation(
        certificates_b64=data["certificates_b64"],
        public_key_b64=data["public_key_b64"],
        expected_challenge=challenge,
    )

    if not isinstance(result, dict):
        raise DiagnosticError(
            "Invalid validator response"
        )

    for field in (
        "production_authorized",
        "key_registration_allowed",
        "clock_operation_allowed",
    ):
        if result.get(field) is not False:
            raise DiagnosticError(
                "Unsafe authorization state: " + field
            )

    return result


def self_test():
    import os
    from unittest.mock import patch

    challenge = base64.b64encode(
        os.urandom(32)
    ).decode("ascii")

    payload = {
        "challenge_b64": challenge,
        "public_key_b64": base64.b64encode(
            b"P" * 91
        ).decode("ascii"),
        "certificates_b64": [
            base64.b64encode(
                b"A" * 300
            ).decode("ascii"),
            base64.b64encode(
                b"B" * 300
            ).decode("ascii"),
        ],
    }

    raw = json.dumps(payload).encode("utf-8")

    parsed, decoded_challenge = parse_payload(raw)

    assert parsed == payload
    assert decoded_challenge == base64.b64decode(
        challenge
    )

    print("PASS: Valid payload structure")

    invalid_payloads = [
        b"",
        b"{}",
        b"[]",
        b"invalid JSON",
        b"X" * (MAX_PAYLOAD_BYTES + 1),
    ]

    for invalid in invalid_payloads:
        try:
            parse_payload(invalid)
        except DiagnosticError:
            continue

        raise AssertionError(
            "Invalid payload accepted"
        )

    print("PASS: Invalid payloads rejected")

    bad_challenge = dict(payload)
    bad_challenge["challenge_b64"] = "AAAA"

    try:
        parse_payload(
            json.dumps(bad_challenge).encode("utf-8")
        )
    except DiagnosticError:
        pass
    else:
        raise AssertionError(
            "Invalid challenge accepted"
        )

    print("PASS: Invalid challenge rejected")

    safe_result = {
        "production_authorized": False,
        "key_registration_allowed": False,
        "clock_operation_allowed": False,
    }

    patch_target = (
        "mobile_api.mobile_clock_unified_attestation_v37."
        "inspect_android_attestation"
    )

    with patch(
        patch_target,
        return_value=safe_result,
    ) as mocked:
        result = validate_attestation(raw)

        assert result == safe_result
        mocked.assert_called_once()

        assert mocked.call_args.kwargs[
            "expected_challenge"
        ] == decoded_challenge

    print("PASS: Validator integration")

    unsafe_result = dict(safe_result)
    unsafe_result["clock_operation_allowed"] = True

    with patch(
        patch_target,
        return_value=unsafe_result,
    ):
        try:
            validate_attestation(raw)
        except DiagnosticError:
            pass
        else:
            raise AssertionError(
                "Unsafe authorization accepted"
            )

    print("PASS: Unsafe authorization rejected")
    print("PASS: Fail-closed validation")
    print("HTTP ROUTES REGISTERED: NO")
    print("DATABASE MODIFIED: NO")
    print("CLOCK API ACTIVATED: NO")
    print("RESULT: PASS")


if __name__ == "__main__":
    self_test()