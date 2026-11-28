"""WCCR V37 mobile clock request security primitives.

No Flask routes. No database writes during import.
"""

import base64
import binascii
import hashlib
import time

from mobile_api.device_crypto_v2 import verify_versioned_signature

MAX_BODY_BYTES = 4096
MAX_SKEW_SECONDS = 90


def validate_request_metadata(timestamp, nonce, signature):
    if (
        not isinstance(timestamp, str)
        or not timestamp.isascii()
        or not timestamp.isdecimal()
        or len(timestamp) > 16
    ):
        return False

    if (
        not isinstance(nonce, str)
        or not nonce.isascii()
        or not 16 <= len(nonce) <= 128
        or not all(c.isalnum() or c in "-_" for c in nonce)
    ):
        return False

    if not isinstance(signature, str) or len(signature) > 256:
        return False

    try:
        if abs(int(time.time()) - int(timestamp)) > MAX_SKEW_SECONDS:
            return False

        decoded = base64.b64decode(signature, validate=True)
        return 8 <= len(decoded) <= 80
    except (ValueError, binascii.Error):
        return False


def canonical_clock_message(
    method, path, user_id, device_id,
    timestamp, nonce, token, body
):
    if method != "POST":
        raise ValueError("POST required")

    if path not in (((
        "/api/mobile/v2/clock/in",
        "/api/mobile/v2/clock/out",
        "/api/mobile/v2/attestation/challenge",
        "/api/mobile/v2/attestation/register",
        "/api/mobile/v2/attestation/orphan-check",
    ) + ('/api/mobile/v2/attestation/status',) + ('/api/mobile/v2/corrections/list', '/api/mobile/v2/corrections/create'))):
        raise ValueError("Invalid clock path")

    if type(user_id) is not int or user_id <= 0:
        raise ValueError("Invalid user")

    if not isinstance(device_id, str) or not device_id:
        raise ValueError("Invalid device")

    if not isinstance(token, str) or not token:
        raise ValueError("Invalid session")

    max_body = (131072 if path == "/api/mobile/v2/attestation/register" else MAX_BODY_BYTES)
    if type(body) is not bytes or len(body) > max_body:
        raise ValueError("Invalid request body")

    if not validate_request_metadata(
        timestamp, nonce, base64.b64encode(b"0" * 64).decode()
    ):
        raise ValueError("Invalid metadata")

    return (
        "WCCR-MOBILE-REQUEST-V1\n"
        + method + "\n"
        + path + "\n"
        + str(user_id) + "\n"
        + device_id + "\n"
        + timestamp + "\n"
        + nonce + "\n"
        + hashlib.sha256(token.encode("utf-8")).hexdigest()
        + "\n"
        + hashlib.sha256(body).hexdigest()
    ).encode("utf-8")


def verify_clock_signature(
    algorithm, public_key, message, signature_b64
):
    try:
        signature = base64.b64decode(
            signature_b64, validate=True
        )
        return bool(verify_versioned_signature(
            algorithm, public_key, message, signature
        ))
    except (ValueError, TypeError, binascii.Error):
        return False
