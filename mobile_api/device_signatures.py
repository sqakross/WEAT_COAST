"""WCCR mobile device signature verification.

Pure cryptographic helpers. No database or Flask integration.
A valid signature alone does not prove biometric authentication,
device integrity, or physical presence.
"""
import base64
import json
from uuid import UUID

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PublicKey,
)

DOMAIN = b"WCCR-MOBILE-CLOCK-V1\x00"


class DeviceSignatureError(ValueError):
    pass


def canonical_event_bytes(event):
    """Serialize a strictly defined event for signing."""
    if not isinstance(event, dict):
        raise DeviceSignatureError("Invalid event")

    required = {
        "event_id",
        "device_id",
        "action",
        "occurred_at",
        "latitude",
        "longitude",
        "accuracy_m",
    }

    if set(event) != required:
        raise DeviceSignatureError("Invalid event fields")

    for key in ("event_id", "device_id"):
        value = event[key]
        if not isinstance(value, str):
            raise DeviceSignatureError("Invalid " + key)
        try:
            parsed = UUID(value)
        except (ValueError, AttributeError):
            raise DeviceSignatureError("Invalid " + key) from None
        if parsed.version != 4 or str(parsed) != value:
            raise DeviceSignatureError("UUIDv4 required")

    if event["action"] not in ("clock_in", "clock_out"):
        raise DeviceSignatureError("Invalid action")

    from datetime import datetime, timezone
    from math import isfinite

    timestamp = event["occurred_at"]
    if not isinstance(timestamp, str):
        raise DeviceSignatureError("Invalid timestamp")

    try:
        parsed_time = datetime.fromisoformat(
            timestamp.replace("Z", "+00:00")
        )
    except ValueError:
        raise DeviceSignatureError("Invalid timestamp") from None

    if parsed_time.tzinfo is None:
        raise DeviceSignatureError("UTC timestamp required")

    if parsed_time.utcoffset().total_seconds() != 0:
        raise DeviceSignatureError("UTC timestamp required")

    for key, low, high in (
        ("latitude", -90, 90),
        ("longitude", -180, 180),
        ("accuracy_m", 0, 100000),
    ):
        value = event[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or not low <= value <= high
        ):
            raise DeviceSignatureError("Invalid " + key)

    return DOMAIN + json.dumps(
        event,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def verify_device_signature(public_key, event, signature):
    """Verify a raw Ed25519 public key and signature."""
    if not isinstance(public_key, bytes) or len(public_key) != 32:
        raise DeviceSignatureError("Invalid public key")

    if not isinstance(signature, bytes) or len(signature) != 64:
        raise DeviceSignatureError("Invalid signature format")

    payload = canonical_event_bytes(event)

    try:
        key = Ed25519PublicKey.from_public_bytes(public_key)
        key.verify(signature, payload)
    except (InvalidSignature, ValueError):
        return False

    return True


def decode_signature(value):
    if not isinstance(value, str):
        raise DeviceSignatureError("Invalid signature encoding")

    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, base64.binascii.Error):
        raise DeviceSignatureError("Invalid signature encoding") from None

    if len(raw) != 64:
        raise DeviceSignatureError("Invalid signature length")

    return raw