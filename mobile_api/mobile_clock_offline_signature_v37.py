"""WCCR V37 staged signed offline-event verification.

Signature authenticates event bytes and registered device key.
It does not prove GPS authenticity, biometric confirmation,
trusted device time, or physical presence.

No Flask routes, database writes, or authorization side effects.
"""

import base64
import hashlib
import json

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from mobile_api.mobile_clock_offline_guard_v37 import (
    validate_warehouse_event,
    validate_warehouse_batch,
)

DOMAIN = b"WCCR-MYTIME-OFFLINE-V37-R1\x00"


class OfflineSignatureError(ValueError):
    def __init__(self, message, status=403):
        super().__init__(message)
        self.status = status


def _canonical(event, user_id):
    if type(user_id) is not int or user_id <= 0:
        raise OfflineSignatureError("Invalid user identity")

    if not isinstance(event, dict):
        raise OfflineSignatureError("Invalid signed event")

    # Signed bytes are a deterministic representation of the
    # original event, not a subset of untrusted client fields.
    if set(event) != {
        "operation_id", "action", "recorded_at",
        "device_id", "latitude", "longitude", "accuracy_m",
    }:
        raise OfflineSignatureError(
            "Invalid signed event fields"
        )

    try:
        payload = json.dumps(
            {"user_id": user_id, "event": event},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise OfflineSignatureError(
            "Invalid event encoding"
        ) from exc

    if len(payload) > 4096:
        raise OfflineSignatureError("Event too large")

    return DOMAIN + payload


def verify_offline_signature(
    event, *,
    user_id,
    expected_device_id,
    public_key_der,
    signature_b64,
):
    """Verify P-256 ECDSA signature over full event and user ID."""

    if (
        not isinstance(expected_device_id, str)
        or not expected_device_id
        or event.get("device_id") != expected_device_id
    ):
        raise OfflineSignatureError(
            "Device identity mismatch"
        )

    if (
        not isinstance(public_key_der, bytes)
        or len(public_key_der) > 512
        or not public_key_der
    ):
        raise OfflineSignatureError(
            "Invalid registered public key"
        )

    if (
        not isinstance(signature_b64, str)
        or not 1 <= len(signature_b64) <= 256
    ):
        raise OfflineSignatureError("Invalid signature")

    message = _canonical(event, user_id)

    try:
        key = serialization.load_der_public_key(
            public_key_der
        )
        if (
            not isinstance(key, ec.EllipticCurvePublicKey)
            or not isinstance(key.curve, ec.SECP256R1)
        ):
            raise OfflineSignatureError(
                "Registered key must be P-256"
            )

        signature = base64.b64decode(
            signature_b64, validate=True
        )

        key.verify(
            signature,
            message,
            ec.ECDSA(hashes.SHA256()),
        )
    except OfflineSignatureError:
        raise
    except (
        ValueError, TypeError, InvalidSignature,
        OverflowError,
    ) as exc:
        raise OfflineSignatureError(
            "Offline event signature verification failed"
        ) from exc

    return {
        "signature_verified": True,
        "device_id": expected_device_id,
        "user_id": user_id,
        "signed_message_hash": hashlib.sha256(
            message
        ).hexdigest(),
        "authorized_for_attendance": False,
    }


def validate_signed_warehouse_event(
    event, *,
    user_id,
    expected_device_id,
    public_key_der,
    signature_b64,
    policy,
    received_at=None,
):
    signature = verify_offline_signature(
        event,
        user_id=user_id,
        expected_device_id=expected_device_id,
        public_key_der=public_key_der,
        signature_b64=signature_b64,
    )

    warehouse = validate_warehouse_event(
        event,
        policy=policy,
        received_at=received_at,
    )

    return {
        **warehouse,
        "signature_verified": True,
        "signed_message_hash":
            signature["signed_message_hash"],
        "authorized_for_attendance": False,
    }


def validate_signed_warehouse_batch(
    events, *,
    user_id,
    expected_device_id,
    public_key_der,
    signatures,
    policy,
    received_at=None,
):
    if (
        not isinstance(events, list)
        or not isinstance(signatures, list)
        or len(events) != len(signatures)
    ):
        raise OfflineSignatureError(
            "Signature batch mismatch"
        )

    # Validate the complete sequence and every geofence first.
    warehouse = validate_warehouse_batch(
        events,
        policy=policy,
        received_at=received_at,
    )

    results = []

    for event, signature_b64, item in zip(
        events, signatures, warehouse
    ):
        proof = verify_offline_signature(
            event,
            user_id=user_id,
            expected_device_id=expected_device_id,
            public_key_der=public_key_der,
            signature_b64=signature_b64,
        )

        results.append({
            **item,
            "signature_verified": True,
            "signed_message_hash":
                proof["signed_message_hash"],
            "authorized_for_attendance": False,
        })

    return results
