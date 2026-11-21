"""WCCR V37 - staged authenticated clock signature verification.

No database writes, Flask registration, or attendance activation.
The public key MUST be obtained from a trusted server-side
device-bound registration, never from the clock request.
"""

import base64
import binascii
import hashlib
import re
import time
import uuid

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

PREFIX = "WCCR-CLOCK-AUTH-V37"
MAX_AGE_SECONDS = 90


class ClockAuthProofError(ValueError):
    pass


def canonical_payload(*, user_id, action, operation_id,
                      issued_at_ms, token):
    if type(user_id) is not int or user_id <= 0:
        raise ClockAuthProofError("Invalid employee")

    if action not in ("Clock In", "Clock Out"):
        raise ClockAuthProofError("Invalid action")

    try:
        parsed = uuid.UUID(operation_id)
    except (ValueError, TypeError, AttributeError):
        raise ClockAuthProofError("Invalid operation ID")

    if str(parsed) != operation_id or parsed.version != 4:
        raise ClockAuthProofError("UUID v4 required")

    if type(issued_at_ms) is not int:
        raise ClockAuthProofError("Invalid timestamp")

    if not isinstance(token, str) or not token:
        raise ClockAuthProofError("Invalid session")

    token_hash = hashlib.sha256(
        token.encode("utf-8")
    ).hexdigest()

    return "\n".join((
        PREFIX,
        str(user_id),
        action,
        operation_id,
        str(issued_at_ms),
        token_hash,
    )).encode("utf-8")


def verify_proof(*, registered_public_key_b64, signature_b64,
                 user_id, action, operation_id, issued_at_ms,
                 token, now_ms=None):
    """Verify against a trusted, device-bound registered public key."""

    payload = canonical_payload(
        user_id=user_id,
        action=action,
        operation_id=operation_id,
        issued_at_ms=issued_at_ms,
        token=token,
    )

    if now_ms is None:
        now_ms = int(time.time() * 1000)

    if type(now_ms) is not int:
        raise ClockAuthProofError("Invalid server timestamp")

    if abs(now_ms - issued_at_ms) > MAX_AGE_SECONDS * 1000:
        raise ClockAuthProofError("Expired operation proof")

    if not isinstance(registered_public_key_b64, str):
        raise ClockAuthProofError("Invalid registered key")

    if not isinstance(signature_b64, str):
        raise ClockAuthProofError("Invalid signature")

    if len(registered_public_key_b64) > 2048:
        raise ClockAuthProofError("Public key too large")

    if len(signature_b64) > 256:
        raise ClockAuthProofError("Signature too large")

    try:
        key_bytes = base64.b64decode(
            registered_public_key_b64, validate=True
        )
        signature = base64.b64decode(
            signature_b64, validate=True
        )

        public_key = serialization.load_der_public_key(key_bytes)

        if not isinstance(public_key, ec.EllipticCurvePublicKey):
            raise ClockAuthProofError("EC public key required")

        if not isinstance(public_key.curve, ec.SECP256R1):
            raise ClockAuthProofError("P-256 public key required")

        public_key.verify(
            signature,
            payload,
            ec.ECDSA(
                __import__("cryptography.hazmat.primitives.hashes",
                           fromlist=["SHA256"]).SHA256()
            ),
        )
        return True

    except (
        ValueError, TypeError, binascii.Error,
        InvalidSignature,
    ) as exc:
        raise ClockAuthProofError(
            "Invalid authenticated operation signature"
        ) from exc


def self_test():
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec

    private = ec.generate_private_key(ec.SECP256R1())
    public_der = private.public_key().public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    public_b64 = base64.b64encode(public_der).decode("ascii")

    now = int(time.time() * 1000)
    operation_id = str(uuid.uuid4())
    token = "isolated-test-session"

    args = dict(
        user_id=17,
        action="Clock In",
        operation_id=operation_id,
        issued_at_ms=now,
        token=token,
    )

    payload = canonical_payload(**args)
    signature = private.sign(payload, ec.ECDSA(hashes.SHA256()))
    signature_b64 = base64.b64encode(signature).decode("ascii")

    assert verify_proof(
        registered_public_key_b64=public_b64,
        signature_b64=signature_b64,
        **args,
    )
    print("PASS: Valid P-256 signature")

    negative = (
        ("Wrong action", dict(action="Clock Out")),
        ("Wrong employee", dict(user_id=18)),
        ("Wrong session", dict(token="other-session")),
        ("Wrong operation", dict(operation_id=str(uuid.uuid4()))),
        ("Expired proof", dict(issued_at_ms=now - 120000)),
    )

    for name, changes in negative:
        changed = dict(args)
        changed.update(changes)
        try:
            verify_proof(
                registered_public_key_b64=public_b64,
                signature_b64=signature_b64,
                now_ms=now,
                **changed,
            )
        except ClockAuthProofError:
            print("PASS: Rejected " + name)
        else:
            raise AssertionError("Accepted " + name)

    other = ec.generate_private_key(ec.SECP256R1())
    other_der = other.public_key().public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    try:
        verify_proof(
            registered_public_key_b64=base64.b64encode(
                other_der
            ).decode("ascii"),
            signature_b64=signature_b64,
            now_ms=now,
            **args,
        )
    except ClockAuthProofError:
        print("PASS: Rejected different device key")
    else:
        raise AssertionError("Accepted different key")

    print("RESULT: PASS")


if __name__ == "__main__":
    self_test()