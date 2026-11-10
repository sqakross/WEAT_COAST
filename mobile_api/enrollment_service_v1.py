"""WCCR Android enrollment proof-of-possession protocol.

Isolated prototype. Challenges are stored in memory and are NOT
suitable for production or multi-worker Flask deployments.
"""

import hashlib
import secrets
import threading
import time
import uuid
from dataclasses import dataclass

from mobile_api.device_crypto_v2 import (
    ALGORITHM,
    load_p256_public_key,
    verify_versioned_signature,
)
from mobile_api.enrollment_policy import (
    require_enrollment_admin,
    require_distinct_target,
)


DOMAIN = b"WCCR-MOBILE-ENROLL-V1\x00"
CHALLENGE_TTL_SECONDS = 300


class EnrollmentError(ValueError):
    pass


@dataclass(frozen=True)
class EnrollmentChallenge:
    challenge_id: str
    actor_id: int
    user_id: int
    device_id: str
    key_fingerprint: bytes
    nonce: bytes
    expires_at: float


class EnrollmentServiceV1:
    def __init__(self):
        self._lock = threading.Lock()
        self._pending = {}

    @staticmethod
    def _device_id(value):
        if type(value) is not str:
            raise EnrollmentError("Invalid device ID")
        try:
            parsed = uuid.UUID(value)
        except (ValueError, AttributeError):
            raise EnrollmentError("Invalid device ID") from None
        if parsed.version != 4 or str(parsed) != value:
            raise EnrollmentError("Device ID must be canonical UUIDv4")
        return value

    @staticmethod
    def _fingerprint(public_key_der):
        load_p256_public_key(public_key_der)
        return hashlib.sha256(public_key_der).digest()

    @staticmethod
    def signing_bytes(challenge):
        return (
            DOMAIN
            + challenge.challenge_id.encode("ascii")
            + b"\x00"
            + str(challenge.actor_id).encode("ascii")
            + b"\x00"
            + str(challenge.user_id).encode("ascii")
            + b"\x00"
            + challenge.device_id.encode("ascii")
            + b"\x00"
            + challenge.key_fingerprint
            + challenge.nonce
        )

    def begin(self, actor, user_id, device_id, public_key_der):
        actor_id = require_enrollment_admin(actor, "register")
        require_distinct_target(actor_id, user_id)
        device_id = self._device_id(device_id)
        fingerprint = self._fingerprint(public_key_der)

        now = time.monotonic()
        challenge = EnrollmentChallenge(
            challenge_id=str(uuid.uuid4()),
            actor_id=actor_id,
            user_id=user_id,
            device_id=device_id,
            key_fingerprint=fingerprint,
            nonce=secrets.token_bytes(32),
            expires_at=now + CHALLENGE_TTL_SECONDS,
        )

        with self._lock:
            self._pending[challenge.challenge_id] = challenge

        return challenge

    def confirm(
        self, actor, challenge_id, user_id,
        device_id, public_key_der, signature_der
    ):
        actor_id = require_enrollment_admin(actor, "register")
        require_distinct_target(actor_id, user_id)
        device_id = self._device_id(device_id)
        fingerprint = self._fingerprint(public_key_der)

        if type(challenge_id) is not str:
            raise EnrollmentError("Invalid challenge ID")

        # Consume before verification. Even an invalid attempt cannot
        # reuse the same challenge. This is a prototype-only store.
        with self._lock:
            challenge = self._pending.pop(challenge_id, None)

        if challenge is None:
            raise EnrollmentError("Challenge missing or already used")

        if time.monotonic() >= challenge.expires_at:
            raise EnrollmentError("Challenge expired")

        if (
            challenge.actor_id != actor_id
            or challenge.user_id != user_id
            or challenge.device_id != device_id
            or not secrets.compare_digest(
                challenge.key_fingerprint, fingerprint
            )
        ):
            raise EnrollmentError("Challenge binding mismatch")

        if not verify_versioned_signature(
            ALGORITHM,
            public_key_der,
            self.signing_bytes(challenge),
            signature_der,
        ):
            raise EnrollmentError("Invalid enrollment signature")

        # The caller must still enforce server-side device uniqueness,
        # attestation policy, and transactional persistence/audit.
        return {
            "actor_id": actor_id,
            "user_id": user_id,
            "device_id": device_id,
            "key_algorithm": ALGORITHM,
            "public_key_der": public_key_der,
            "proof_verified": True,
        }
