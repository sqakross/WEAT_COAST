"""WCCR terminal recovery request proof.

Preliminary proof of possession only.

Does not create recovery challenges, activate terminals,
issue sessions or modify the database.

The caller must enforce durable request replay protection
before accepting a verified proof.
"""

import hashlib
import hmac
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import (
    load_der_public_key,
    Encoding,
    PublicFormat
)

from services.terminal_activation_recovery_v1 import (
    canonical_uuid,
    validate_identity,
    RecoveryRejected
)

from services.terminal_device_trust_v1 import (
    production_policy,
    TerminalTrustPolicy
)

PROOF_MAX_AGE_SECONDS = 30
PROOF_FUTURE_TOLERANCE_SECONDS = 5

DOMAIN = "WCCR-TERMINAL-RECOVERY-REQUEST-V1"


def require(condition):

    if not condition:
        raise RecoveryRejected(
            "Recovery unavailable"
        )


def proof_message(
    terminal_uid,
    scanner_uid,
    key_sha256,
    request_id,
    issued_at
):

    validate_identity(
        terminal_uid,
        scanner_uid,
        key_sha256
    )

    canonical_uuid(request_id)

    require(
        type(issued_at) is int
        and 0 < issued_at <= 9223372036854775807
    )

    return "\n".join((
        DOMAIN,
        terminal_uid,
        scanner_uid,
        key_sha256,
        request_id,
        str(issued_at)
    )).encode("ascii")


def require_policy():

    policy = production_policy()

    require(
        type(policy) is TerminalTrustPolicy
        and policy.enabled is True
    )


def verify_request_proof(
    conn,
    *,
    terminal_uid,
    scanner_uid,
    key_sha256,
    request_id,
    issued_at,
    signature_der,
    clock=None
):

    require_policy()

    require(
        type(signature_der) is bytes
        and 0 < len(signature_der) <= 256
    )

    message = proof_message(
        terminal_uid,
        scanner_uid,
        key_sha256,
        request_id,
        issued_at
    )

    now = int(
        (clock or time.time)()
    )

    require(now > 0)

    require(
        now - PROOF_MAX_AGE_SECONDS
        <= issued_at
        <= now + PROOF_FUTURE_TOLERANCE_SECONDS
    )

    rows = conn.execute(
        """
        SELECT k.key_id,
               k.public_key_der
        FROM wccr_terminals_v1 AS t
        JOIN wccr_terminal_device_keys_v1 AS k
          ON k.terminal_id=t.id
        WHERE t.terminal_uid=?
          AND t.scanner_uid=?
          AND t.enabled=1
          AND k.public_key_sha256=?
          AND k.status='active'
          AND k.revoked_at IS NULL
        """,
        (
            terminal_uid,
            scanner_uid,
            key_sha256
        )
    ).fetchall()

    require(len(rows) == 1)

    key_id, public_der = rows[0]

    canonical_uuid(key_id)

    require(
        type(public_der) is bytes
        and 0 < len(public_der) <= 512
    )

    require(
        hmac.compare_digest(
            hashlib.sha256(
                public_der
            ).hexdigest(),
            key_sha256
        )
    )

    try:

        public_key = load_der_public_key(
            public_der
        )

        require(
            isinstance(
                public_key,
                ec.EllipticCurvePublicKey
            )
            and isinstance(
                public_key.curve,
                ec.SECP256R1
            )
        )

        require(
            public_key.public_bytes(
                Encoding.DER,
                PublicFormat.SubjectPublicKeyInfo
            ) == public_der
        )

        public_key.verify(
            signature_der,
            message,
            ec.ECDSA(hashes.SHA256())
        )

    except (
        InvalidSignature,
        ValueError,
        TypeError
    ):

        raise RecoveryRejected(
            "Recovery unavailable"
        ) from None

    require_policy()

    final_now = int(
        (clock or time.time)()
    )

    require(
        final_now >= now
        and final_now - PROOF_MAX_AGE_SECONDS
            <= issued_at
        <= final_now + PROOF_FUTURE_TOLERANCE_SECONDS
    )

    return {
        "terminal_uid": terminal_uid,
        "scanner_uid": scanner_uid,
        "key_sha256": key_sha256,
        "key_id": key_id,
        "request_id": request_id,
        "issued_at": issued_at,
        "expires_at":
            issued_at + PROOF_MAX_AGE_SECONDS
    }
