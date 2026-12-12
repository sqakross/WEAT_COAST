
"""WCCR atomic authenticated terminal recovery completion."""

import hashlib
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import (
    load_der_public_key,
    Encoding,
    PublicFormat
)

from services.terminal_device_trust_v1 import (
    TerminalTrustPolicy,
    production_policy
)

from services.terminal_activation_recovery_v1 import (
    RecoveryRejected,
    canonical_uuid,
    validate_identity,
    recovery_message
)


def require(condition):

    if not condition:
        raise RecoveryRejected("Recovery unavailable")


def require_policy():

    policy = production_policy()

    require(
        type(policy) is TerminalTrustPolicy
        and policy.enabled is True
    )


class TerminalRecoveryCompletion:

    def __init__(self, conn, *, clock=None):

        self.conn = conn
        self.clock = clock or time.time

    def now(self):

        value = int(self.clock())

        require(0 < value <= 9223372036854775807)

        return value

    def complete(
        self,
        *,
        terminal_uid,
        recovery_id,
        signature_der
    ):

        require_policy()

        canonical_uuid(recovery_id)

        require(
            isinstance(terminal_uid, str)
            and 1 <= len(terminal_uid) <= 64
        )

        require(
            type(signature_der) is bytes
            and 1 <= len(signature_der) <= 256
        )

        conn = self.conn

        require(not conn.in_transaction)

        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA recursive_triggers=ON")

        require(
            conn.execute(
                "PRAGMA foreign_keys"
            ).fetchone() == (1,)
        )

        require(
            conn.execute(
                "PRAGMA recursive_triggers"
            ).fetchone() == (1,)
        )

        conn.execute("BEGIN IMMEDIATE")

        try:

            require_policy()

            now = self.now()

            watermark = conn.execute("""
                SELECT last_seen
                FROM wccr_terminal_recovery_clock_v1
                WHERE id=1
            """).fetchone()

            require(
                watermark is not None
                and type(watermark[0]) is int
                and now >= watermark[0]
            )

            rows = conn.execute("""
                SELECT
                    r.terminal_uid,
                    r.scanner_uid,
                    r.key_sha256,
                    r.key_id,
                    r.nonce,
                    r.issued_at,
                    r.expires_at,
                    r.consumed_at,
                    k.public_key_der

                FROM wccr_terminal_recovery_v1 r

                JOIN wccr_terminals_v1 t
                    ON t.id=r.terminal_id

                JOIN wccr_terminal_device_keys_v1 k
                    ON k.key_id=r.key_id
                    AND k.terminal_id=t.id

                WHERE r.recovery_id=?
                    AND r.terminal_uid=?
                    AND t.terminal_uid=r.terminal_uid
                    AND t.scanner_uid=r.scanner_uid
                    AND t.enabled=1
                    AND k.status='active'
                    AND k.revoked_at IS NULL
                    AND k.public_key_sha256=r.key_sha256
            """, (
                recovery_id,
                terminal_uid
            )).fetchall()

            require(len(rows) == 1)

            (
                stored_terminal,
                scanner_uid,
                key_sha256,
                key_id,
                nonce,
                issued_at,
                expires_at,
                consumed_at,
                public_der
            ) = rows[0]

            validate_identity(
                stored_terminal,
                scanner_uid,
                key_sha256
            )

            canonical_uuid(key_id)

            require(consumed_at is None)

            require(
                type(issued_at) is int
                and type(expires_at) is int
                and expires_at == issued_at + 60
                and issued_at <= now < expires_at
            )

            require(
                type(nonce) is bytes
                and len(nonce) == 32
            )

            require(
                type(public_der) is bytes
                and 1 <= len(public_der) <= 512
                and hashlib.sha256(
                    public_der
                ).hexdigest() == key_sha256
            )

            message = recovery_message(
                recovery_id,
                stored_terminal,
                scanner_uid,
                key_sha256,
                nonce
            )

            try:

                key = load_der_public_key(public_der)

                require(
                    isinstance(key, ec.EllipticCurvePublicKey)
                    and isinstance(key.curve, ec.SECP256R1)
                )

                require(
                    key.public_bytes(
                        Encoding.DER,
                        PublicFormat.SubjectPublicKeyInfo
                    ) == public_der
                )

                key.verify(
                    signature_der,
                    message,
                    ec.ECDSA(hashes.SHA256())
                )

            except (InvalidSignature, ValueError, TypeError):

                raise RecoveryRejected(
                    "Recovery unavailable"
                ) from None

            final_now = self.now()

            require(
                now <= final_now < expires_at
            )

            require_policy()

            updated = conn.execute("""
                UPDATE wccr_terminal_recovery_v1
                SET consumed_at=?
                WHERE recovery_id=?
                AND consumed_at IS NULL
            """, (
                final_now,
                recovery_id
            ))

            require(updated.rowcount == 1)

            updated = conn.execute("""
                UPDATE wccr_terminal_recovery_clock_v1
                SET last_seen=?
                WHERE id=1
                AND last_seen<=?
            """, (
                final_now,
                final_now
            ))

            require(updated.rowcount == 1)

            require_policy()

            commit_now = self.now()

            require(
                final_now <= commit_now < expires_at
            )

            if commit_now != final_now:

                updated = conn.execute("""
                    UPDATE wccr_terminal_recovery_clock_v1
                    SET last_seen=?
                    WHERE id=1
                    AND last_seen<=?
                """, (
                    commit_now,
                    commit_now
                ))

                require(updated.rowcount == 1)

            conn.commit()

            return {
                "status": "active",
                "terminal_uid": stored_terminal,
                "key_id": key_id
            }

        except BaseException:

            conn.rollback()

            raise
