"""WCCR terminal activation recovery V1.

Isolated service component.
Not registered as a production HTTP endpoint.
Recovery confirms an existing active key.
It never activates, replaces or revokes a device key.
"""

import hashlib
import hmac
import re
import secrets
import sqlite3
import time
import uuid

from mobile_api.device_crypto_v2 import verify_p256_signature
from services.terminal_device_trust_v1 import production_policy

RECOVERY_TTL = 60


class RecoveryRejected(ValueError):
    pass


def require(condition):
    if not condition:
        raise RecoveryRejected("Recovery unavailable")


def canonical_uuid(value):
    require(type(value) is str and len(value) == 36)

    try:
        parsed = uuid.UUID(value)
    except ValueError as exc:
        raise RecoveryRejected("Recovery unavailable") from exc

    require(parsed.version == 4 and str(parsed) == value)
    return value


def validate_identity(terminal_uid, scanner_uid, key_sha256):
    require(
        type(terminal_uid) is str
        and re.fullmatch(
            r"[A-Z0-9][A-Z0-9_-]{0,79}",
            terminal_uid
        ) is not None
    )

    require(
        type(scanner_uid) is str
        and re.fullmatch(
            r"[0-9A-F]{2}(?::[0-9A-F]{2}){5}",
            scanner_uid
        ) is not None
    )

    require(
        type(key_sha256) is str
        and re.fullmatch(
            r"[0-9a-f]{64}",
            key_sha256
        ) is not None
    )


def recovery_message(
    recovery_id,
    terminal_uid,
    scanner_uid,
    key_sha256,
    nonce
):
    canonical_uuid(recovery_id)

    validate_identity(
        terminal_uid,
        scanner_uid,
        key_sha256
    )

    require(type(nonce) is bytes and len(nonce) == 32)

    return "\n".join((
        "WCCR-TERMINAL-RECOVERY-V1",
        recovery_id,
        terminal_uid,
        scanner_uid,
        key_sha256,
        nonce.hex()
    )).encode("ascii")


RECOVERY_SCHEMA = """
CREATE TABLE wccr_terminal_recovery_v1 (
    recovery_id TEXT PRIMARY KEY,
    terminal_id INTEGER NOT NULL,
    key_id TEXT NOT NULL,
    terminal_uid TEXT NOT NULL,
    scanner_uid TEXT NOT NULL,
    key_sha256 TEXT NOT NULL,
    nonce BLOB NOT NULL UNIQUE CHECK(length(nonce)=32),
    issued_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    consumed_at INTEGER,
    CHECK(expires_at > issued_at),
    CHECK(consumed_at IS NULL OR consumed_at >= issued_at)
)
"""


def install_isolated_schema(conn):
    require(not conn.in_transaction)
    conn.execute(RECOVERY_SCHEMA)
    conn.commit()


class TerminalRecoveryService:

    def __init__(self, conn, *, clock=None):
        require(isinstance(conn, sqlite3.Connection))
        self.conn = conn
        self.clock = clock if clock is not None else time.time

    def now(self):
        value = int(self.clock())
        require(value > 0)
        return value

    def _require_policy(self):
        require(production_policy().enabled is True)

    def _begin(self):
        require(not self.conn.in_transaction)

        require(
            self.conn.execute(
                "PRAGMA foreign_keys"
            ).fetchone()[0] == 1
        )

        require(
            self.conn.execute(
                "PRAGMA recursive_triggers"
            ).fetchone()[0] == 1
        )

        self.conn.execute("BEGIN IMMEDIATE")

    def _active_key(
        self,
        terminal_uid,
        scanner_uid,
        key_sha256
    ):
        validate_identity(
            terminal_uid,
            scanner_uid,
            key_sha256
        )

        rows = self.conn.execute(
            """
            SELECT t.id,
                   k.key_id,
                   k.public_key_der,
                   k.public_key_sha256
            FROM wccr_terminals_v1 AS t
            JOIN wccr_terminal_device_keys_v1 AS k
              ON k.terminal_id=t.id
            WHERE t.terminal_uid=?
              AND t.scanner_uid=?
              AND t.enabled=1
              AND k.status='active'
              AND k.revoked_at IS NULL
              AND k.public_key_sha256=?
            """,
            (
                terminal_uid,
                scanner_uid,
                key_sha256
            )
        ).fetchall()

        require(len(rows) == 1)

        terminal_id, key_id, public_key, stored_hash = rows[0]

        canonical_uuid(key_id)

        require(
            type(public_key) is bytes
            and 1 <= len(public_key) <= 512
        )

        require(
            hmac.compare_digest(
                hashlib.sha256(public_key).hexdigest(),
                stored_hash
            )
        )

        return terminal_id, key_id, public_key

    def challenge(
        self,
        terminal_uid,
        scanner_uid,
        key_sha256
    ):
        self._require_policy()

        validate_identity(
            terminal_uid,
            scanner_uid,
            key_sha256
        )

        self._begin()

        try:
            terminal_id, key_id, _ = self._active_key(
                terminal_uid,
                scanner_uid,
                key_sha256
            )

            now = self.now()

            # Retire old challenges without changing
            # terminal activation or registered keys.

            self.conn.execute(
                """
                DELETE FROM wccr_terminal_recovery_v1
                WHERE expires_at<=?
                """,
                (now,)
            )

            existing = self.conn.execute(
                """
                SELECT 1
                FROM wccr_terminal_recovery_v1
                WHERE terminal_id=?
                  AND consumed_at IS NULL
                  AND expires_at>?
                """,
                (terminal_id, now)
            ).fetchone()

            require(existing is None)

            recovery_id = str(uuid.uuid4())
            nonce = secrets.token_bytes(32)
            expires = now + RECOVERY_TTL

            self.conn.execute(
                """
                INSERT INTO wccr_terminal_recovery_v1
                (
                    recovery_id,
                    terminal_id,
                    key_id,
                    terminal_uid,
                    scanner_uid,
                    key_sha256,
                    nonce,
                    issued_at,
                    expires_at
                )
                VALUES (?,?,?,?,?,?,?,?,?)
                """,
                (
                    recovery_id,
                    terminal_id,
                    key_id,
                    terminal_uid,
                    scanner_uid,
                    key_sha256,
                    nonce,
                    now,
                    expires
                )
            )

            self.conn.commit()

            return {
                "recovery_id": recovery_id,
                "terminal_uid": terminal_uid,
                "scanner_uid": scanner_uid,
                "key_sha256": key_sha256,
                "nonce_hex": nonce.hex(),
                "expires_at": expires
            }

        except BaseException:
            self.conn.rollback()
            raise

    def complete(self, recovery_id, signature_der):
        self._require_policy()

        canonical_uuid(recovery_id)

        require(
            type(signature_der) is bytes
            and 1 <= len(signature_der) <= 256
        )

        self._begin()

        result = None

        try:
            row = self.conn.execute(
                """
                SELECT terminal_id,
                       key_id,
                       terminal_uid,
                       scanner_uid,
                       key_sha256,
                       nonce,
                       issued_at,
                       expires_at,
                       consumed_at
                FROM wccr_terminal_recovery_v1
                WHERE recovery_id=?
                """,
                (recovery_id,)
            ).fetchone()

            require(row is not None)

            (
                terminal_id,
                key_id,
                terminal_uid,
                scanner_uid,
                key_sha256,
                nonce,
                issued_at,
                expires_at,
                consumed_at
            ) = row

            now = self.now()

            require(
                consumed_at is None
                and issued_at <= now < expires_at
            )

            updated = self.conn.execute(
                """
                UPDATE wccr_terminal_recovery_v1
                SET consumed_at=?
                WHERE recovery_id=?
                  AND consumed_at IS NULL
                """,
                (now, recovery_id)
            )

            require(updated.rowcount == 1)

            # Every well-formed proof attempt consumes
            # the challenge, including invalid signatures.

            try:
                current_id, current_key_id, public_key = (
                    self._active_key(
                        terminal_uid,
                        scanner_uid,
                        key_sha256
                    )
                )

                require(
                    current_id == terminal_id
                    and current_key_id == key_id
                )

                message = recovery_message(
                    recovery_id,
                    terminal_uid,
                    scanner_uid,
                    key_sha256,
                    nonce
                )

                verified = verify_p256_signature(
                    public_key,
                    message,
                    signature_der
                )

                require(verified is True)

                require(
                    issued_at <= self.now() < expires_at
                )

                self._require_policy()

                result = {
                    "status": "active",
                    "terminal_uid": terminal_uid,
                    "key_id": key_id
                }

            except (ValueError, TypeError):
                result = None

            self.conn.commit()

        except BaseException:
            self.conn.rollback()
            raise

        require(result is not None)

        return result
