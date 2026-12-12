"""Atomic authenticated terminal recovery admission.

Requires installed recovery and request replay schemas.
Never activates a terminal or creates employee sessions.
"""

import secrets
import time
import uuid
import sqlite3

from services.terminal_recovery_proof_v1 import (
    verify_request_proof
)

from services.terminal_activation_recovery_v1 import (
    RecoveryRejected
)

from services.terminal_device_trust_v1 import (
    production_policy,
    TerminalTrustPolicy
)

RECOVERY_TTL_SECONDS = 60

REQUEST_SCHEMA = """
CREATE TABLE wccr_terminal_recovery_requests_v1 (
    request_id TEXT PRIMARY KEY NOT NULL,
    key_id TEXT NOT NULL
        REFERENCES wccr_terminal_device_keys_v1(key_id),
    issued_at INTEGER NOT NULL,
    accepted_at INTEGER NOT NULL,
    CHECK(length(request_id)=36),
    CHECK(issued_at>0),
    CHECK(accepted_at>0)
)
"""

CLOCK_SCHEMA = """
CREATE TABLE wccr_terminal_recovery_clock_v1 (
    id INTEGER PRIMARY KEY CHECK(id=1),
    last_seen INTEGER NOT NULL CHECK(last_seen>=0)
)
"""

REQUEST_IMMUTABLE_TRIGGER = """
CREATE TRIGGER wccr_recovery_request_immutable_v1
BEFORE UPDATE ON wccr_terminal_recovery_requests_v1
BEGIN
    SELECT RAISE(ABORT, 'Immutable recovery request');
END
"""

REQUEST_DELETE_TRIGGER = """
CREATE TRIGGER wccr_recovery_request_delete_v1
BEFORE DELETE ON wccr_terminal_recovery_requests_v1
BEGIN
    SELECT RAISE(ABORT, 'Recovery request deletion prohibited');
END
"""

CLOCK_GUARD_TRIGGER = """
CREATE TRIGGER wccr_recovery_clock_guard_v1
BEFORE UPDATE ON wccr_terminal_recovery_clock_v1
WHEN NEW.id != OLD.id OR NEW.last_seen < OLD.last_seen
BEGIN
    SELECT RAISE(ABORT, 'Recovery clock rollback');
END
"""

CLOCK_DELETE_TRIGGER = """
CREATE TRIGGER wccr_recovery_clock_delete_v1
BEFORE DELETE ON wccr_terminal_recovery_clock_v1
BEGIN
    SELECT RAISE(ABORT, 'Recovery clock deletion prohibited');
END
"""


def require(condition):

    if not condition:
        raise RecoveryRejected("Recovery unavailable")


def require_policy():

    policy = production_policy()

    require(
        type(policy) is TerminalTrustPolicy
        and policy.enabled is True
    )


def install_isolated_schema(conn):

    require(not conn.in_transaction)

    conn.execute("BEGIN IMMEDIATE")

    try:

        for statement in (
            REQUEST_SCHEMA,
            CLOCK_SCHEMA,
            REQUEST_IMMUTABLE_TRIGGER,
            REQUEST_DELETE_TRIGGER,
            CLOCK_GUARD_TRIGGER,
            CLOCK_DELETE_TRIGGER
        ):
            conn.execute(statement)

        conn.execute("""
            INSERT INTO wccr_terminal_recovery_clock_v1
            (id,last_seen) VALUES (1,0)
        """)

        conn.commit()

    except BaseException:

        conn.rollback()
        raise


class TerminalRecoveryAdmission:

    def __init__(self, conn, *, clock=None):

        self.conn = conn
        self.clock = clock or time.time

    def now(self):

        value = int(self.clock())

        require(
            0 < value < 9223372036854775700
        )

        return value

    def challenge(
        self,
        *,
        terminal_uid,
        scanner_uid,
        key_sha256,
        request_id,
        issued_at,
        signature_der
    ):

        require_policy()

        conn = self.conn

        require(not conn.in_transaction)

        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA recursive_triggers=ON")

        require(
            conn.execute(
                "PRAGMA foreign_keys"
            ).fetchone()[0] == 1
        )

        conn.execute("BEGIN IMMEDIATE")

        try:

            now = self.now()

            row = conn.execute("""
                SELECT last_seen
                FROM wccr_terminal_recovery_clock_v1
                WHERE id=1
            """).fetchone()

            require(
                row is not None
                and now >= row[0]
            )

            proof = verify_request_proof(
                conn,
                terminal_uid=terminal_uid,
                scanner_uid=scanner_uid,
                key_sha256=key_sha256,
                request_id=request_id,
                issued_at=issued_at,
                signature_der=signature_der,
                clock=self.clock
            )

            now = self.now()

            require(
                now >= row[0]
                and issued_at - 5 <= now
                and now <= proof["expires_at"]
            )

            require(
                conn.execute("""
                    SELECT 1
                    FROM wccr_terminal_recovery_requests_v1
                    WHERE request_id=?
                """, (request_id,)).fetchone() is None
            )

            terminal = conn.execute("""
                SELECT t.id,k.key_id
                FROM wccr_terminals_v1 AS t
                JOIN wccr_terminal_device_keys_v1 AS k
                  ON k.terminal_id=t.id
                WHERE t.terminal_uid=?
                  AND t.scanner_uid=?
                  AND t.enabled=1
                  AND k.public_key_sha256=?
                  AND k.key_id=?
                  AND k.status='active'
                  AND k.revoked_at IS NULL
            """, (
                terminal_uid,
                scanner_uid,
                key_sha256,
                proof["key_id"]
            )).fetchall()

            require(len(terminal) == 1)

            terminal_id,key_id = terminal[0]

            conn.execute("""
                DELETE FROM wccr_terminal_recovery_v1
                WHERE expires_at<=?
            """, (now,))

            require(
                conn.execute("""
                    SELECT 1
                    FROM wccr_terminal_recovery_v1
                    WHERE terminal_id=?
                      AND consumed_at IS NULL
                      AND expires_at>?
                """, (
                    terminal_id,
                    now
                )).fetchone() is None
            )

            recovery_id = str(uuid.uuid4())
            nonce = secrets.token_bytes(32)
            expires_at = now + RECOVERY_TTL_SECONDS

            conn.execute("""
                INSERT INTO wccr_terminal_recovery_requests_v1
                (request_id,key_id,issued_at,accepted_at)
                VALUES (?,?,?,?)
            """, (
                request_id,
                key_id,
                issued_at,
                now
            ))

            conn.execute("""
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
                    expires_at,
                    consumed_at
                )
                VALUES (?,?,?,?,?,?,?,?,?,NULL)
            """, (
                recovery_id,
                terminal_id,
                key_id,
                terminal_uid,
                scanner_uid,
                key_sha256,
                nonce,
                now,
                expires_at
            ))

            final_now = self.now()

            require(
                final_now >= now
                and final_now <= proof["expires_at"]
                and final_now < expires_at
            )

            conn.execute("""
                UPDATE wccr_terminal_recovery_clock_v1
                SET last_seen=?
                WHERE id=1
            """, (final_now,))

            require_policy()

            conn.commit()

            return {
                "recovery_id": recovery_id,
                "terminal_uid": terminal_uid,
                "scanner_uid": scanner_uid,
                "key_sha256": key_sha256,
                "nonce_hex": nonce.hex(),
                "expires_at": expires_at
            }

        except BaseException:

            conn.rollback()
            raise
