import hashlib
import hmac
import secrets
import sqlite3
import time
import uuid

from contextlib import contextmanager
from mobile_api.device_crypto_v2 import (
    load_p256_public_key,
    verify_p256_signature,
)

TTL_SECONDS = 300
MAX_ATTEMPTS = 5

SCHEMA = (
    """
    CREATE TABLE wccr_terminal_device_keys_v1 (
        id INTEGER PRIMARY KEY,
        terminal_id INTEGER NOT NULL
            REFERENCES wccr_terminals_v1(id)
            ON DELETE RESTRICT,
        key_id TEXT NOT NULL UNIQUE,
        public_key_der BLOB NOT NULL,
        public_key_sha256 TEXT NOT NULL UNIQUE,
        status TEXT NOT NULL
            CHECK(status IN ('active','revoked')),
        created_at INTEGER NOT NULL,
        revoked_at INTEGER,
        CHECK(
            (status='active' AND revoked_at IS NULL)
            OR
            (status='revoked' AND revoked_at IS NOT NULL)
        )
    )
    """,
    """
    CREATE UNIQUE INDEX uq_wccr_terminal_active_key_v1
    ON wccr_terminal_device_keys_v1(terminal_id)
    WHERE status='active'
    """,
    """
    CREATE TABLE wccr_terminal_activation_v1 (
        activation_id TEXT PRIMARY KEY,
        terminal_id INTEGER NOT NULL
            REFERENCES wccr_terminals_v1(id)
            ON DELETE RESTRICT,
        actor_user_id INTEGER NOT NULL
            REFERENCES "user"(id)
            ON DELETE RESTRICT,
        code_hash BLOB NOT NULL
            CHECK(length(code_hash)=32),
        nonce BLOB NOT NULL UNIQUE
            CHECK(length(nonce)=32),
        issued_at INTEGER NOT NULL,
        expires_at INTEGER NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0
            CHECK(attempts BETWEEN 0 AND 5),
        state TEXT NOT NULL
            CHECK(state IN (
                'pending','consumed',
                'locked','cancelled','expired'
            )),
        CHECK(expires_at > issued_at)
    )
    """,
    """
    CREATE UNIQUE INDEX uq_wccr_terminal_pending_activation_v1
    ON wccr_terminal_activation_v1(terminal_id)
    WHERE state='pending'
    """,
    """
    CREATE TRIGGER wccr_terminal_key_identity_v1
    BEFORE UPDATE OF terminal_id,key_id,
        public_key_der,public_key_sha256,created_at
    ON wccr_terminal_device_keys_v1
    BEGIN
        SELECT RAISE(ABORT,'Immutable terminal key');
    END
    """,
    """
    CREATE TRIGGER wccr_terminal_key_delete_v1
    BEFORE DELETE ON wccr_terminal_device_keys_v1
    BEGIN
        SELECT RAISE(ABORT,'Terminal key must be revoked');
    END
    """,
    """
    CREATE TRIGGER wccr_terminal_key_state_v1
    BEFORE UPDATE OF status
    ON wccr_terminal_device_keys_v1
    WHEN OLD.status='revoked'
         AND NEW.status!='revoked'
    BEGIN
        SELECT RAISE(ABORT,'Revoked key cannot reactivate');
    END
    """,
)

class ActivationRejected(ValueError):
    pass


def install_isolated_schema(conn):

    if conn.in_transaction:
        raise RuntimeError("Unexpected transaction")

    if conn.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0] != 1:
        raise RuntimeError("Foreign keys required")

    conn.execute("BEGIN IMMEDIATE")

    try:
        for statement in SCHEMA:
            conn.execute(statement)

        conn.commit()

    except BaseException:
        conn.rollback()
        raise


def positive_id(value):

    if type(value) is not int or value <= 0:
        raise ActivationRejected("Invalid identity")

    return value


def canonical_uuid(value):

    if type(value) is not str:
        raise ActivationRejected("Invalid activation ID")

    try:
        parsed = uuid.UUID(value)
    except ValueError:
        raise ActivationRejected("Invalid activation ID")

    if parsed.version != 4 or str(parsed) != value:
        raise ActivationRejected("Invalid activation ID")

    return value


def valid_code(code):

    return (
        type(code) is str
        and len(code) == 8
        and code.isascii()
        and code.isdigit()
    )


def activation_message(
    activation_id,
    terminal_uid,
    scanner_uid,
    nonce,
    public_key_der
):

    canonical_uuid(activation_id)

    if type(nonce) is not bytes or len(nonce) != 32:
        raise ActivationRejected("Invalid nonce")

    load_p256_public_key(public_key_der)

    for value in (terminal_uid, scanner_uid):

        if (
            type(value) is not str
            or not 1 <= len(value) <= 128
            or not value.isascii()
            or any(
                ord(c) < 33 or ord(c) > 126
                for c in value
            )
        ):
            raise ActivationRejected(
                "Invalid terminal identity"
            )

    return "\n".join((
        "WCCR-TERMINAL-ACTIVATION-V1",
        activation_id,
        terminal_uid,
        scanner_uid,
        nonce.hex(),
        hashlib.sha256(public_key_der).hexdigest(),
    )).encode("ascii")


class TerminalActivationService:

    def __init__(
        self,
        conn,
        *,
        server_secret,
        authorize,
        verify_device_trust,
        clock=None
    ):

        if not isinstance(conn, sqlite3.Connection):
            raise TypeError("SQLite connection required")

        if (
            type(server_secret) is not bytes
            or len(server_secret) < 32
        ):
            raise ValueError("Server secret required")

        if not callable(authorize):
            raise TypeError("Authorization required")

        if not callable(verify_device_trust):
            raise TypeError("Device trust verifier required")

        self.conn = conn
        self.secret = server_secret
        self.authorize = authorize
        self.verify_device_trust = verify_device_trust
        self.clock = clock or time.time

    @contextmanager
    def transaction(self):

        if self.conn.in_transaction:
            raise RuntimeError("Nested transaction forbidden")

        for pragma in (
            "foreign_keys",
            "recursive_triggers"
        ):

            if self.conn.execute(
                "PRAGMA " + pragma
            ).fetchone()[0] != 1:
                raise RuntimeError(pragma + " required")

        self.conn.execute("BEGIN IMMEDIATE")

        try:
            yield
            self.conn.commit()

        except BaseException:
            self.conn.rollback()
            raise

    def now(self):

        value = int(self.clock())

        if value <= 0:
            raise RuntimeError("Invalid server clock")

        return value

    def code_hash(self, activation_id, code):

        return hmac.new(
            self.secret,
            (
                "WCCR:TERMINAL:CODE:V1:"
                + activation_id + ":" + code
            ).encode("ascii"),
            hashlib.sha256
        ).digest()

    def terminal(self, terminal_id):

        row = self.conn.execute(
            """
            SELECT terminal_uid,scanner_uid,enabled
            FROM wccr_terminals_v1
            WHERE id=?
            """,
            (positive_id(terminal_id),)
        ).fetchone()

        if row is None:
            raise ActivationRejected(
                "Terminal unavailable"
            )

        return row

    def permission(self, actor_id, terminal_id):

        positive_id(actor_id)

        if self.authorize(
            actor_id,
            "terminal_manage",
            terminal_id,
            None
        ) is not True:

            raise PermissionError(
                "Activation not authorized"
            )

    def audit(
        self,
        terminal_id,
        actor_id,
        action,
        reason
    ):

        self.conn.execute(
            """
            INSERT INTO wccr_terminal_audit_v1
            (terminal_id,actor_user_id,action,reason)
            VALUES (?,?,?,?)
            """,
            (
                terminal_id,
                actor_id,
                action,
                reason
            )
        )

    def issue(self, actor_id, terminal_id):

        with self.transaction():

            self.permission(actor_id, terminal_id)

            terminal_uid, scanner_uid, enabled = (
                self.terminal(terminal_id)
            )

            active = self.conn.execute(
                """
                SELECT 1
                FROM wccr_terminal_device_keys_v1
                WHERE terminal_id=?
                  AND status='active'
                """,
                (terminal_id,)
            ).fetchone()

            if enabled or active:
                raise ActivationRejected(
                    "Existing device must be managed first"
                )

            now = self.now()

            pending = self.conn.execute(
                """
                SELECT activation_id,expires_at
                FROM wccr_terminal_activation_v1
                WHERE terminal_id=?
                  AND state='pending'
                """,
                (terminal_id,)
            ).fetchone()

            if pending:

                if pending[1] > now:
                    raise ActivationRejected(
                        "Activation already pending"
                    )

                self.conn.execute(
                    """
                    UPDATE wccr_terminal_activation_v1
                    SET state='expired'
                    WHERE activation_id=?
                    """,
                    (pending[0],)
                )

            activation_id = str(uuid.uuid4())

            code = (
                f"{secrets.randbelow(100000000):08d}"
            )

            nonce = secrets.token_bytes(32)

            self.conn.execute(
                """
                INSERT INTO wccr_terminal_activation_v1
                (
                    activation_id,
                    terminal_id,
                    actor_user_id,
                    code_hash,
                    nonce,
                    issued_at,
                    expires_at,
                    state
                )
                VALUES (?,?,?,?,?,?,?,'pending')
                """,
                (
                    activation_id,
                    terminal_id,
                    actor_id,
                    self.code_hash(
                        activation_id,code
                    ),
                    nonce,
                    now,
                    now + TTL_SECONDS
                )
            )

            self.audit(
                terminal_id,
                actor_id,
                "terminal_activation_issued",
                "One-time activation issued"
            )

            return {
                "activation_id": activation_id,
                "code": code,
                "terminal_uid": terminal_uid,
                "scanner_uid": scanner_uid,
                "nonce": nonce,
                "expires_at": now + TTL_SECONDS
            }

    def cancel(self, actor_id, terminal_id):

        with self.transaction():

            self.permission(actor_id, terminal_id)

            self.terminal(terminal_id)

            updated = self.conn.execute(
                """
                UPDATE wccr_terminal_activation_v1
                SET state='cancelled'
                WHERE terminal_id=?
                  AND state='pending'
                """,
                (terminal_id,)
            )

            if updated.rowcount == 0:
                return False

            self.audit(
                terminal_id,
                actor_id,
                "terminal_activation_cancelled",
                "Pending activation cancelled"
            )

            return True

    def complete(
        self,
        *,
        activation_id,
        code,
        terminal_uid,
        scanner_uid,
        public_key_der,
        signature_der,
        trust_evidence
    ):

        canonical_uuid(activation_id)

        if not valid_code(code):
            raise ActivationRejected(
                "Invalid activation code"
            )

        if (
            type(public_key_der) is not bytes
            or not 1 <= len(public_key_der) <= 512
            or type(signature_der) is not bytes
            or not 1 <= len(signature_der) <= 256
        ):
            raise ActivationRejected(
                "Invalid proof format"
            )

        rejection = None
        result = None

        with self.transaction():

            row = self.conn.execute(
                """
                SELECT terminal_id,
                       actor_user_id,
                       code_hash,
                       nonce,
                       expires_at,
                       attempts,
                       state
                FROM wccr_terminal_activation_v1
                WHERE activation_id=?
                """,
                (activation_id,)
            ).fetchone()

            if row is None:
                raise ActivationRejected(
                    "Activation unavailable"
                )

            (
                terminal_id,
                actor_id,
                expected_hash,
                nonce,
                expires_at,
                attempts,
                state
            ) = row

            if state != "pending":
                raise ActivationRejected(
                    "Activation unavailable"
                )

            now = self.now()

            if now >= expires_at:

                self.conn.execute(
                    """
                    UPDATE wccr_terminal_activation_v1
                    SET state='expired'
                    WHERE activation_id=?
                    """,
                    (activation_id,)
                )

                rejection = "Activation expired"

            elif not hmac.compare_digest(
                expected_hash,
                self.code_hash(activation_id,code)
            ):

                attempts += 1

                next_state = (
                    "locked"
                    if attempts >= MAX_ATTEMPTS
                    else "pending"
                )

                self.conn.execute(
                    """
                    UPDATE wccr_terminal_activation_v1
                    SET attempts=?,state=?
                    WHERE activation_id=?
                    """,
                    (
                        attempts,
                        next_state,
                        activation_id
                    )
                )

                rejection = "Activation rejected"

            else:

                self.permission(
                    actor_id,
                    terminal_id
                )

                (
                    expected_uid,
                    expected_scanner,
                    enabled
                ) = self.terminal(terminal_id)

                if (
                    enabled
                    or terminal_uid != expected_uid
                    or scanner_uid != expected_scanner
                ):
                    raise ActivationRejected(
                        "Terminal identity mismatch"
                    )

                try:

                    message = activation_message(
                        activation_id,
                        terminal_uid,
                        scanner_uid,
                        nonce,
                        public_key_der
                    )

                    verified = verify_p256_signature(
                        public_key_der,
                        message,
                        signature_der
                    )

                except Exception as exc:

                    raise ActivationRejected(
                        "Invalid device proof"
                    ) from exc

                if verified is not True:
                    raise ActivationRejected(
                        "Invalid device signature"
                    )

                if self.verify_device_trust(
                    terminal_id=terminal_id,
                    public_key_der=public_key_der,
                    nonce=nonce,
                    evidence=trust_evidence
                ) is not True:

                    raise ActivationRejected(
                        "Device trust not verified"
                    )

                now = self.now()

                if now >= expires_at:
                    raise ActivationRejected(
                        "Activation expired"
                    )

                key_id = str(uuid.uuid4())

                self.conn.execute(
                    """
                    INSERT INTO
                        wccr_terminal_device_keys_v1
                    (
                        terminal_id,
                        key_id,
                        public_key_der,
                        public_key_sha256,
                        status,
                        created_at
                    )
                    VALUES (?,?,?,?,'active',?)
                    """,
                    (
                        terminal_id,
                        key_id,
                        public_key_der,
                        hashlib.sha256(
                            public_key_der
                        ).hexdigest(),
                        now
                    )
                )

                updated = self.conn.execute(
                    """
                    UPDATE wccr_terminal_activation_v1
                    SET state='consumed'
                    WHERE activation_id=?
                      AND state='pending'
                    """,
                    (activation_id,)
                )

                if updated.rowcount != 1:
                    raise ActivationRejected(
                        "Activation already consumed"
                    )

                updated = self.conn.execute(
                    """
                    UPDATE wccr_terminals_v1
                    SET enabled=1
                    WHERE id=? AND enabled=0
                    """,
                    (terminal_id,)
                )

                if updated.rowcount != 1:
                    raise ActivationRejected(
                        "Terminal unavailable"
                    )

                self.audit(
                    terminal_id,
                    actor_id,
                    "terminal_activated",
                    "Device key verified"
                )

                result = {
                    "terminal_id": terminal_id,
                    "terminal_uid": terminal_uid,
                    "key_id": key_id,
                    "status": "active"
                }

        if rejection is not None:
            raise ActivationRejected(rejection)

        return result