"""WCCR durable enrollment session binding.

Internal service. All context and scanner inventory must
originate from authenticated, verified request processing.

Schema installation is an explicit migration operation.
Never call schema installation from an HTTP handler.
"""

import sqlite3
import secrets
import hmac
import time

from services.terminal_enrollment_allocator_v1 import (
    SafeEnrollmentTransactionAdapter,
)

from services.terminal_enrollment_operations_v1 import (
    EnrollmentOperations,
)


TABLE = "wccr_terminal_enrollment_binding_v1"
TTL = 300


SCHEMA = (
    """
    CREATE TABLE wccr_terminal_enrollment_binding_v1 (
        binding_id INTEGER PRIMARY KEY,
        terminal_id INTEGER NOT NULL,
        user_id INTEGER NOT NULL,
        actor_id INTEGER NOT NULL,
        fingerprint_id INTEGER NOT NULL
            CHECK(fingerprint_id BETWEEN 1 AND 65534),
        finger_slot INTEGER NOT NULL
            CHECK(finger_slot IN (1,2)),
        key_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        scanner_uid TEXT NOT NULL,
        nonce TEXT NOT NULL UNIQUE
            CHECK(length(nonce)=64),
        created_at INTEGER NOT NULL,
        expires_at INTEGER NOT NULL,
        CHECK(expires_at > created_at),
        CHECK(expires_at <= created_at + 300),
        FOREIGN KEY(binding_id)
            REFERENCES wccr_terminal_fingerprint_v1(id),
        FOREIGN KEY(terminal_id)
            REFERENCES wccr_terminals_v1(id),
        FOREIGN KEY(user_id)
            REFERENCES "user"(id),
        FOREIGN KEY(actor_id)
            REFERENCES "user"(id)
    )
    """,
    """
    CREATE TRIGGER wccr_enrollment_binding_immutable_v1
    BEFORE UPDATE ON wccr_terminal_enrollment_binding_v1
    BEGIN
        SELECT RAISE(ABORT, 'Enrollment binding immutable');
    END
    """,
    """
    CREATE TRIGGER wccr_enrollment_binding_no_delete_v1
    BEFORE DELETE ON wccr_terminal_enrollment_binding_v1
    BEGIN
        SELECT RAISE(ABORT, 'Enrollment binding retained');
    END
    """,
    """
    CREATE TRIGGER wccr_enrollment_binding_match_v1
    BEFORE INSERT ON wccr_terminal_enrollment_binding_v1
    WHEN NOT EXISTS (
        SELECT 1
        FROM wccr_terminal_fingerprint_v1 AS f
        WHERE f.id = NEW.binding_id
          AND f.terminal_id = NEW.terminal_id
          AND f.user_id = NEW.user_id
          AND f.created_by = NEW.actor_id
          AND f.fingerprint_id = NEW.fingerprint_id
          AND f.finger_slot = NEW.finger_slot
          AND f.state = 'pending'
    )
    BEGIN
        SELECT RAISE(ABORT, 'Enrollment binding mismatch');
    END
    """
)


class BindingRejected(ValueError):
    pass


def require(condition, message):

    if not condition:
        raise BindingRejected(message)


def require_transaction(db):

    require(
        isinstance(db, sqlite3.Connection),
        "SQLite connection required"
    )

    require(
        db.in_transaction,
        "Active transaction required"
    )

    require(
        db.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] == 1,
        "Foreign keys required"
    )


def install_schema(db):

    require_transaction(db)

    db.execute("SAVEPOINT wccr_binding_schema")

    try:

        for statement in SCHEMA:
            db.execute(statement)

    except BaseException:

        db.execute(
            "ROLLBACK TO wccr_binding_schema"
        )

        db.execute(
            "RELEASE wccr_binding_schema"
        )

        raise

    else:

        db.execute(
            "RELEASE wccr_binding_schema"
        )


class EnrollmentRuntimeBinding:

    def __init__(
        self,
        connection,
        authorize,
        validate_evidence,
        *,
        clock=None
    ):

        require(callable(authorize), "Authorization required")

        require(
            callable(validate_evidence),
            "Evidence verifier required"
        )

        self.db = connection
        self.authorize = authorize
        self.validate_evidence = validate_evidence
        self.clock = time.time if clock is None else clock

        self.ops = EnrollmentOperations(
            connection,
            authorize,
            validate_evidence,
            clock=self.clock
        )

    def _session(self, context):

        require_transaction(self.db)

        require(
            type(context) is dict,
            "Verified session context required"
        )

        for key in (
            "session_id",
            "key_id",
            "scanner_uid"
        ):

            require(
                type(context.get(key)) is str
                and bool(context[key]),
                "Invalid session identity"
            )

        terminal_id = context.get("terminal_id")

        require(
            type(terminal_id) is int
            and terminal_id > 0,
            "Invalid terminal identity"
        )

        row = self.db.execute(
            """
            SELECT
                s.terminal_id,
                s.key_id,
                s.scanner_uid,
                s.issued_at,
                s.expires_at,
                s.revoked_at,
                t.enabled,
                t.scanner_uid
            FROM wccr_terminal_sessions_v1 AS s
            JOIN wccr_terminals_v1 AS t
                ON t.id = s.terminal_id
            WHERE s.session_id = ?
            """,
            (context["session_id"],)
        ).fetchone()

        require(row is not None, "Unknown session")

        now = int(self.clock())

        require(
            row[0] == terminal_id
            and row[1] == context["key_id"]
            and row[2] == context["scanner_uid"]
            and row[7] == context["scanner_uid"]
            and row[5] is None
            and row[6] == 1
            and row[3] <= now < row[4],
            "Session unavailable"
        )

        return now, row[4]

    def reserve(
        self,
        actor,
        user_id,
        slot,
        reason,
        context,
        physical_inventory
    ):

        now, session_expires = self._session(context)

        terminal_id = context["terminal_id"]

        adapter = SafeEnrollmentTransactionAdapter(
            self.db,
            self.authorize,
            self.validate_evidence,
            terminal_id=terminal_id,
            physical_inventory=physical_inventory
        )

        with adapter.transaction():

            adapter.require_permission(
                actor, "enroll", terminal_id, user_id
            )

            existing = self.db.execute(
                """
                SELECT 1
                FROM wccr_terminal_fingerprint_v1
                WHERE terminal_id=?
                  AND state IN (
                      'pending',
                      'recovery_required'
                  )
                LIMIT 1
                """,
                (terminal_id,)
            ).fetchone()

            require(
                existing is None,
                "Existing enrollment requires resolution"
            )

            # Existing reserve() retains its own
            # employee policy and replacement checks.

            binding = adapter.reserve(
                actor,
                terminal_id,
                user_id,
                slot,
                reason
            )

            require(
                binding["state"] == "pending",
                "Invalid reservation state"
            )

            binding_id = binding["id"]

            record = self.ops._record(
                terminal_id,
                binding_id
            )

            now, session_expires = self._session(
                context
            )

            created = record["created_at"]

            require(
                type(created) is int
                and 0 < created <= now,
                "Invalid reservation timestamp"
            )

            expires = min(
                created + TTL,
                session_expires
            )

            require(
                expires > now,
                "Insufficient session lifetime"
            )

            nonce = secrets.token_hex(32)

            self.db.execute(
                """
                INSERT INTO
                    wccr_terminal_enrollment_binding_v1 (
                        binding_id,
                        terminal_id,
                        user_id,
                        actor_id,
                        fingerprint_id,
                        finger_slot,
                        key_id,
                        session_id,
                        scanner_uid,
                        nonce,
                        created_at,
                        expires_at
                    )
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    binding_id,
                    terminal_id,
                    user_id,
                    actor,
                    record["fingerprint_id"],
                    slot,
                    context["key_id"],
                    context["session_id"],
                    context["scanner_uid"],
                    nonce,
                    created,
                    expires
                )
            )

            return self.get(
                context,
                binding_id,
                nonce
            )

    def get(
        self,
        context,
        binding_id,
        nonce
    ):

        now, _ = self._session(context)

        require(
            type(binding_id) is int
            and binding_id > 0,
            "Invalid enrollment identity"
        )

        require(
            type(nonce) is str
            and len(nonce) == 64
            and nonce.isascii(),
            "Invalid enrollment nonce"
        )

        row = self.db.execute(
            """
            SELECT
                terminal_id,
                user_id,
                actor_id,
                fingerprint_id,
                finger_slot,
                key_id,
                session_id,
                scanner_uid,
                nonce,
                created_at,
                expires_at
            FROM wccr_terminal_enrollment_binding_v1
            WHERE binding_id=?
            """,
            (binding_id,)
        ).fetchone()

        require(
            row is not None,
            "Enrollment binding unavailable"
        )

        require(
            row[0] == context["terminal_id"]
            and row[5] == context["key_id"]
            and row[6] == context["session_id"]
            and row[7] == context["scanner_uid"]
            and hmac.compare_digest(row[8], nonce)
            and row[9] <= now < row[10],
            "Enrollment binding rejected"
        )

        record = self.ops._record(
            row[0],
            binding_id
        )

        require(
            record["state"] == "pending"
            and record["user_id"] == row[1]
            and record["actor"] == row[2]
            and record["fingerprint_id"] == row[3]
            and record["finger_slot"] == row[4],
            "Enrollment reservation mismatch"
        )

        job = self.ops.get(row[0])

        require(
            job is not None
            and job["binding_id"] == binding_id,
            "Enrollment permission unavailable"
        )

        return {
            "binding_id": binding_id,
            "terminal_id": row[0],
            "user_id": row[1],
            "employee_name": job["employee_name"],
            "fingerprint_id": row[3],
            "finger_slot": row[4],
            "nonce": row[8],
            "expires_at": row[10],
            "state": "pending"
        }

    def confirm(
        self,
        context,
        binding_id,
        nonce,
        fingerprint_id,
        evidence
    ):

        with self.ops.transactions.transaction():

            job = self.get(
                context,
                binding_id,
                nonce
            )

            require(
                type(fingerprint_id) is int
                and fingerprint_id
                    == job["fingerprint_id"],
                "Fingerprint identity mismatch"
            )

            return self.ops.confirm(
                job["terminal_id"],
                binding_id,
                fingerprint_id,
                evidence
            )
