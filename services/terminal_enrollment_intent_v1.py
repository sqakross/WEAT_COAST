import sqlite3
import secrets
from datetime import datetime, timezone

TABLE = "wccr_terminal_enrollment_intent_v1"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def require_transaction(db):
    if not isinstance(db, sqlite3.Connection):
        raise TypeError("SQLite connection required")
    if not db.in_transaction:
        raise RuntimeError("Active transaction required")
    if db.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
        raise RuntimeError("Foreign keys required")


def install_schema(db):
    require_transaction(db)

    db.execute("""
        CREATE TABLE wccr_terminal_enrollment_intent_v1 (
            id INTEGER PRIMARY KEY,
            terminal_id INTEGER NOT NULL
                REFERENCES wccr_terminals_v1(id),
            user_id INTEGER NOT NULL
                REFERENCES "user"(id),
            actor_id INTEGER NOT NULL
                REFERENCES "user"(id),
            finger_slot INTEGER NOT NULL
                CHECK(finger_slot IN (1,2)),
            reason TEXT NOT NULL
                CHECK(length(reason) BETWEEN 1 AND 500),
            state TEXT NOT NULL DEFAULT 'queued'
                CHECK(state IN (
                    'queued',
                    'reserved',
                    'completed',
                    'recovery_required',
                    'cancelled'
                )),
            binding_id INTEGER UNIQUE
                REFERENCES wccr_terminal_fingerprint_v1(id),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            CHECK(
                (state IN ('queued','cancelled')
                    AND binding_id IS NULL)
                OR
                (state IN (
                    'reserved',
                    'completed',
                    'recovery_required'
                ) AND binding_id IS NOT NULL)
            )
        )
    """)

    db.execute("""
        CREATE UNIQUE INDEX
            uq_terminal_enrollment_open_intent_v1
        ON wccr_terminal_enrollment_intent_v1(terminal_id)
        WHERE state IN (
            'queued','reserved','recovery_required'
        )
    """)

    db.execute("""
        CREATE TRIGGER terminal_intent_no_delete_v1
        BEFORE DELETE
        ON wccr_terminal_enrollment_intent_v1
        BEGIN
            SELECT RAISE(ABORT,'Intent deletion forbidden');
        END
    """)

    db.execute("""
        CREATE TRIGGER terminal_intent_insert_guard_v1
        BEFORE INSERT
        ON wccr_terminal_enrollment_intent_v1
        WHEN NEW.state <> 'queued'
          OR NEW.binding_id IS NOT NULL
        BEGIN
            SELECT RAISE(ABORT,'Invalid initial state');
        END
    """)

    db.execute("""
        CREATE TRIGGER terminal_intent_identity_guard_v1
        BEFORE UPDATE
        ON wccr_terminal_enrollment_intent_v1
        WHEN NEW.id IS NOT OLD.id
          OR NEW.terminal_id IS NOT OLD.terminal_id
          OR NEW.user_id IS NOT OLD.user_id
          OR NEW.actor_id IS NOT OLD.actor_id
          OR NEW.finger_slot IS NOT OLD.finger_slot
          OR NEW.reason IS NOT OLD.reason
          OR NEW.created_at IS NOT OLD.created_at
          OR (
              OLD.binding_id IS NOT NULL
              AND NEW.binding_id IS NOT OLD.binding_id
          )
        BEGIN
            SELECT RAISE(ABORT,'Immutable intent identity');
        END
    """)

    db.execute("""
        CREATE TRIGGER terminal_intent_state_guard_v1
        BEFORE UPDATE
        ON wccr_terminal_enrollment_intent_v1
        WHEN NOT (
            (OLD.state='queued'
                AND NEW.state IN ('reserved','cancelled'))
            OR
            (OLD.state='reserved'
                AND NEW.state IN (
                    'completed','recovery_required'
                ))
        )
        BEGIN
            SELECT RAISE(ABORT,'Invalid intent transition');
        END
    """)

    db.execute("""
        CREATE TRIGGER terminal_intent_binding_guard_v1
        BEFORE UPDATE
        ON wccr_terminal_enrollment_intent_v1
        WHEN NEW.binding_id IS NOT NULL
          AND NOT EXISTS (
              SELECT 1
              FROM wccr_terminal_fingerprint_v1 f
              WHERE f.id=NEW.binding_id
                AND f.terminal_id=NEW.terminal_id
                AND f.user_id=NEW.user_id
                AND f.created_by=NEW.actor_id
                AND f.finger_slot=NEW.finger_slot
                AND (
                    (NEW.state='reserved'
                        AND f.state='pending')
                    OR
                    (NEW.state='completed'
                        AND f.state='active')
                    OR
                    (NEW.state='recovery_required'
                        AND f.state='recovery_required')
                )
          )
        BEGIN
            SELECT RAISE(ABORT,'Binding mismatch');
        END
    """)


class EnrollmentIntentService:

    def __init__(self, connection, authorize):
        if not isinstance(connection, sqlite3.Connection):
            raise TypeError("SQLite connection required")
        if not callable(authorize):
            raise TypeError("Authorization required")
        self.db = connection
        self.authorize = authorize

    @staticmethod
    def require_id(value):
        if type(value) is not int or value <= 0:
            raise ValueError("Invalid identifier")

    def create(self, actor, terminal_id, user_id, slot, reason):
        require_transaction(self.db)

        for value in (actor, terminal_id, user_id):
            self.require_id(value)

        if type(slot) is not int or slot not in (1, 2):
            raise ValueError("Invalid finger slot")

        if not isinstance(reason, str):
            raise ValueError("Reason required")

        reason = reason.strip()

        if not 1 <= len(reason) <= 500:
            raise ValueError("Invalid reason")

        if self.authorize(
            actor, "enroll", terminal_id, user_id
        ) is not True:
            raise PermissionError("Enrollment denied")

        savepoint = "intent_" + secrets.token_hex(8)
        self.db.execute("SAVEPOINT " + savepoint)

        try:
            terminal = self.db.execute(
                """
                SELECT enabled
                FROM wccr_terminals_v1
                WHERE id=?
                """,
                (terminal_id,)
            ).fetchone()

            if terminal is None or terminal[0] != 1:
                raise PermissionError("Terminal unavailable")

            unfinished = self.db.execute(
                """
                SELECT id
                FROM wccr_terminal_fingerprint_v1
                WHERE terminal_id=?
                  AND state IN (
                      'pending','recovery_required'
                  )
                LIMIT 1
                """,
                (terminal_id,)
            ).fetchone()

            if unfinished is not None:
                raise ValueError("Unfinished enrollment")

            occupied_slot = self.db.execute(
                """
                SELECT id
                FROM wccr_terminal_fingerprint_v1
                WHERE terminal_id=?
                  AND user_id=?
                  AND finger_slot=?
                  AND state='active'
                LIMIT 1
                """,
                (terminal_id, user_id, slot)
            ).fetchone()

            if occupied_slot is not None:
                raise ValueError("Fingerprint slot occupied")

            now = utc_now()

            cursor = self.db.execute(
                """
                INSERT INTO
                    wccr_terminal_enrollment_intent_v1
                (
                    terminal_id,user_id,actor_id,
                    finger_slot,reason,state,
                    created_at,updated_at
                )
                VALUES (?,?,?,?,?,'queued',?,?)
                """,
                (
                    terminal_id,user_id,actor,
                    slot,reason,now,now
                )
            )

            result = {
                "intent_id": cursor.lastrowid,
                "terminal_id": terminal_id,
                "user_id": user_id,
                "actor_id": actor,
                "finger_slot": slot,
                "state": "queued"
            }

            self.db.execute("RELEASE " + savepoint)
            return result

        except BaseException:
            self.db.execute("ROLLBACK TO " + savepoint)
            self.db.execute("RELEASE " + savepoint)
            raise

    def queued_for_terminal(self, terminal_id):
        require_transaction(self.db)
        self.require_id(terminal_id)

        cursor = self.db.execute(
            """
            SELECT id,terminal_id,user_id,actor_id,
                   finger_slot,reason,state
            FROM wccr_terminal_enrollment_intent_v1
            WHERE terminal_id=? AND state='queued'
            """,
            (terminal_id,)
        )

        row = cursor.fetchone()

        if row is None:
            return None

        result = dict(zip(
            (
                "intent_id","terminal_id","user_id",
                "actor_id","finger_slot","reason","state"
            ),
            row
        ))

        if self.authorize(
            result["actor_id"],
            "enroll",
            result["terminal_id"],
            result["user_id"]
        ) is not True:
            raise PermissionError("Enrollment denied")

        return result