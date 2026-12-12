"""Employee fingerprint deletion storage V1.

Schema only. No automatic initialization.
No scanner dispatch or production activation.
"""

import sqlite3

TABLE = "wccr_terminal_employee_delete_v1"
APPROVAL_TABLE = "wccr_terminal_maintenance_approval_v1"
BINDING_TABLE = "wccr_terminal_fingerprint_v1"

STATEMENTS = (
    """
    CREATE TABLE wccr_terminal_employee_delete_v1 (
        approval_id TEXT PRIMARY KEY NOT NULL
            REFERENCES wccr_terminal_maintenance_approval_v1(approval_id)
            ON DELETE RESTRICT,

        binding_id INTEGER NOT NULL
            REFERENCES wccr_terminal_fingerprint_v1(id)
            ON DELETE RESTRICT,

        terminal_id INTEGER NOT NULL
            REFERENCES wccr_terminals_v1(id)
            ON DELETE RESTRICT,

        user_id INTEGER NOT NULL
            REFERENCES "user"(id)
            ON DELETE RESTRICT,

        finger_slot INTEGER NOT NULL
            CHECK(finger_slot IN (1,2)),

        fingerprint_id INTEGER NOT NULL
            CHECK(fingerprint_id BETWEEN 1 AND 65534),

        binding_verified_at TEXT NOT NULL
            CHECK(length(binding_verified_at)>0),

        snapshot_request_id TEXT NOT NULL
            CHECK(length(snapshot_request_id) BETWEEN 1 AND 256),

        created_at INTEGER NOT NULL
            CHECK(created_at>0)
    )
    """,
    """
    CREATE INDEX ix_terminal_employee_delete_binding_v1
    ON wccr_terminal_employee_delete_v1(binding_id)
    """,
    """
    CREATE INDEX ix_terminal_employee_delete_user_v1
    ON wccr_terminal_employee_delete_v1(user_id,terminal_id)
    """,
    """
    CREATE TRIGGER terminal_employee_delete_insert_guard_v1
    BEFORE INSERT ON wccr_terminal_employee_delete_v1
    WHEN NOT EXISTS (
        SELECT 1
        FROM wccr_terminal_maintenance_approval_v1 a
        JOIN wccr_terminal_fingerprint_v1 f
          ON f.id=NEW.binding_id
        WHERE a.approval_id=NEW.approval_id
          AND a.terminal_id=NEW.terminal_id
          AND a.action='delete_one'
          AND a.target_id=NEW.fingerprint_id
          AND a.state='approved'
          AND a.created_at=NEW.created_at
          AND f.terminal_id=NEW.terminal_id
          AND f.user_id=NEW.user_id
          AND f.finger_slot=NEW.finger_slot
          AND f.fingerprint_id=NEW.fingerprint_id
          AND f.state='active'
          AND f.verified_at=NEW.binding_verified_at
    )
    BEGIN
        SELECT RAISE(ABORT,'Employee deletion identity mismatch');
    END
    """,
    """
    CREATE TRIGGER terminal_employee_delete_update_guard_v1
    BEFORE UPDATE ON wccr_terminal_employee_delete_v1
    BEGIN
        SELECT RAISE(ABORT,'Employee deletion identity is immutable');
    END
    """,
    """
    CREATE TRIGGER terminal_employee_delete_delete_guard_v1
    BEFORE DELETE ON wccr_terminal_employee_delete_v1
    BEGIN
        SELECT RAISE(ABORT,'Employee deletion history is permanent');
    END
    """,
)

def install_schema(db):
    if not isinstance(db, sqlite3.Connection):
        raise TypeError("SQLite connection required")

    if not db.in_transaction:
        raise RuntimeError("Active transaction required")

    if db.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
        raise RuntimeError("Foreign keys required")

    if db.execute("PRAGMA recursive_triggers").fetchone()[0] != 1:
        raise RuntimeError("Recursive triggers required")

    db.execute("SAVEPOINT employee_delete_schema_v1")

    try:
        for statement in STATEMENTS:
            db.execute(statement)

        violations = db.execute(
            "PRAGMA foreign_key_check(" + TABLE + ")"
        ).fetchall()

        if violations:
            raise RuntimeError("Employee deletion foreign key violation")

    except BaseException:
        db.execute("ROLLBACK TO employee_delete_schema_v1")
        db.execute("RELEASE employee_delete_schema_v1")
        raise

    else:
        db.execute("RELEASE employee_delete_schema_v1")
