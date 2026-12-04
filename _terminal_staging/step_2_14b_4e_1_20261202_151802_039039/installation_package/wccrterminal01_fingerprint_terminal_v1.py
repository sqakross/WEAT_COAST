"""WCCR Fingerprint Terminal schema V1."""

from alembic import op
from collections import Counter

revision = 'wccrterminal01'
down_revision = 'f26b1104mob3'
branch_labels = None
depends_on = None

SCHEMA = ('\n    CREATE TABLE wccr_terminals_v1 (\n        id INTEGER PRIMARY KEY,\n        terminal_uid TEXT NOT NULL UNIQUE\n            CHECK(length(trim(terminal_uid)) > 0),\n        display_name TEXT NOT NULL\n            CHECK(length(trim(display_name)) > 0),\n        scanner_uid TEXT NOT NULL UNIQUE\n            CHECK(length(trim(scanner_uid)) > 0),\n        enabled INTEGER NOT NULL DEFAULT 0\n            CHECK(enabled IN (0, 1)),\n        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n    )\n    ', '\n    CREATE TABLE wccr_terminal_employee_policy_v1 (\n        user_id INTEGER PRIMARY KEY\n            REFERENCES "user"(id) ON DELETE RESTRICT,\n        enabled INTEGER NOT NULL DEFAULT 0\n            CHECK(enabled IN (0, 1)),\n        enrollment_allowed INTEGER NOT NULL DEFAULT 0\n            CHECK(enrollment_allowed IN (0, 1)),\n        replacement_allowed INTEGER NOT NULL DEFAULT 0\n            CHECK(replacement_allowed IN (0, 1)),\n        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n    )\n    ', '\n    CREATE TABLE wccr_terminal_fingerprint_v1 (\n        id INTEGER PRIMARY KEY,\n        terminal_id INTEGER NOT NULL\n            REFERENCES wccr_terminals_v1(id)\n            ON DELETE RESTRICT,\n        user_id INTEGER NOT NULL\n            REFERENCES "user"(id) ON DELETE RESTRICT,\n        fingerprint_id INTEGER NOT NULL\n            CHECK(fingerprint_id BETWEEN 1 AND 65534),\n        finger_slot INTEGER NOT NULL\n            CHECK(finger_slot IN (1, 2)),\n        state TEXT NOT NULL DEFAULT \'pending\'\n            CHECK(state IN (\n                \'pending\',\n                \'active\',\n                \'recovery_required\',\n                \'revoked\'\n            )),\n        created_by INTEGER NOT NULL\n            REFERENCES "user"(id) ON DELETE RESTRICT,\n        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,\n        verified_at TEXT,\n        revoked_at TEXT,\n        CHECK(\n            state != \'active\'\n            OR verified_at IS NOT NULL\n        ),\n        CHECK(\n            state != \'revoked\'\n            OR revoked_at IS NOT NULL\n        )\n    )\n    ', "\n    CREATE UNIQUE INDEX uq_wccr_terminal_fingerprint_v1\n    ON wccr_terminal_fingerprint_v1(\n        terminal_id, fingerprint_id\n    )\n    WHERE state != 'revoked'\n    ", "\n    CREATE UNIQUE INDEX uq_wccr_terminal_employee_slot_v1\n    ON wccr_terminal_fingerprint_v1(\n        user_id, finger_slot\n    )\n    WHERE state != 'revoked'\n    ", '\n    CREATE INDEX ix_wccr_terminal_fingerprint_user_v1\n    ON wccr_terminal_fingerprint_v1(user_id)\n    ', '\n    CREATE TABLE wccr_terminal_audit_v1 (\n        id INTEGER PRIMARY KEY,\n        terminal_id INTEGER\n            REFERENCES wccr_terminals_v1(id)\n            ON DELETE RESTRICT,\n        actor_user_id INTEGER NOT NULL\n            REFERENCES "user"(id) ON DELETE RESTRICT,\n        target_user_id INTEGER\n            REFERENCES "user"(id) ON DELETE RESTRICT,\n        action TEXT NOT NULL\n            CHECK(length(trim(action)) > 0),\n        reason TEXT NOT NULL\n            CHECK(length(trim(reason)) > 0),\n        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP\n    )\n    ', "\n    CREATE TRIGGER wccr_terminal_binding_identity_guard_v1\n    BEFORE UPDATE OF\n        terminal_id, user_id, fingerprint_id, finger_slot,\n        created_by, created_at\n    ON wccr_terminal_fingerprint_v1\n    BEGIN\n        SELECT RAISE(\n            ABORT, 'Fingerprint binding identity is immutable'\n        );\n    END\n    ", "\n    CREATE TRIGGER wccr_terminal_binding_state_guard_v1\n    BEFORE UPDATE OF state\n    ON wccr_terminal_fingerprint_v1\n    WHEN NOT (\n        OLD.state = NEW.state\n        OR (\n            OLD.state = 'pending'\n            AND NEW.state IN (\n                'active', 'recovery_required', 'revoked'\n            )\n        )\n        OR (\n            OLD.state = 'recovery_required'\n            AND NEW.state IN ('active', 'revoked')\n        )\n        OR (\n            OLD.state = 'active'\n            AND NEW.state IN ('recovery_required', 'revoked')\n        )\n    )\n    BEGIN\n        SELECT RAISE(\n            ABORT, 'Invalid fingerprint state transition'\n        );\n    END\n    ", "\n    CREATE TRIGGER wccr_terminal_binding_delete_guard_v1\n    BEFORE DELETE ON wccr_terminal_fingerprint_v1\n    BEGIN\n        SELECT RAISE(\n            ABORT, 'Fingerprint bindings must be revoked'\n        );\n    END\n    ", "\n    CREATE TRIGGER wccr_terminal_audit_update_guard_v1\n    BEFORE UPDATE ON wccr_terminal_audit_v1\n    BEGIN\n        SELECT RAISE(ABORT, 'Audit records are immutable');\n    END\n    ", "\n    CREATE TRIGGER wccr_terminal_audit_delete_guard_v1\n    BEFORE DELETE ON wccr_terminal_audit_v1\n    BEGIN\n        SELECT RAISE(ABORT, 'Audit records cannot be deleted');\n    END\n    ", '\n    CREATE UNIQUE INDEX uq_wccr_terminal_lifetime_id_v1\n    ON wccr_terminal_fingerprint_v1(\n        terminal_id, fingerprint_id\n    )\n    ', "\n    CREATE TRIGGER wccr_terminal_scanner_identity_guard_v1\n    BEFORE UPDATE OF terminal_uid, scanner_uid\n    ON wccr_terminals_v1\n    WHEN OLD.terminal_uid != NEW.terminal_uid\n      OR OLD.scanner_uid != NEW.scanner_uid\n    BEGIN\n        SELECT RAISE(\n            ABORT, 'Terminal identity is immutable'\n        );\n    END\n    ", "\n    CREATE TRIGGER wccr_terminal_initial_state_guard_v1\n    BEFORE INSERT ON wccr_terminal_fingerprint_v1\n    WHEN NEW.state != 'pending'\n      OR NEW.verified_at IS NOT NULL\n      OR NEW.revoked_at IS NOT NULL\n    BEGIN\n        SELECT RAISE(\n            ABORT, 'New binding must start pending'\n        );\n    END\n    ")

TABLES = ('wccr_terminals_v1', 'wccr_terminal_employee_policy_v1', 'wccr_terminal_fingerprint_v1', 'wccr_terminal_audit_v1')


def _connection():
    connection = op.get_bind()

    if connection.dialect.name != "sqlite":
        raise RuntimeError(
            "Fingerprint Terminal V1 requires SQLite"
        )

    if not connection.in_transaction():
        raise RuntimeError(
            "Migration transaction required"
        )

    if connection.exec_driver_sql(
        "PRAGMA foreign_keys"
    ).scalar() != 1:
        raise RuntimeError(
            "SQLite foreign keys must be enabled"
        )

    return connection


def upgrade():
    connection = _connection()

    # Explicit savepoint makes the schema operation atomic.
    with connection.begin_nested():

        violations_before = Counter(
            connection.exec_driver_sql(
                "PRAGMA foreign_key_check"
            ).fetchall()
        )

        for statement in SCHEMA:
            connection.exec_driver_sql(statement)

        violations_after = Counter(
            connection.exec_driver_sql(
                "PRAGMA foreign_key_check"
            ).fetchall()
        )

        if violations_after != violations_before:
            raise RuntimeError(
                "Foreign key violation set changed"
            )

        if any(
            row[0] in TABLES or row[2] in TABLES
            for row in violations_after
        ):
            raise RuntimeError(
                "Terminal foreign key violation detected"
            )


def downgrade():
    connection = _connection()

    with connection.begin_nested():

        for table in TABLES:

            count = connection.exec_driver_sql(
                'SELECT COUNT(*) FROM "' + table + '"'
            ).scalar()

            if count:
                raise RuntimeError(
                    "Unsafe downgrade: terminal data exists in "
                    + table
                )

        for table in reversed(TABLES):

            connection.exec_driver_sql(
                'DROP TABLE "' + table + '"'
            )
