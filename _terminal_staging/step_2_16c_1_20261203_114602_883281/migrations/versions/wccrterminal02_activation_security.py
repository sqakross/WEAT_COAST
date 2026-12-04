"""WCCR terminal activation security."""

from collections import Counter
from alembic import op

revision = "wccrterminal02"
down_revision = "wccrterminal01"
branch_labels = None
depends_on = None

SCHEMA = ("\n    CREATE TABLE wccr_terminal_device_keys_v1 (\n        id INTEGER PRIMARY KEY,\n        terminal_id INTEGER NOT NULL\n            REFERENCES wccr_terminals_v1(id)\n            ON DELETE RESTRICT,\n        key_id TEXT NOT NULL UNIQUE,\n        public_key_der BLOB NOT NULL,\n        public_key_sha256 TEXT NOT NULL UNIQUE,\n        status TEXT NOT NULL\n            CHECK(status IN ('active','revoked')),\n        created_at INTEGER NOT NULL,\n        revoked_at INTEGER,\n        CHECK(\n            (status='active' AND revoked_at IS NULL)\n            OR\n            (status='revoked' AND revoked_at IS NOT NULL)\n        )\n    )\n    ", "\n    CREATE UNIQUE INDEX uq_wccr_terminal_active_key_v1\n    ON wccr_terminal_device_keys_v1(terminal_id)\n    WHERE status='active'\n    ", '\n    CREATE TABLE wccr_terminal_activation_v1 (\n        activation_id TEXT PRIMARY KEY,\n        terminal_id INTEGER NOT NULL\n            REFERENCES wccr_terminals_v1(id)\n            ON DELETE RESTRICT,\n        actor_user_id INTEGER NOT NULL\n            REFERENCES "user"(id)\n            ON DELETE RESTRICT,\n        code_hash BLOB NOT NULL\n            CHECK(length(code_hash)=32),\n        nonce BLOB NOT NULL UNIQUE\n            CHECK(length(nonce)=32),\n        issued_at INTEGER NOT NULL,\n        expires_at INTEGER NOT NULL,\n        attempts INTEGER NOT NULL DEFAULT 0\n            CHECK(attempts BETWEEN 0 AND 5),\n        state TEXT NOT NULL\n            CHECK(state IN (\n                \'pending\',\'consumed\',\n                \'locked\',\'cancelled\',\'expired\'\n            )),\n        CHECK(expires_at > issued_at)\n    )\n    ', "\n    CREATE UNIQUE INDEX uq_wccr_terminal_pending_activation_v1\n    ON wccr_terminal_activation_v1(terminal_id)\n    WHERE state='pending'\n    ", "\n    CREATE TRIGGER wccr_terminal_key_identity_v1\n    BEFORE UPDATE OF terminal_id,key_id,\n        public_key_der,public_key_sha256,created_at\n    ON wccr_terminal_device_keys_v1\n    BEGIN\n        SELECT RAISE(ABORT,'Immutable terminal key');\n    END\n    ", "\n    CREATE TRIGGER wccr_terminal_key_delete_v1\n    BEFORE DELETE ON wccr_terminal_device_keys_v1\n    BEGIN\n        SELECT RAISE(ABORT,'Terminal key must be revoked');\n    END\n    ", "\n    CREATE TRIGGER wccr_terminal_key_state_v1\n    BEFORE UPDATE OF status\n    ON wccr_terminal_device_keys_v1\n    WHEN OLD.status='revoked'\n         AND NEW.status!='revoked'\n    BEGIN\n        SELECT RAISE(ABORT,'Revoked key cannot reactivate');\n    END\n    ")


def _foreign_key_errors(bind):
    return Counter(
        tuple(row)
        for row in bind.exec_driver_sql(
            "PRAGMA foreign_key_check"
        ).fetchall()
    )


def _require_safety(bind):

    if bind.dialect.name != "sqlite":
        raise RuntimeError("SQLite required")

    for pragma in (
        "foreign_keys",
        "recursive_triggers"
    ):

        if bind.exec_driver_sql(
            "PRAGMA " + pragma
        ).scalar() != 1:

            raise RuntimeError(
                pragma + " must be enabled"
            )


def upgrade():

    bind = op.get_bind()

    _require_safety(bind)

    before = _foreign_key_errors(bind)

    with bind.begin_nested():

        for statement in SCHEMA:
            bind.exec_driver_sql(statement)

        after = _foreign_key_errors(bind)

        if after != before:
            raise RuntimeError(
                "Foreign key integrity changed"
            )

        for table in (
            "wccr_terminal_device_keys_v1",
            "wccr_terminal_activation_v1"
        ):

            if bind.exec_driver_sql(
                "SELECT COUNT(*) FROM " + table
            ).scalar() != 0:

                raise RuntimeError(
                    "New table must be empty"
                )


def downgrade():

    bind = op.get_bind()

    _require_safety(bind)

    before = _foreign_key_errors(bind)

    with bind.begin_nested():

        for table in (
            "wccr_terminal_device_keys_v1",
            "wccr_terminal_activation_v1"
        ):

            if bind.exec_driver_sql(
                "SELECT COUNT(*) FROM " + table
            ).scalar() != 0:

                raise RuntimeError(
                    "Activation history exists; "
                    "downgrade forbidden"
                )

        bind.exec_driver_sql(
            "DROP TABLE wccr_terminal_activation_v1"
        )

        bind.exec_driver_sql(
            "DROP TABLE wccr_terminal_device_keys_v1"
        )

        if _foreign_key_errors(bind) != before:
            raise RuntimeError(
                "Foreign key integrity changed"
            )
