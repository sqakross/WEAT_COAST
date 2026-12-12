"""Permanent terminal admission replay ledger."""
from alembic import op

revision = "wccrterminal07"
down_revision = "wccrterminal06"
branch_labels = None
depends_on = None

DDL = ("\n    CREATE TABLE wccr_terminal_session_admission_ids_v1 (\n        request_id TEXT PRIMARY KEY NOT NULL\n            CHECK (\n                typeof(request_id)='text'\n                AND length(request_id)=36\n            )\n    )\n    ", "\n    CREATE TRIGGER wccr_session_admission_no_replace_v1\n    BEFORE INSERT\n    ON wccr_terminal_session_admission_ids_v1\n    WHEN EXISTS (\n        SELECT 1\n        FROM wccr_terminal_session_admission_ids_v1\n        WHERE request_id=NEW.request_id\n    )\n    BEGIN\n        SELECT RAISE(ABORT,'Session admission replay');\n    END\n    ", "\n    CREATE TRIGGER wccr_session_admission_immutable_v1\n    BEFORE UPDATE\n    ON wccr_terminal_session_admission_ids_v1\n    BEGIN\n        SELECT RAISE(ABORT,'Immutable admission history');\n    END\n    ", "\n    CREATE TRIGGER wccr_session_admission_delete_v1\n    BEFORE DELETE\n    ON wccr_terminal_session_admission_ids_v1\n    BEGIN\n        SELECT RAISE(ABORT,'Admission deletion prohibited');\n    END\n    ", "\n    CREATE TRIGGER wccr_session_admission_register_v1\n    BEFORE INSERT\n    ON wccr_terminal_session_challenges_v1\n    BEGIN\n        SELECT CASE WHEN EXISTS (\n            SELECT 1\n            FROM wccr_terminal_session_admission_ids_v1\n            WHERE request_id=NEW.challenge_id\n        )\n        THEN RAISE(ABORT,'Session admission replay')\n        END;\n\n        INSERT INTO\n            wccr_terminal_session_admission_ids_v1\n            (request_id)\n        VALUES (NEW.challenge_id);\n    END\n    ")


def upgrade():
    bind = op.get_bind()

    if bind.dialect.name != "sqlite":
        raise RuntimeError("Unsupported database")

    for table in (
        "wccr_terminal_session_challenges_v1",
        "wccr_terminal_sessions_v1",
        "wccr_terminal_session_requests_v1",
    ):
        if bind.exec_driver_sql(
            "SELECT COUNT(*) FROM " + table
        ).scalar() != 0:
            raise RuntimeError(
                "Replay ledger requires empty session storage"
            )

    for statement in DDL:
        bind.exec_driver_sql(statement)


def downgrade():
    raise RuntimeError(
        "Permanent replay ledger cannot be downgraded"
    )
