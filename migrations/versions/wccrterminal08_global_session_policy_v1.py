"""Persistent global terminal session policy."""
from alembic import op

revision = "wccrterminal08"
down_revision = "wccrterminal07"
branch_labels = None
depends_on = None

DDL = ("\n    CREATE TABLE wccr_terminal_session_policy_v1 (\n        id INTEGER PRIMARY KEY CHECK(id=1),\n        enabled INTEGER NOT NULL\n            CHECK(typeof(enabled)='integer'\n                  AND enabled IN (0,1)),\n        generation INTEGER NOT NULL\n            CHECK(typeof(generation)='integer'\n                  AND generation>=0)\n    )\n    ", "\n    CREATE TRIGGER wccr_session_policy_no_replace_v1\n    BEFORE INSERT ON wccr_terminal_session_policy_v1\n    WHEN EXISTS (\n        SELECT 1 FROM wccr_terminal_session_policy_v1\n    )\n    BEGIN\n        SELECT RAISE(ABORT,'Policy replacement prohibited');\n    END\n    ", "\n    CREATE TRIGGER wccr_session_policy_no_delete_v1\n    BEFORE DELETE ON wccr_terminal_session_policy_v1\n    BEGIN\n        SELECT RAISE(ABORT,'Policy deletion prohibited');\n    END\n    ", "\n    CREATE TRIGGER wccr_session_policy_transition_v1\n    BEFORE UPDATE ON wccr_terminal_session_policy_v1\n    WHEN NEW.id IS NOT OLD.id\n      OR NEW.enabled IS OLD.enabled\n      OR NEW.generation IS NOT OLD.generation+1\n    BEGIN\n        SELECT RAISE(ABORT,'Invalid policy transition');\n    END\n    ", "\n    CREATE TRIGGER wccr_session_policy_revoke_v1\n    AFTER UPDATE ON wccr_terminal_session_policy_v1\n    WHEN NEW.enabled=0\n    BEGIN\n        UPDATE wccr_terminal_sessions_v1\n        SET revoked_at=MAX(\n            issued_at,\n            COALESCE(\n                (SELECT last_seen\n                 FROM wccr_terminal_session_clock_v1\n                 WHERE id=1),0\n            ),\n            CAST(strftime('%s','now') AS INTEGER)\n        )\n        WHERE revoked_at IS NULL;\n\n        DELETE FROM wccr_terminal_session_challenges_v1\n        WHERE consumed_at IS NULL;\n    END\n    ", "\n    CREATE TRIGGER wccr_session_policy_challenge_guard_v1\n    BEFORE INSERT ON wccr_terminal_session_challenges_v1\n    WHEN NOT EXISTS (\n        SELECT 1\n        FROM wccr_terminal_session_policy_v1\n        WHERE id=1 AND enabled=1\n    )\n    BEGIN\n        SELECT RAISE(ABORT,'Global session policy disabled');\n    END\n    ", "\n    CREATE TRIGGER wccr_session_policy_completion_guard_v1\n    BEFORE UPDATE OF consumed_at\n    ON wccr_terminal_session_challenges_v1\n    WHEN NOT EXISTS (\n        SELECT 1\n        FROM wccr_terminal_session_policy_v1\n        WHERE id=1 AND enabled=1\n    )\n    BEGIN\n        SELECT RAISE(ABORT,'Global session policy disabled');\n    END\n    ", "\n    CREATE TRIGGER wccr_session_policy_session_guard_v1\n    BEFORE INSERT ON wccr_terminal_sessions_v1\n    WHEN NOT EXISTS (\n        SELECT 1\n        FROM wccr_terminal_session_policy_v1\n        WHERE id=1 AND enabled=1\n    )\n    BEGIN\n        SELECT RAISE(ABORT,'Global session policy disabled');\n    END\n    ", "\n    CREATE TRIGGER wccr_session_policy_action_guard_v1\n    BEFORE INSERT ON wccr_terminal_session_requests_v1\n    WHEN NOT EXISTS (\n        SELECT 1\n        FROM wccr_terminal_session_policy_v1\n        WHERE id=1 AND enabled=1\n    )\n    BEGIN\n        SELECT RAISE(ABORT,'Global session policy disabled');\n    END\n    ")


def upgrade():
    bind = op.get_bind()

    if bind.dialect.name != "sqlite":
        raise RuntimeError("Unsupported database")

    for table in (
        "wccr_terminal_session_challenges_v1",
        "wccr_terminal_sessions_v1",
        "wccr_terminal_session_requests_v1",
        "wccr_terminal_session_admission_ids_v1",
    ):
        if bind.exec_driver_sql(
            "SELECT COUNT(*) FROM " + table
        ).scalar() != 0:
            raise RuntimeError(
                "Global policy requires unused session storage"
            )

    for statement in DDL:
        bind.exec_driver_sql(statement)

    bind.exec_driver_sql(
        "INSERT INTO wccr_terminal_session_policy_v1 "
        "(id,enabled,generation) VALUES (1,0,0)"
    )


def downgrade():
    raise RuntimeError(
        "Global session policy cannot be downgraded"
    )
