"""Permanent terminal session revocation."""

from alembic import op

revision = "wccrterminal06"
down_revision = "wccrterminal05"
branch_labels = None
depends_on = None

DDL = ("\n    CREATE TRIGGER wccr_session_terminal_revoke_v1\n    AFTER UPDATE OF enabled,terminal_uid,scanner_uid\n    ON wccr_terminals_v1\n\n    WHEN NEW.enabled IS NOT 1\n      OR NEW.terminal_uid IS NOT OLD.terminal_uid\n      OR NEW.scanner_uid IS NOT OLD.scanner_uid\n\n    BEGIN\n\n        UPDATE wccr_terminal_sessions_v1\n        SET revoked_at = \nMAX(\n    issued_at,\n    COALESCE(\n        (SELECT last_seen\n         FROM wccr_terminal_session_clock_v1\n         WHERE id=1),\n        0\n    ),\n    CAST(strftime('%s','now') AS INTEGER)\n)\n\n        WHERE terminal_id=OLD.id\n          AND revoked_at IS NULL;\n\n        DELETE FROM wccr_terminal_session_challenges_v1\n        WHERE terminal_id=OLD.id\n          AND consumed_at IS NULL;\n\n    END\n    ", "\n    CREATE TRIGGER wccr_session_device_revoke_v1\n    AFTER UPDATE OF\n        status,revoked_at,public_key_der,\n        public_key_sha256,terminal_id,key_id\n    ON wccr_terminal_device_keys_v1\n\n    WHEN NEW.status IS NOT 'active'\n      OR NEW.revoked_at IS NOT NULL\n      OR NEW.public_key_der IS NOT OLD.public_key_der\n      OR NEW.public_key_sha256 IS NOT OLD.public_key_sha256\n      OR NEW.terminal_id IS NOT OLD.terminal_id\n      OR NEW.key_id IS NOT OLD.key_id\n\n    BEGIN\n\n        UPDATE wccr_terminal_sessions_v1\n        SET revoked_at = \nMAX(\n    issued_at,\n    COALESCE(\n        (SELECT last_seen\n         FROM wccr_terminal_session_clock_v1\n         WHERE id=1),\n        0\n    ),\n    CAST(strftime('%s','now') AS INTEGER)\n)\n\n        WHERE key_id=OLD.key_id\n          AND revoked_at IS NULL;\n\n        DELETE FROM wccr_terminal_session_challenges_v1\n        WHERE key_id=OLD.key_id\n          AND consumed_at IS NULL;\n\n    END\n    ")


def upgrade():
    bind = op.get_bind()

    if bind.dialect.name != "sqlite":
        raise RuntimeError("Unsupported database")

    for statement in DDL:
        bind.exec_driver_sql(statement)


def downgrade():
    raise RuntimeError(
        "Permanent session revocation cannot be downgraded"
    )
