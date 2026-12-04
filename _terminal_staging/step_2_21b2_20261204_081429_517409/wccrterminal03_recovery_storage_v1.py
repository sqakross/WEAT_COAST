"""WCCR terminal persistent recovery storage.

Revision ID: wccrterminal03
Revises: wccrterminal02
"""

from alembic import op
import sqlalchemy as sa

revision = "wccrterminal03"
down_revision = "wccrterminal02"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE wccr_terminal_recovery_v1 (
            recovery_id TEXT PRIMARY KEY NOT NULL,
            terminal_id INTEGER NOT NULL
                REFERENCES wccr_terminals_v1(id)
                ON DELETE RESTRICT,
            key_id TEXT NOT NULL
                REFERENCES wccr_terminal_device_keys_v1(key_id)
                ON DELETE RESTRICT,
            terminal_uid TEXT NOT NULL,
            scanner_uid TEXT NOT NULL,
            key_sha256 TEXT NOT NULL
                CHECK(length(key_sha256)=64),
            nonce BLOB NOT NULL UNIQUE
                CHECK(typeof(nonce)='blob' AND length(nonce)=32),
            issued_at INTEGER NOT NULL,
            expires_at INTEGER NOT NULL,
            consumed_at INTEGER,
            CHECK(issued_at>0),
            CHECK(expires_at=issued_at+60),
            CHECK(
                consumed_at IS NULL
                OR (
                    consumed_at>=issued_at
                    AND consumed_at<expires_at
                )
            )
        )
    """)

    op.execute("""
        CREATE UNIQUE INDEX uq_wccr_terminal_recovery_pending_v1
        ON wccr_terminal_recovery_v1(terminal_id)
        WHERE consumed_at IS NULL
    """)

    op.execute("""
        CREATE INDEX ix_wccr_terminal_recovery_expiry_v1
        ON wccr_terminal_recovery_v1(expires_at)
    """)

    op.execute("""
        CREATE TRIGGER wccr_terminal_recovery_identity_v1
        BEFORE UPDATE OF
            recovery_id,
            terminal_id,
            key_id,
            terminal_uid,
            scanner_uid,
            key_sha256,
            nonce,
            issued_at,
            expires_at
        ON wccr_terminal_recovery_v1
        BEGIN
            SELECT RAISE(ABORT,'Immutable recovery challenge');
        END
    """)

    op.execute("""
        CREATE TRIGGER wccr_terminal_recovery_consumed_v1
        BEFORE UPDATE OF consumed_at
        ON wccr_terminal_recovery_v1
        WHEN OLD.consumed_at IS NOT NULL
        BEGIN
            SELECT RAISE(ABORT,'Recovery already consumed');
        END
    """)

    op.execute("""
        CREATE TRIGGER wccr_terminal_recovery_binding_v1
        BEFORE INSERT ON wccr_terminal_recovery_v1
        WHEN NOT EXISTS (
            SELECT 1
            FROM wccr_terminals_v1 AS t
            JOIN wccr_terminal_device_keys_v1 AS k
              ON k.terminal_id=t.id
            WHERE t.id=NEW.terminal_id
              AND t.terminal_uid=NEW.terminal_uid
              AND t.scanner_uid=NEW.scanner_uid
              AND t.enabled=1
              AND k.key_id=NEW.key_id
              AND k.public_key_sha256=NEW.key_sha256
              AND k.status='active'
              AND k.revoked_at IS NULL
        )
        BEGIN
            SELECT RAISE(ABORT,'Invalid recovery key binding');
        END
    """)


def downgrade():
    connection = op.get_bind()

    count = connection.execute(
        sa.text(
            "SELECT COUNT(*) "
            "FROM wccr_terminal_recovery_v1"
        )
    ).scalar()

    if count != 0:
        raise RuntimeError(
            "Recovery storage is not empty"
        )

    op.execute(
        "DROP TRIGGER wccr_terminal_recovery_binding_v1"
    )

    op.execute(
        "DROP TRIGGER wccr_terminal_recovery_consumed_v1"
    )

    op.execute(
        "DROP TRIGGER wccr_terminal_recovery_identity_v1"
    )

    op.execute(
        "DROP INDEX ix_wccr_terminal_recovery_expiry_v1"
    )

    op.execute(
        "DROP INDEX uq_wccr_terminal_recovery_pending_v1"
    )

    op.execute(
        "DROP TABLE wccr_terminal_recovery_v1"
    )
