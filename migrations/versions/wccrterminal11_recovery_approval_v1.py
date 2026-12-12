"""Terminal recovery approval storage."""

from alembic import op

revision = "wccrterminal11"
down_revision = "wccrterminal10"
branch_labels = None
depends_on = None

TABLE = "wccr_terminal_recovery_approval_v1"

STATEMENTS = (
    """
    CREATE TABLE wccr_terminal_recovery_approval_v1 (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        terminal_id INTEGER NOT NULL
            CHECK(terminal_id > 0),
        binding_id INTEGER NOT NULL
            CHECK(binding_id > 0),
        actor_id INTEGER NOT NULL
            CHECK(actor_id > 0),
        created_at INTEGER NOT NULL,
        expires_at INTEGER NOT NULL,
        consumed_at INTEGER,
        CHECK(expires_at > created_at),
        CHECK(expires_at <= created_at + 300),
        CHECK(
            consumed_at IS NULL OR
            (
                consumed_at >= created_at AND
                consumed_at < expires_at
            )
        ),
        FOREIGN KEY(binding_id)
            REFERENCES wccr_terminal_enrollment_binding_v1(
                binding_id
            )
    )
    """,
    """
    CREATE INDEX terminal_recovery_approval_lookup_v1
    ON wccr_terminal_recovery_approval_v1(
        terminal_id,binding_id,expires_at
    )
    """,
    """
    CREATE TRIGGER terminal_recovery_approval_guard_v1
    BEFORE UPDATE ON wccr_terminal_recovery_approval_v1
    WHEN NOT (
        OLD.consumed_at IS NULL
        AND NEW.consumed_at IS NOT NULL
        AND NEW.id=OLD.id
        AND NEW.terminal_id=OLD.terminal_id
        AND NEW.binding_id=OLD.binding_id
        AND NEW.actor_id=OLD.actor_id
        AND NEW.created_at=OLD.created_at
        AND NEW.expires_at=OLD.expires_at
    )
    BEGIN
        SELECT RAISE(
            ABORT,
            'Immutable recovery approval'
        );
    END
    """,
    """
    CREATE TRIGGER terminal_recovery_approval_delete_v1
    BEFORE DELETE ON wccr_terminal_recovery_approval_v1
    BEGIN
        SELECT RAISE(
            ABORT,
            'Recovery approval history protected'
        );
    END
    """,
)


def upgrade():
    for statement in STATEMENTS:
        op.execute(statement)


def downgrade():
    conn = op.get_bind()

    if conn.exec_driver_sql(
        "SELECT 1 FROM " + TABLE + " LIMIT 1"
    ).fetchone():
        raise RuntimeError(
            "Downgrade would destroy approval history"
        )

    op.execute("DROP TABLE " + TABLE)
