"""Durable terminal enrollment storage."""

from alembic import op

from services.terminal_enrollment_binding_v1 import (
    install_schema as install_binding_schema,
)

from services.terminal_enrollment_intent_v1 import (
    install_schema as install_intent_schema,
)

revision = "wccrterminal09"
down_revision = "wccrterminal08"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()

    if bind.dialect.name != "sqlite":
        raise RuntimeError("Unsupported database")

    db = bind.connection.driver_connection

    if db.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
        raise RuntimeError("Foreign keys must be enabled")

    if not db.in_transaction:
        bind.exec_driver_sql("BEGIN IMMEDIATE")

    for table in (
        "wccr_terminal_enrollment_binding_v1",
        "wccr_terminal_enrollment_intent_v1",
    ):
        if db.execute(
            "SELECT 1 FROM sqlite_master "
            "WHERE type='table' AND name=?",
            (table,)
        ).fetchone() is not None:
            raise RuntimeError(
                "Unexpected existing enrollment storage"
            )

    db.execute("SAVEPOINT terminal_enrollment_schema")

    try:
        install_binding_schema(db)
        install_intent_schema(db)

        for table in (
            "wccr_terminal_enrollment_binding_v1",
            "wccr_terminal_enrollment_intent_v1",
        ):
            if db.execute(
                "PRAGMA foreign_key_check(" + table + ")"
            ).fetchone() is not None:
                raise RuntimeError(
                    "Enrollment foreign key violation"
                )

    except BaseException:
        db.execute(
            "ROLLBACK TO terminal_enrollment_schema"
        )
        db.execute(
            "RELEASE terminal_enrollment_schema"
        )
        raise

    else:
        db.execute(
            "RELEASE terminal_enrollment_schema"
        )


def downgrade():
    raise RuntimeError(
        "Permanent enrollment storage cannot be downgraded"
    )
