"""Employee fingerprint deletion storage.

Revision ID: wccrterminal14
Revises: wccrterminal13

Adds immutable employee deletion identity storage.
Does not activate employee deletion HTTP endpoints.
"""

from alembic import op

from services.terminal_employee_delete_storage_v1 import (
    STATEMENTS,
)

revision = "wccrterminal14"
down_revision = "wccrterminal13"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()

    if bind.dialect.name != "sqlite":
        raise RuntimeError(
            "Employee deletion storage requires SQLite"
        )

    for statement in STATEMENTS:
        op.execute(statement)

    violations = bind.exec_driver_sql(
        "PRAGMA foreign_key_check("
        "wccr_terminal_employee_delete_v1)"
    ).fetchall()

    if violations:
        raise RuntimeError(
            "Employee deletion foreign key violation"
        )


def downgrade():
    raise RuntimeError(
        "Employee deletion history is protected. "
        "Automatic destructive downgrade is disabled."
    )
