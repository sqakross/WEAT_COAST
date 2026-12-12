
"""WCCR terminal scanner inventory storage."""

from alembic import op

from services.terminal_scanner_inventory_runtime_v1 import (
    STATEMENTS,
)

revision = "wccrterminal13"

down_revision = "wccrterminal12"

branch_labels = None

depends_on = None


def upgrade():

    for statement in STATEMENTS:

        op.execute(statement)


def downgrade():

    raise RuntimeError(
        "Automatic downgrade of verified scanner inventory "
        "is disabled; use the verified database backup."
    )
