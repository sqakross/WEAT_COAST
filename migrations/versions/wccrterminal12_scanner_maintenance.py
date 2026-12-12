"""WCCR scanner maintenance storage.

Revision ID: wccrterminal12
Revises: wccrterminal11
"""

from alembic import op

from services.terminal_maintenance_schema_v1 import (
    STATEMENTS as BASE_STATEMENTS,
)

from services.terminal_maintenance_recovery_v1 import (
    STATEMENTS as RECOVERY_STATEMENTS,
)

revision = "wccrterminal12"
down_revision = "wccrterminal11"
branch_labels = None
depends_on = None


def upgrade():
    for statement in BASE_STATEMENTS:
        op.execute(statement)

    for statement in RECOVERY_STATEMENTS:
        op.execute(statement)


def downgrade():
    raise RuntimeError(
        "Scanner maintenance audit storage cannot "
        "be removed by automatic downgrade"
    )