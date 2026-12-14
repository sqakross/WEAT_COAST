"""Scanner inventory request storage.

Revision ID: wccrterminal15
Revises: wccrterminal14
"""

from alembic import op

from services.terminal_inventory_request_v1 import SCHEMA

revision = "wccrterminal15"
down_revision = "wccrterminal14"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()

    if bind.dialect.name != "sqlite":
        raise RuntimeError(
            "Inventory request storage requires SQLite"
        )

    op.execute(SCHEMA)

    op.execute("""
        CREATE INDEX ix_wccr_inventory_request_terminal_v1
        ON wccr_terminal_inventory_request_v1(
            terminal_id, expires_at, completed_at
        )
    """)


def downgrade():
    raise RuntimeError(
        "Inventory request storage downgrade is disabled "
        "to preserve request history"
    )
