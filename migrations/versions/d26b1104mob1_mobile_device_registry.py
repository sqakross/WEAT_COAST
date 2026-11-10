"""WCCR mobile registered devices.

Revision ID: d26b1104mob1
Revises: c26a1027ca12
"""
from alembic import op
import sqlalchemy as sa

revision = "d26b1104mob1"
down_revision = "c26a1027ca12"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "mobile_registered_devices",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("device_id", sa.String(36), nullable=False),
        sa.Column("public_key", sa.LargeBinary(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("registered_at", sa.DateTime(), nullable=False),
        sa.Column("registered_by", sa.Integer(), nullable=False),
        sa.Column("revoked_at", sa.DateTime(), nullable=True),
        sa.Column("revoked_by", sa.Integer(), nullable=True),
        sa.Column("revocation_reason", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "status IN ('active', 'revoked')",
            name="ck_mobile_device_status",
        ),
        sa.CheckConstraint(
            "length(public_key) = 32",
            name="ck_mobile_public_key_length",
        ),
        sa.CheckConstraint(
            "(status = 'active' AND revoked_at IS NULL "
            "AND revoked_by IS NULL) OR "
            "(status = 'revoked' AND revoked_at IS NOT NULL "
            "AND revoked_by IS NOT NULL)",
            name="ck_mobile_revocation_state",
        ),
    )

    op.create_index(
        "uq_mobile_device_id",
        "mobile_registered_devices",
        ["device_id"],
        unique=True,
    )

    op.create_index(
        "uq_mobile_one_active_device_per_user",
        "mobile_registered_devices",
        ["user_id"],
        unique=True,
        sqlite_where=sa.text("status = 'active'"),
    )

    op.create_index(
        "ix_mobile_device_user",
        "mobile_registered_devices",
        ["user_id"],
    )


def downgrade():
    op.drop_index(
        "ix_mobile_device_user",
        table_name="mobile_registered_devices",
    )
    op.drop_index(
        "uq_mobile_one_active_device_per_user",
        table_name="mobile_registered_devices",
    )
    op.drop_index(
        "uq_mobile_device_id",
        table_name="mobile_registered_devices",
    )
    op.drop_table("mobile_registered_devices")