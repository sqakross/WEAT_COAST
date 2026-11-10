"""WCCR Mobile Persistent Enrollment and Audit V1."""

from alembic import op
import sqlalchemy as sa

revision = "f26b1104mob3"
down_revision = "e26b1104mob2"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "mobile_enrollment_challenges",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("actor_id", sa.Integer(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("device_id", sa.String(36), nullable=False),
        sa.Column("key_algorithm", sa.String(32), nullable=False),
        sa.Column("key_fingerprint", sa.LargeBinary(32), nullable=False),
        sa.Column("nonce", sa.LargeBinary(32), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("expires_at", sa.DateTime(), nullable=False),
        sa.Column("consumed_at", sa.DateTime(), nullable=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.CheckConstraint(
            "status IN ('pending','consumed','expired')",
            name="ck_mobile_challenge_status",
        ),
        sa.CheckConstraint(
            "(status='pending' AND consumed_at IS NULL) OR "
            "(status='expired' AND consumed_at IS NULL) OR "
            "(status='consumed' AND consumed_at IS NOT NULL)",
            name="ck_mobile_challenge_consumed",
        ),
        sa.CheckConstraint(
            "length(key_fingerprint)=32",
            name="ck_mobile_challenge_fingerprint",
        ),
        sa.CheckConstraint(
            "length(nonce)=32",
            name="ck_mobile_challenge_nonce",
        ),
        sa.CheckConstraint(
            "expires_at > created_at",
            name="ck_mobile_challenge_expiry",
        ),
        sa.CheckConstraint(
            "key_algorithm='ECDSA_P256_SHA256'",
            name="ck_mobile_challenge_algorithm",
        ),
    )

    op.create_index(
        "ix_mobile_challenge_user_status",
        "mobile_enrollment_challenges",
        ["user_id", "status"],
    )
    op.create_index(
        "ix_mobile_challenge_expiry",
        "mobile_enrollment_challenges",
        ["expires_at"],
    )

    op.create_table(
        "mobile_device_audit",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("event_id", sa.String(36), nullable=False),
        sa.Column("actor_id", sa.Integer(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("device_id", sa.String(36), nullable=False),
        sa.Column("action", sa.String(24), nullable=False),
        sa.Column("occurred_at", sa.DateTime(), nullable=False),
        sa.Column("challenge_id", sa.String(36), nullable=True),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "action IN ('register','revoke','replace')",
            name="ck_mobile_audit_action",
        ),
        sa.UniqueConstraint(
            "event_id",
            name="uq_mobile_audit_event_id",
        ),
    )

    op.create_index(
        "ix_mobile_audit_user_time",
        "mobile_device_audit",
        ["user_id", "occurred_at"],
    )
    op.create_index(
        "ix_mobile_audit_device",
        "mobile_device_audit",
        ["device_id"],
    )


def downgrade():
    op.drop_index(
        "ix_mobile_audit_device",
        table_name="mobile_device_audit",
    )
    op.drop_index(
        "ix_mobile_audit_user_time",
        table_name="mobile_device_audit",
    )
    op.drop_table("mobile_device_audit")

    op.drop_index(
        "ix_mobile_challenge_expiry",
        table_name="mobile_enrollment_challenges",
    )
    op.drop_index(
        "ix_mobile_challenge_user_status",
        table_name="mobile_enrollment_challenges",
    )
    op.drop_table("mobile_enrollment_challenges")
