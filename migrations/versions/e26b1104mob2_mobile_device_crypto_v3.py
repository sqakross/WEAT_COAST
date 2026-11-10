"""WCCR Android Device Registry V3 - versioned public keys."""

from alembic import op
import sqlalchemy as sa

revision = "e26b1104mob2"
down_revision = "d26b1104mob1"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table(
        "mobile_registered_devices",
        recreate="always",
    ) as batch:
        batch.drop_constraint(
            "ck_mobile_public_key_length", type_="check"
        )
        batch.add_column(
            sa.Column(
                "key_algorithm",
                sa.String(32),
                nullable=False,
                server_default="ED25519",
            )
        )
        batch.create_check_constraint(
            "ck_mobile_key_algorithm",
            "key_algorithm IN ('ED25519', 'ECDSA_P256_SHA256')",
        )
        batch.create_check_constraint(
            "ck_mobile_public_key_format",
            "(key_algorithm = 'ED25519' "
            "AND length(public_key) = 32) OR "
            "(key_algorithm = 'ECDSA_P256_SHA256' "
            "AND length(public_key) = 91)",
        )


def downgrade():
    # Refuse to discard P-256 keys during rollback.
    bind = op.get_bind()
    count = bind.execute(sa.text(
        "SELECT COUNT(*) FROM mobile_registered_devices "
        "WHERE key_algorithm != 'ED25519'"
    )).scalar_one()

    if count:
        raise RuntimeError(
            "Cannot downgrade registry containing P-256 keys"
        )

    with op.batch_alter_table(
        "mobile_registered_devices",
        recreate="always",
    ) as batch:
        batch.drop_constraint(
            "ck_mobile_public_key_format", type_="check"
        )
        batch.drop_constraint(
            "ck_mobile_key_algorithm", type_="check"
        )
        batch.drop_column("key_algorithm")
        batch.create_check_constraint(
            "ck_mobile_public_key_length",
            "length(public_key) = 32",
        )
