"""WCCR terminal recovery admission storage V1."""

from alembic import op

revision = "wccrterminal04"
down_revision = "wccrterminal03"
branch_labels = None
depends_on = None

SCHEMA_STATEMENTS = ('\nCREATE TABLE wccr_terminal_recovery_requests_v1 (\n    request_id TEXT PRIMARY KEY NOT NULL,\n    key_id TEXT NOT NULL\n        REFERENCES wccr_terminal_device_keys_v1(key_id),\n    issued_at INTEGER NOT NULL,\n    accepted_at INTEGER NOT NULL,\n    CHECK(length(request_id)=36),\n    CHECK(issued_at>0),\n    CHECK(accepted_at>0)\n)\n', '\nCREATE TABLE wccr_terminal_recovery_clock_v1 (\n    id INTEGER PRIMARY KEY CHECK(id=1),\n    last_seen INTEGER NOT NULL CHECK(last_seen>=0)\n)\n', "\nCREATE TRIGGER wccr_recovery_request_immutable_v1\nBEFORE UPDATE ON wccr_terminal_recovery_requests_v1\nBEGIN\n    SELECT RAISE(ABORT, 'Immutable recovery request');\nEND\n", "\nCREATE TRIGGER wccr_recovery_request_delete_v1\nBEFORE DELETE ON wccr_terminal_recovery_requests_v1\nBEGIN\n    SELECT RAISE(ABORT, 'Recovery request deletion prohibited');\nEND\n", "\nCREATE TRIGGER wccr_recovery_clock_guard_v1\nBEFORE UPDATE ON wccr_terminal_recovery_clock_v1\nWHEN NEW.id != OLD.id OR NEW.last_seen < OLD.last_seen\nBEGIN\n    SELECT RAISE(ABORT, 'Recovery clock rollback');\nEND\n", "\nCREATE TRIGGER wccr_recovery_clock_delete_v1\nBEFORE DELETE ON wccr_terminal_recovery_clock_v1\nBEGIN\n    SELECT RAISE(ABORT, 'Recovery clock deletion prohibited');\nEND\n")


def upgrade():

    for statement in SCHEMA_STATEMENTS:

        op.execute(statement)

    op.execute("""
        INSERT INTO wccr_terminal_recovery_clock_v1
        (id,last_seen) VALUES (1,0)
    """)


def downgrade():

    conn = op.get_bind()

    count = conn.exec_driver_sql("""
        SELECT COUNT(*)
        FROM wccr_terminal_recovery_requests_v1
    """).scalar_one()

    clock = conn.exec_driver_sql("""
        SELECT id,last_seen
        FROM wccr_terminal_recovery_clock_v1
    """).fetchall()

    if count != 0 or clock != [(1,0)]:

        raise RuntimeError(
            "Recovery admission storage has been used; "
            "downgrade would destroy replay protection"
        )

    for name in (
        "wccr_recovery_request_immutable_v1",
        "wccr_recovery_request_delete_v1",
        "wccr_recovery_clock_guard_v1",
        "wccr_recovery_clock_delete_v1"
    ):

        op.execute("DROP TRIGGER " + name)

    op.execute(
        "DROP TABLE wccr_terminal_recovery_requests_v1"
    )

    op.execute(
        "DROP TABLE wccr_terminal_recovery_clock_v1"
    )
