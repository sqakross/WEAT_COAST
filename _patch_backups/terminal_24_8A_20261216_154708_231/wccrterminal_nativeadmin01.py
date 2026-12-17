"""Native terminal administration persistence."""

from alembic import op

revision = 'wccrterminal_nativeadmin01'
down_revision = 'wccrterminal15'
branch_labels = None
depends_on = None

STATEMENTS = ("\nCREATE TABLE wccr_terminal_employee_delete_scope_v1 (\n    intent_id TEXT PRIMARY KEY NOT NULL,\n    actor_id INTEGER NOT NULL CHECK(actor_id > 0),\n    terminal_id INTEGER NOT NULL CHECK(terminal_id > 0),\n    user_id INTEGER NOT NULL CHECK(user_id > 0),\n    finger_slot INTEGER NOT NULL CHECK(finger_slot IN (1,2)),\n    binding_id INTEGER NOT NULL CHECK(binding_id > 0),\n    binding_verified_at TEXT NOT NULL,\n    target_id INTEGER NOT NULL CHECK(target_id BETWEEN 1 AND 65534),\n    inventory_request_id TEXT NOT NULL UNIQUE,\n    created_at INTEGER NOT NULL CHECK(created_at > 0),\n    operation TEXT NOT NULL CHECK(operation IN ('delete','reregister')),\n\n    FOREIGN KEY(intent_id)\n        REFERENCES wccr_terminal_employee_delete_intent_v1(intent_id)\n)\n", "\nCREATE TRIGGER wccr_delete_scope_no_update_v1\nBEFORE UPDATE ON wccr_terminal_employee_delete_scope_v1\nBEGIN\n    SELECT RAISE(ABORT, 'Employee delete scope is immutable');\nEND\n", "\nCREATE TRIGGER wccr_delete_scope_no_delete_v1\nBEFORE DELETE ON wccr_terminal_employee_delete_scope_v1\nBEGIN\n    SELECT RAISE(ABORT, 'Employee delete scope cannot be removed');\nEND\n", '\nCREATE TABLE IF NOT EXISTS\nwccr_terminal_admin_replacement_continuation_v1 (\n    delete_intent_id TEXT PRIMARY KEY,\n    approval_id TEXT NOT NULL UNIQUE,\n    enrollment_intent_id INTEGER NOT NULL UNIQUE,\n    terminal_id INTEGER NOT NULL,\n    actor_id INTEGER NOT NULL,\n    user_id INTEGER NOT NULL,\n    finger_slot INTEGER NOT NULL CHECK(finger_slot IN (1,2)),\n    binding_id INTEGER NOT NULL UNIQUE,\n    created_at INTEGER NOT NULL\n)\n')


def upgrade():

    for statement in STATEMENTS:
        op.execute(statement)


def downgrade():

    raise RuntimeError(
        "Automatic downgrade prohibited: "
        "native fingerprint authorization history must be preserved"
    )
