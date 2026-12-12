"""WCCR signed scanner inventory storage."""

from alembic import op

revision = "wccrterminal13"
down_revision = "wccrterminal12"
branch_labels = None
depends_on = None

STATEMENTS = ('\nCREATE TABLE wccr_terminal_scanner_inventory_v1 (\n    terminal_id INTEGER PRIMARY KEY,\n    terminal_uid TEXT NOT NULL,\n    scanner_uid TEXT NOT NULL,\n    key_id TEXT NOT NULL,\n    session_id TEXT NOT NULL,\n    request_id TEXT NOT NULL UNIQUE,\n    captured_at INTEGER NOT NULL,\n    issued_at INTEGER NOT NULL,\n    accepted_at INTEGER NOT NULL,\n    physical_count INTEGER NOT NULL,\n    inventory_json TEXT NOT NULL,\n    payload_sha256 TEXT NOT NULL,\n\n    CHECK (terminal_id > 0),\n    CHECK (captured_at > 0),\n    CHECK (captured_at <= issued_at),\n    CHECK (issued_at <= accepted_at),\n    CHECK (accepted_at - captured_at <= 30),\n    CHECK (physical_count BETWEEN 0 AND 256),\n    CHECK (length(payload_sha256) = 64),\n\n    FOREIGN KEY (terminal_id)\n        REFERENCES wccr_terminals_v1(id),\n\n    FOREIGN KEY (key_id)\n        REFERENCES wccr_terminal_device_keys_v1(key_id)\n)\n', "\nCREATE TRIGGER wccr_scanner_inventory_update_guard_v1\nBEFORE UPDATE ON wccr_terminal_scanner_inventory_v1\nBEGIN\n    SELECT CASE WHEN\n        NEW.terminal_id != OLD.terminal_id\n        OR NEW.accepted_at < OLD.accepted_at\n        OR NEW.captured_at < OLD.captured_at\n        OR NEW.request_id = OLD.request_id\n    THEN RAISE(ABORT, 'Invalid inventory replacement')\n    END;\nEND\n")

def upgrade():
    for statement in STATEMENTS:
        op.execute(statement)

def downgrade():
    raise RuntimeError("Inventory downgrade requires controlled recovery")
