"""WCCR terminal secure session storage."""

from alembic import op

revision = "wccrterminal05"
down_revision = "wccrterminal04"
branch_labels = None
depends_on = None

DDL = ("\nCREATE TABLE wccr_terminal_session_challenges_v1 (\n    challenge_id TEXT PRIMARY KEY NOT NULL\n        CHECK(length(challenge_id)=36),\n    terminal_id INTEGER NOT NULL\n        REFERENCES wccr_terminals_v1(id)\n        ON DELETE RESTRICT,\n    key_id TEXT NOT NULL\n        REFERENCES wccr_terminal_device_keys_v1(key_id)\n        ON DELETE RESTRICT,\n    terminal_uid TEXT NOT NULL,\n    scanner_uid TEXT NOT NULL,\n    key_sha256 TEXT NOT NULL\n        CHECK(length(key_sha256)=64\n          AND key_sha256 NOT GLOB '*[^0-9a-f]*'),\n    nonce BLOB NOT NULL UNIQUE\n        CHECK(typeof(nonce)='blob' AND length(nonce)=32),\n    issued_at INTEGER NOT NULL\n        CHECK(typeof(issued_at)='integer' AND issued_at>0),\n    expires_at INTEGER NOT NULL\n        CHECK(typeof(expires_at)='integer'\n          AND expires_at=issued_at+60),\n    consumed_at INTEGER,\n    CHECK(\n        consumed_at IS NULL OR (\n            typeof(consumed_at)='integer'\n            AND consumed_at>=issued_at\n            AND consumed_at<expires_at\n        )\n    )\n)\n", "\nCREATE TABLE wccr_terminal_sessions_v1 (\n    session_id TEXT PRIMARY KEY NOT NULL\n        CHECK(length(session_id)=36),\n    challenge_id TEXT NOT NULL UNIQUE\n        REFERENCES wccr_terminal_session_challenges_v1(challenge_id)\n        ON DELETE RESTRICT,\n    terminal_id INTEGER NOT NULL\n        REFERENCES wccr_terminals_v1(id)\n        ON DELETE RESTRICT,\n    key_id TEXT NOT NULL\n        REFERENCES wccr_terminal_device_keys_v1(key_id)\n        ON DELETE RESTRICT,\n    terminal_uid TEXT NOT NULL,\n    scanner_uid TEXT NOT NULL,\n    key_sha256 TEXT NOT NULL\n        CHECK(length(key_sha256)=64\n          AND key_sha256 NOT GLOB '*[^0-9a-f]*'),\n    token_sha256 TEXT NOT NULL UNIQUE\n        CHECK(length(token_sha256)=64\n          AND token_sha256 NOT GLOB '*[^0-9a-f]*'),\n    issued_at INTEGER NOT NULL\n        CHECK(typeof(issued_at)='integer' AND issued_at>0),\n    expires_at INTEGER NOT NULL\n        CHECK(typeof(expires_at)='integer'\n          AND expires_at=issued_at+900),\n    revoked_at INTEGER,\n    CHECK(\n        revoked_at IS NULL OR (\n            typeof(revoked_at)='integer'\n            AND revoked_at>=issued_at\n        )\n    )\n)\n", "\nCREATE TABLE wccr_terminal_session_requests_v1 (\n    request_id TEXT PRIMARY KEY NOT NULL\n        CHECK(length(request_id)=36),\n    session_id TEXT NOT NULL\n        REFERENCES wccr_terminal_sessions_v1(session_id)\n        ON DELETE RESTRICT,\n    issued_at INTEGER NOT NULL\n        CHECK(typeof(issued_at)='integer' AND issued_at>0),\n    accepted_at INTEGER NOT NULL\n        CHECK(typeof(accepted_at)='integer' AND accepted_at>0),\n    CHECK(\n        issued_at>=accepted_at-30\n        AND issued_at<=accepted_at+5\n    )\n)\n", "\nCREATE TABLE wccr_terminal_session_clock_v1 (\n    id INTEGER PRIMARY KEY CHECK(id=1),\n    last_seen INTEGER NOT NULL\n        CHECK(typeof(last_seen)='integer' AND last_seen>=0)\n)\n", '\nCREATE UNIQUE INDEX uq_wccr_session_pending_v1\nON wccr_terminal_session_challenges_v1(terminal_id)\nWHERE consumed_at IS NULL\n', '\nCREATE UNIQUE INDEX uq_wccr_session_active_v1\nON wccr_terminal_sessions_v1(terminal_id)\nWHERE revoked_at IS NULL\n', '\nCREATE INDEX ix_wccr_session_challenge_expiry_v1\nON wccr_terminal_session_challenges_v1(expires_at)\n', '\nCREATE INDEX ix_wccr_session_expiry_v1\nON wccr_terminal_sessions_v1(expires_at)\n', '\nCREATE INDEX ix_wccr_session_request_session_v1\nON wccr_terminal_session_requests_v1(session_id)\n', "\n    CREATE TRIGGER wccr_session_challenge_binding_v1\n    BEFORE INSERT ON wccr_terminal_session_challenges_v1\n    WHEN NOT EXISTS (\n        SELECT 1\n        FROM wccr_terminals_v1 AS t\n        JOIN wccr_terminal_device_keys_v1 AS k\n          ON k.terminal_id=t.id\n        WHERE t.id=NEW.terminal_id\n          AND t.terminal_uid=NEW.terminal_uid\n          AND t.scanner_uid=NEW.scanner_uid\n          AND t.enabled=1\n          AND k.key_id=NEW.key_id\n          AND k.public_key_sha256=NEW.key_sha256\n          AND k.status='active'\n          AND k.revoked_at IS NULL\n    )\n    BEGIN\n        SELECT RAISE(ABORT,'Invalid session key binding');\n    END\n    ", "\n    CREATE TRIGGER wccr_session_key_binding_v1\n    BEFORE INSERT ON wccr_terminal_sessions_v1\n    WHEN NOT EXISTS (\n        SELECT 1\n        FROM wccr_terminals_v1 AS t\n        JOIN wccr_terminal_device_keys_v1 AS k\n          ON k.terminal_id=t.id\n        WHERE t.id=NEW.terminal_id\n          AND t.terminal_uid=NEW.terminal_uid\n          AND t.scanner_uid=NEW.scanner_uid\n          AND t.enabled=1\n          AND k.key_id=NEW.key_id\n          AND k.public_key_sha256=NEW.key_sha256\n          AND k.status='active'\n          AND k.revoked_at IS NULL\n    )\n    BEGIN\n        SELECT RAISE(ABORT,'Invalid session key binding');\n    END\n    ", "\nCREATE TRIGGER wccr_session_challenge_insert_v1\nBEFORE INSERT ON wccr_terminal_session_challenges_v1\nWHEN NEW.consumed_at IS NOT NULL\nBEGIN\n    SELECT RAISE(ABORT,'Challenge must start pending');\nEND\n", "\nCREATE TRIGGER wccr_session_challenge_identity_v1\nBEFORE UPDATE OF\n    challenge_id,terminal_id,key_id,terminal_uid,\n    scanner_uid,key_sha256,nonce,issued_at,expires_at\nON wccr_terminal_session_challenges_v1\nBEGIN\n    SELECT RAISE(ABORT,'Immutable session challenge');\nEND\n", "\nCREATE TRIGGER wccr_session_challenge_consumed_v1\nBEFORE UPDATE OF consumed_at\nON wccr_terminal_session_challenges_v1\nWHEN OLD.consumed_at IS NOT NULL\n  OR NEW.consumed_at IS NULL\nBEGIN\n    SELECT RAISE(ABORT,'Invalid challenge consumption');\nEND\n", "\nCREATE TRIGGER wccr_session_challenge_link_v1\nBEFORE INSERT ON wccr_terminal_sessions_v1\nWHEN NEW.revoked_at IS NOT NULL\n  OR NOT EXISTS (\n    SELECT 1\n    FROM wccr_terminal_session_challenges_v1 AS c\n    WHERE c.challenge_id=NEW.challenge_id\n      AND c.terminal_id=NEW.terminal_id\n      AND c.key_id=NEW.key_id\n      AND c.terminal_uid=NEW.terminal_uid\n      AND c.scanner_uid=NEW.scanner_uid\n      AND c.key_sha256=NEW.key_sha256\n      AND c.consumed_at IS NOT NULL\n      AND c.consumed_at=NEW.issued_at\n)\nBEGIN\n    SELECT RAISE(ABORT,'Invalid session challenge link');\nEND\n", "\nCREATE TRIGGER wccr_session_identity_v1\nBEFORE UPDATE OF\n    session_id,challenge_id,terminal_id,key_id,\n    terminal_uid,scanner_uid,key_sha256,\n    token_sha256,issued_at,expires_at\nON wccr_terminal_sessions_v1\nBEGIN\n    SELECT RAISE(ABORT,'Immutable terminal session');\nEND\n", "\nCREATE TRIGGER wccr_session_revocation_v1\nBEFORE UPDATE OF revoked_at\nON wccr_terminal_sessions_v1\nWHEN OLD.revoked_at IS NOT NULL\n  OR NEW.revoked_at IS NULL\nBEGIN\n    SELECT RAISE(ABORT,'Invalid session revocation');\nEND\n", "\nCREATE TRIGGER wccr_session_delete_v1\nBEFORE DELETE ON wccr_terminal_sessions_v1\nBEGIN\n    SELECT RAISE(ABORT,'Session deletion prohibited');\nEND\n", "\nCREATE TRIGGER wccr_session_request_binding_v1\nBEFORE INSERT ON wccr_terminal_session_requests_v1\nWHEN NOT EXISTS (\n    SELECT 1\n    FROM wccr_terminal_sessions_v1 AS s\n    JOIN wccr_terminals_v1 AS t\n      ON t.id=s.terminal_id\n    JOIN wccr_terminal_device_keys_v1 AS k\n      ON k.key_id=s.key_id\n     AND k.terminal_id=s.terminal_id\n    WHERE s.session_id=NEW.session_id\n      AND s.revoked_at IS NULL\n      AND s.issued_at<=NEW.accepted_at\n      AND NEW.accepted_at<s.expires_at\n      AND t.enabled=1\n      AND t.terminal_uid=s.terminal_uid\n      AND t.scanner_uid=s.scanner_uid\n      AND k.status='active'\n      AND k.revoked_at IS NULL\n      AND k.public_key_sha256=s.key_sha256\n)\nBEGIN\n    SELECT RAISE(ABORT,'Invalid session request binding');\nEND\n", "\nCREATE TRIGGER wccr_session_request_immutable_v1\nBEFORE UPDATE ON wccr_terminal_session_requests_v1\nBEGIN\n    SELECT RAISE(ABORT,'Immutable session request');\nEND\n", "\nCREATE TRIGGER wccr_session_request_delete_v1\nBEFORE DELETE ON wccr_terminal_session_requests_v1\nBEGIN\n    SELECT RAISE(ABORT,'Session request deletion prohibited');\nEND\n", "\nCREATE TRIGGER wccr_session_clock_guard_v1\nBEFORE UPDATE ON wccr_terminal_session_clock_v1\nWHEN NEW.id!=OLD.id OR NEW.last_seen<OLD.last_seen\nBEGIN\n    SELECT RAISE(ABORT,'Session clock rollback');\nEND\n", "\nCREATE TRIGGER wccr_session_clock_delete_v1\nBEFORE DELETE ON wccr_terminal_session_clock_v1\nBEGIN\n    SELECT RAISE(ABORT,'Session clock deletion prohibited');\nEND\n")


def upgrade():
    bind = op.get_bind()

    if bind.dialect.name != "sqlite":
        raise RuntimeError("Unsupported database")

    for statement in DDL:
        bind.exec_driver_sql(statement)

    bind.exec_driver_sql(
        "INSERT INTO wccr_terminal_session_clock_v1 "
        "(id,last_seen) VALUES (1,0)"
    )


def downgrade():
    bind = op.get_bind()

    if bind.dialect.name != "sqlite":
        raise RuntimeError("Unsupported database")

    tables = (
        "wccr_terminal_session_requests_v1",
        "wccr_terminal_sessions_v1",
        "wccr_terminal_session_challenges_v1",
    )

    for table in tables:
        count = bind.exec_driver_sql(
            "SELECT COUNT(*) FROM " + table
        ).scalar_one()

        if count != 0:
            raise RuntimeError(
                "Session history prevents downgrade"
            )

    clock = bind.exec_driver_sql(
        "SELECT id,last_seen "
        "FROM wccr_terminal_session_clock_v1"
    ).fetchall()

    if [tuple(row) for row in clock] != [(1,0)]:
        raise RuntimeError(
            "Session clock prevents downgrade"
        )

    for table in tables:
        bind.exec_driver_sql("DROP TABLE " + table)

    bind.exec_driver_sql(
        "DROP TABLE wccr_terminal_session_clock_v1"
    )
