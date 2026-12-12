CHALLENGES = "wccr_terminal_session_challenges_v1"
SESSIONS = "wccr_terminal_sessions_v1"
REQUESTS = "wccr_terminal_session_requests_v1"
CLOCK = "wccr_terminal_session_clock_v1"

CHALLENGE_SCHEMA = '''
CREATE TABLE wccr_terminal_session_challenges_v1 (
    challenge_id TEXT PRIMARY KEY NOT NULL
        CHECK(length(challenge_id)=36),
    terminal_id INTEGER NOT NULL
        REFERENCES wccr_terminals_v1(id)
        ON DELETE RESTRICT,
    key_id TEXT NOT NULL
        REFERENCES wccr_terminal_device_keys_v1(key_id)
        ON DELETE RESTRICT,
    terminal_uid TEXT NOT NULL,
    scanner_uid TEXT NOT NULL,
    key_sha256 TEXT NOT NULL
        CHECK(length(key_sha256)=64
          AND key_sha256 NOT GLOB '*[^0-9a-f]*'),
    nonce BLOB NOT NULL UNIQUE
        CHECK(typeof(nonce)='blob' AND length(nonce)=32),
    issued_at INTEGER NOT NULL
        CHECK(typeof(issued_at)='integer' AND issued_at>0),
    expires_at INTEGER NOT NULL
        CHECK(typeof(expires_at)='integer'
          AND expires_at=issued_at+60),
    consumed_at INTEGER,
    CHECK(
        consumed_at IS NULL OR (
            typeof(consumed_at)='integer'
            AND consumed_at>=issued_at
            AND consumed_at<expires_at
        )
    )
)
'''

SESSION_SCHEMA = '''
CREATE TABLE wccr_terminal_sessions_v1 (
    session_id TEXT PRIMARY KEY NOT NULL
        CHECK(length(session_id)=36),
    challenge_id TEXT NOT NULL UNIQUE
        REFERENCES wccr_terminal_session_challenges_v1(challenge_id)
        ON DELETE RESTRICT,
    terminal_id INTEGER NOT NULL
        REFERENCES wccr_terminals_v1(id)
        ON DELETE RESTRICT,
    key_id TEXT NOT NULL
        REFERENCES wccr_terminal_device_keys_v1(key_id)
        ON DELETE RESTRICT,
    terminal_uid TEXT NOT NULL,
    scanner_uid TEXT NOT NULL,
    key_sha256 TEXT NOT NULL
        CHECK(length(key_sha256)=64
          AND key_sha256 NOT GLOB '*[^0-9a-f]*'),
    token_sha256 TEXT NOT NULL UNIQUE
        CHECK(length(token_sha256)=64
          AND token_sha256 NOT GLOB '*[^0-9a-f]*'),
    issued_at INTEGER NOT NULL
        CHECK(typeof(issued_at)='integer' AND issued_at>0),
    expires_at INTEGER NOT NULL
        CHECK(typeof(expires_at)='integer'
          AND expires_at=issued_at+900),
    revoked_at INTEGER,
    CHECK(
        revoked_at IS NULL OR (
            typeof(revoked_at)='integer'
            AND revoked_at>=issued_at
        )
    )
)
'''

REQUEST_SCHEMA = '''
CREATE TABLE wccr_terminal_session_requests_v1 (
    request_id TEXT PRIMARY KEY NOT NULL
        CHECK(length(request_id)=36),
    session_id TEXT NOT NULL
        REFERENCES wccr_terminal_sessions_v1(session_id)
        ON DELETE RESTRICT,
    issued_at INTEGER NOT NULL
        CHECK(typeof(issued_at)='integer' AND issued_at>0),
    accepted_at INTEGER NOT NULL
        CHECK(typeof(accepted_at)='integer' AND accepted_at>0),
    CHECK(
        issued_at>=accepted_at-30
        AND issued_at<=accepted_at+5
    )
)
'''

CLOCK_SCHEMA = '''
CREATE TABLE wccr_terminal_session_clock_v1 (
    id INTEGER PRIMARY KEY CHECK(id=1),
    last_seen INTEGER NOT NULL
        CHECK(typeof(last_seen)='integer' AND last_seen>=0)
)
'''

CHALLENGE_INDEX = '''
CREATE UNIQUE INDEX uq_wccr_session_pending_v1
ON wccr_terminal_session_challenges_v1(terminal_id)
WHERE consumed_at IS NULL
'''

SESSION_INDEX = '''
CREATE UNIQUE INDEX uq_wccr_session_active_v1
ON wccr_terminal_sessions_v1(terminal_id)
WHERE revoked_at IS NULL
'''

CHALLENGE_EXPIRY_INDEX = '''
CREATE INDEX ix_wccr_session_challenge_expiry_v1
ON wccr_terminal_session_challenges_v1(expires_at)
'''

SESSION_EXPIRY_INDEX = '''
CREATE INDEX ix_wccr_session_expiry_v1
ON wccr_terminal_sessions_v1(expires_at)
'''

REQUEST_INDEX = '''
CREATE INDEX ix_wccr_session_request_session_v1
ON wccr_terminal_session_requests_v1(session_id)
'''

def binding(table, trigger):
    return f'''
    CREATE TRIGGER {trigger}
    BEFORE INSERT ON {table}
    WHEN NOT EXISTS (
        SELECT 1
        FROM wccr_terminals_v1 AS t
        JOIN wccr_terminal_device_keys_v1 AS k
          ON k.terminal_id=t.id
        WHERE t.id=NEW.terminal_id
          AND t.terminal_uid=NEW.terminal_uid
          AND t.scanner_uid=NEW.scanner_uid
          AND t.enabled=1
          AND k.key_id=NEW.key_id
          AND k.public_key_sha256=NEW.key_sha256
          AND k.status='active'
          AND k.revoked_at IS NULL
    )
    BEGIN
        SELECT RAISE(ABORT,'Invalid session key binding');
    END
    '''

CHALLENGE_BINDING = binding(
    CHALLENGES,
    "wccr_session_challenge_binding_v1"
)

SESSION_BINDING = binding(
    SESSIONS,
    "wccr_session_key_binding_v1"
)

CHALLENGE_INSERT_GUARD = '''
CREATE TRIGGER wccr_session_challenge_insert_v1
BEFORE INSERT ON wccr_terminal_session_challenges_v1
WHEN NEW.consumed_at IS NOT NULL
BEGIN
    SELECT RAISE(ABORT,'Challenge must start pending');
END
'''

CHALLENGE_IMMUTABLE = '''
CREATE TRIGGER wccr_session_challenge_identity_v1
BEFORE UPDATE OF
    challenge_id,terminal_id,key_id,terminal_uid,
    scanner_uid,key_sha256,nonce,issued_at,expires_at
ON wccr_terminal_session_challenges_v1
BEGIN
    SELECT RAISE(ABORT,'Immutable session challenge');
END
'''

CHALLENGE_CONSUMED = '''
CREATE TRIGGER wccr_session_challenge_consumed_v1
BEFORE UPDATE OF consumed_at
ON wccr_terminal_session_challenges_v1
WHEN OLD.consumed_at IS NOT NULL
  OR NEW.consumed_at IS NULL
BEGIN
    SELECT RAISE(ABORT,'Invalid challenge consumption');
END
'''

SESSION_CHALLENGE_BINDING = '''
CREATE TRIGGER wccr_session_challenge_link_v1
BEFORE INSERT ON wccr_terminal_sessions_v1
WHEN NEW.revoked_at IS NOT NULL
  OR NOT EXISTS (
    SELECT 1
    FROM wccr_terminal_session_challenges_v1 AS c
    WHERE c.challenge_id=NEW.challenge_id
      AND c.terminal_id=NEW.terminal_id
      AND c.key_id=NEW.key_id
      AND c.terminal_uid=NEW.terminal_uid
      AND c.scanner_uid=NEW.scanner_uid
      AND c.key_sha256=NEW.key_sha256
      AND c.consumed_at IS NOT NULL
      AND c.consumed_at=NEW.issued_at
)
BEGIN
    SELECT RAISE(ABORT,'Invalid session challenge link');
END
'''

SESSION_IMMUTABLE = '''
CREATE TRIGGER wccr_session_identity_v1
BEFORE UPDATE OF
    session_id,challenge_id,terminal_id,key_id,
    terminal_uid,scanner_uid,key_sha256,
    token_sha256,issued_at,expires_at
ON wccr_terminal_sessions_v1
BEGIN
    SELECT RAISE(ABORT,'Immutable terminal session');
END
'''

SESSION_REVOCATION = '''
CREATE TRIGGER wccr_session_revocation_v1
BEFORE UPDATE OF revoked_at
ON wccr_terminal_sessions_v1
WHEN OLD.revoked_at IS NOT NULL
  OR NEW.revoked_at IS NULL
BEGIN
    SELECT RAISE(ABORT,'Invalid session revocation');
END
'''

SESSION_DELETE = '''
CREATE TRIGGER wccr_session_delete_v1
BEFORE DELETE ON wccr_terminal_sessions_v1
BEGIN
    SELECT RAISE(ABORT,'Session deletion prohibited');
END
'''

REQUEST_BINDING = '''
CREATE TRIGGER wccr_session_request_binding_v1
BEFORE INSERT ON wccr_terminal_session_requests_v1
WHEN NOT EXISTS (
    SELECT 1
    FROM wccr_terminal_sessions_v1 AS s
    JOIN wccr_terminals_v1 AS t
      ON t.id=s.terminal_id
    JOIN wccr_terminal_device_keys_v1 AS k
      ON k.key_id=s.key_id
     AND k.terminal_id=s.terminal_id
    WHERE s.session_id=NEW.session_id
      AND s.revoked_at IS NULL
      AND s.issued_at<=NEW.accepted_at
      AND NEW.accepted_at<s.expires_at
      AND t.enabled=1
      AND t.terminal_uid=s.terminal_uid
      AND t.scanner_uid=s.scanner_uid
      AND k.status='active'
      AND k.revoked_at IS NULL
      AND k.public_key_sha256=s.key_sha256
)
BEGIN
    SELECT RAISE(ABORT,'Invalid session request binding');
END
'''

REQUEST_IMMUTABLE = '''
CREATE TRIGGER wccr_session_request_immutable_v1
BEFORE UPDATE ON wccr_terminal_session_requests_v1
BEGIN
    SELECT RAISE(ABORT,'Immutable session request');
END
'''

REQUEST_DELETE = '''
CREATE TRIGGER wccr_session_request_delete_v1
BEFORE DELETE ON wccr_terminal_session_requests_v1
BEGIN
    SELECT RAISE(ABORT,'Session request deletion prohibited');
END
'''

CLOCK_GUARD = '''
CREATE TRIGGER wccr_session_clock_guard_v1
BEFORE UPDATE ON wccr_terminal_session_clock_v1
WHEN NEW.id!=OLD.id OR NEW.last_seen<OLD.last_seen
BEGIN
    SELECT RAISE(ABORT,'Session clock rollback');
END
'''

CLOCK_DELETE = '''
CREATE TRIGGER wccr_session_clock_delete_v1
BEFORE DELETE ON wccr_terminal_session_clock_v1
BEGIN
    SELECT RAISE(ABORT,'Session clock deletion prohibited');
END
'''

DDL = (
    CHALLENGE_SCHEMA,
    SESSION_SCHEMA,
    REQUEST_SCHEMA,
    CLOCK_SCHEMA,
    CHALLENGE_INDEX,
    SESSION_INDEX,
    CHALLENGE_EXPIRY_INDEX,
    SESSION_EXPIRY_INDEX,
    REQUEST_INDEX,
    CHALLENGE_BINDING,
    SESSION_BINDING,
    CHALLENGE_INSERT_GUARD,
    CHALLENGE_IMMUTABLE,
    CHALLENGE_CONSUMED,
    SESSION_CHALLENGE_BINDING,
    SESSION_IMMUTABLE,
    SESSION_REVOCATION,
    SESSION_DELETE,
    REQUEST_BINDING,
    REQUEST_IMMUTABLE,
    REQUEST_DELETE,
    CLOCK_GUARD,
    CLOCK_DELETE,
)

def install_isolated_schema(conn):
    if conn.in_transaction:
        raise RuntimeError("Unexpected existing transaction")

    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA recursive_triggers=ON")

    if conn.execute("PRAGMA foreign_keys").fetchone()[0]!=1:
        raise RuntimeError("Foreign keys unavailable")

    if conn.execute("PRAGMA recursive_triggers").fetchone()[0]!=1:
        raise RuntimeError("Recursive triggers unavailable")

    conn.execute("BEGIN IMMEDIATE")

    try:
        for statement in DDL:
            conn.execute(statement)

        conn.execute(
            "INSERT INTO wccr_terminal_session_clock_v1 "
            "(id,last_seen) VALUES (1,0)"
        )

        conn.commit()

    except Exception:
        conn.rollback()
        raise
