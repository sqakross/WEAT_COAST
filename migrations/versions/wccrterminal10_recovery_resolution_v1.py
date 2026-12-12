"""Terminal recovery resolution.

Revision ID: wccrterminal10
Revises: wccrterminal09
"""

from alembic import op
from collections import Counter

revision = "wccrterminal10"
down_revision = "wccrterminal09"
branch_labels = None
depends_on = None

TABLE = 'wccr_terminal_enrollment_intent_v1'
STATE_TRIGGER = 'terminal_intent_state_guard_v1'
BINDING_TRIGGER = 'terminal_intent_binding_guard_v1'
ORIGINAL_TABLE = 'CREATE TABLE wccr_terminal_enrollment_intent_v1 (\n            id INTEGER PRIMARY KEY,\n            terminal_id INTEGER NOT NULL\n                REFERENCES wccr_terminals_v1(id),\n            user_id INTEGER NOT NULL\n                REFERENCES "user"(id),\n            actor_id INTEGER NOT NULL\n                REFERENCES "user"(id),\n            finger_slot INTEGER NOT NULL\n                CHECK(finger_slot IN (1,2)),\n            reason TEXT NOT NULL\n                CHECK(length(reason) BETWEEN 1 AND 500),\n            state TEXT NOT NULL DEFAULT \'queued\'\n                CHECK(state IN (\n                    \'queued\',\n                    \'reserved\',\n                    \'completed\',\n                    \'recovery_required\',\n                    \'cancelled\'\n                )),\n            binding_id INTEGER UNIQUE\n                REFERENCES wccr_terminal_fingerprint_v1(id),\n            created_at TEXT NOT NULL,\n            updated_at TEXT NOT NULL,\n            CHECK(\n                (state IN (\'queued\',\'cancelled\')\n                    AND binding_id IS NULL)\n                OR\n                (state IN (\n                    \'reserved\',\n                    \'completed\',\n                    \'recovery_required\'\n                ) AND binding_id IS NOT NULL)\n            )\n        )'
ORIGINAL_STATE = "CREATE TRIGGER terminal_intent_state_guard_v1\n        BEFORE UPDATE\n        ON wccr_terminal_enrollment_intent_v1\n        WHEN NOT (\n            (OLD.state='queued'\n                AND NEW.state IN ('reserved','cancelled'))\n            OR\n            (OLD.state='reserved'\n                AND NEW.state IN (\n                    'completed','recovery_required'\n                ))\n        )\n        BEGIN\n            SELECT RAISE(ABORT,'Invalid intent transition');\n        END"
ORIGINAL_BINDING = "CREATE TRIGGER terminal_intent_binding_guard_v1\n        BEFORE UPDATE\n        ON wccr_terminal_enrollment_intent_v1\n        WHEN NEW.binding_id IS NOT NULL\n          AND NOT EXISTS (\n              SELECT 1\n              FROM wccr_terminal_fingerprint_v1 f\n              WHERE f.id=NEW.binding_id\n                AND f.terminal_id=NEW.terminal_id\n                AND f.user_id=NEW.user_id\n                AND f.created_by=NEW.actor_id\n                AND f.finger_slot=NEW.finger_slot\n                AND (\n                    (NEW.state='reserved'\n                        AND f.state='pending')\n                    OR\n                    (NEW.state='completed'\n                        AND f.state='active')\n                    OR\n                    (NEW.state='recovery_required'\n                        AND f.state='recovery_required')\n                )\n          )\n        BEGIN\n            SELECT RAISE(ABORT,'Binding mismatch');\n        END"
NEW_TABLE = 'CREATE TABLE wccr_terminal_enrollment_intent_v1 (\n            id INTEGER PRIMARY KEY,\n            terminal_id INTEGER NOT NULL\n                REFERENCES wccr_terminals_v1(id),\n            user_id INTEGER NOT NULL\n                REFERENCES "user"(id),\n            actor_id INTEGER NOT NULL\n                REFERENCES "user"(id),\n            finger_slot INTEGER NOT NULL\n                CHECK(finger_slot IN (1,2)),\n            reason TEXT NOT NULL\n                CHECK(length(reason) BETWEEN 1 AND 500),\n            state TEXT NOT NULL DEFAULT \'queued\'\n                CHECK(state IN (\n                    \'queued\',\n                    \'reserved\',\n                    \'completed\',\n                    \'recovery_required\',\'recovery_resolved\',\'cancelled\'\n                )),\n            binding_id INTEGER UNIQUE\n                REFERENCES wccr_terminal_fingerprint_v1(id),\n            created_at TEXT NOT NULL,\n            updated_at TEXT NOT NULL,\n            CHECK(\n                (state IN (\'queued\',\'cancelled\')\n                    AND binding_id IS NULL)\n                OR\n                (state IN (\n                    \'reserved\',\n                    \'completed\',\'recovery_required\',\'recovery_resolved\') AND binding_id IS NOT NULL)\n            )\n        )'
NEW_STATE = "CREATE TRIGGER terminal_intent_state_guard_v1\n        BEFORE UPDATE\n        ON wccr_terminal_enrollment_intent_v1\n        WHEN NOT (\n            (OLD.state='recovery_required'\n             AND NEW.state='recovery_resolved')\n            OR\n        \n            (OLD.state='queued'\n                AND NEW.state IN ('reserved','cancelled'))\n            OR\n            (OLD.state='reserved'\n                AND NEW.state IN (\n                    'completed','recovery_required'\n                ))\n        )\n        BEGIN\n            SELECT RAISE(ABORT,'Invalid intent transition');\n        END"
NEW_BINDING = "CREATE TRIGGER terminal_intent_binding_guard_v1\n        BEFORE UPDATE\n        ON wccr_terminal_enrollment_intent_v1\n        WHEN NEW.binding_id IS NOT NULL\n          AND NOT EXISTS (\n              SELECT 1\n              FROM wccr_terminal_fingerprint_v1 f\n              WHERE f.id=NEW.binding_id\n                AND f.terminal_id=NEW.terminal_id\n                AND f.user_id=NEW.user_id\n                AND f.created_by=NEW.actor_id\n                AND f.finger_slot=NEW.finger_slot\n                AND (\n            (NEW.state='recovery_resolved'\n             AND f.state='revoked')\n            OR\n            (NEW.state='reserved'\n                        AND f.state='pending')\n                    OR\n                    (NEW.state='completed'\n                        AND f.state='active')\n                    OR\n                    (NEW.state='recovery_required'\n                        AND f.state='recovery_required')\n                )\n          )\n        BEGIN\n            SELECT RAISE(ABORT,'Binding mismatch');\n        END"


def _rows(conn, sql, params=()):
    return conn.exec_driver_sql(sql, params).fetchall()


def _schema(conn, name):
    rows = _rows(
        conn,
        "SELECT sql FROM sqlite_master WHERE name=?",
        (name,)
    )
    if len(rows) != 1:
        raise RuntimeError("Missing schema: " + name)
    return rows[0][0]


def _foreign_keys(conn):
    return Counter(
        tuple(row)
        for row in _rows(conn, "PRAGMA foreign_key_check")
    )


def _normalize(sql):
    return " ".join(sql.replace('"', '').split())


def _snapshot(conn):
    return {
        (row[0], row[1], row[2]): row[3]
        for row in _rows(
            conn,
            "SELECT type,name,tbl_name,sql "
            "FROM sqlite_master "
            "WHERE name NOT LIKE 'sqlite_%'"
        )
    }


def _rebuild(conn, reverse=False):

    # This migration requires a controlled maintenance
    # connection with foreign_keys disabled before BEGIN.
    # Never silently disable FK enforcement in a transaction.

    if _rows(conn, "PRAGMA foreign_keys")[0][0] != 0:
        raise RuntimeError(
            "Controlled migration connection required"
        )

    baseline = _foreign_keys(conn)

    if any(
        str(row[0]).startswith("wccr_terminal")
        or str(row[2]).startswith("wccr_terminal")
        for row in baseline
    ):
        raise RuntimeError("Terminal FK violation")

    if reverse:
        expected = NEW_TABLE
        expected_state = NEW_STATE
        expected_binding = NEW_BINDING
        desired = ORIGINAL_TABLE
        state_sql = ORIGINAL_STATE
        binding_sql = ORIGINAL_BINDING

        if _rows(
            conn,
            "SELECT 1 FROM " + TABLE +
            " WHERE state='recovery_resolved' LIMIT 1"
        ):
            raise RuntimeError(
                "Downgrade would lose recovery history"
            )
    else:
        expected = ORIGINAL_TABLE
        expected_state = ORIGINAL_STATE
        expected_binding = ORIGINAL_BINDING
        desired = NEW_TABLE
        state_sql = NEW_STATE
        binding_sql = NEW_BINDING

    for name, sql in (
        (TABLE, expected),
        (STATE_TRIGGER, expected_state),
        (BINDING_TRIGGER, expected_binding),
    ):
        if _normalize(_schema(conn, name)) != _normalize(sql):
            raise RuntimeError("Schema checkpoint: " + name)

    before = _rows(
        conn, "SELECT * FROM " + TABLE + " ORDER BY id"
    )

    fingerprint_before = _rows(
        conn,
        "SELECT * FROM wccr_terminal_fingerprint_v1 "
        "ORDER BY id"
    )

    original_schema = _snapshot(conn)

    objects = _rows(
        conn,
        "SELECT type,name,sql FROM sqlite_master "
        "WHERE tbl_name=? "
        "AND type IN ('index','trigger') "
        "AND sql IS NOT NULL ORDER BY type,name",
        (TABLE,)
    )

    temp = TABLE + "_migration_new"

    if _rows(
        conn,
        "SELECT name FROM sqlite_master WHERE name=?",
        (temp,)
    ):
        raise RuntimeError("Temporary table already exists")

    import re

    create_sql, n = re.subn(
        r'(?i:CREATE TABLE)\s+"?'
        + TABLE + r'"?',
        "CREATE TABLE " + temp,
        desired,
        count=1
    )

    if n != 1:
        raise RuntimeError("Invalid CREATE TABLE anchor")

    conn.exec_driver_sql(create_sql)

    conn.exec_driver_sql(
        "INSERT INTO " + temp +
        " SELECT * FROM " + TABLE
    )

    conn.exec_driver_sql("DROP TABLE " + TABLE)

    conn.exec_driver_sql(
        "ALTER TABLE " + temp + " RENAME TO " + TABLE
    )

    for kind, name, sql in objects:
        if name == STATE_TRIGGER:
            sql = state_sql
        elif name == BINDING_TRIGGER:
            sql = binding_sql

        conn.exec_driver_sql(sql)

    if _rows(
        conn, "SELECT * FROM " + TABLE + " ORDER BY id"
    ) != before:
        raise RuntimeError("Enrollment history changed")

    if _rows(
        conn,
        "SELECT * FROM wccr_terminal_fingerprint_v1 "
        "ORDER BY id"
    ) != fingerprint_before:
        raise RuntimeError("Fingerprint history changed")

    current_schema = _snapshot(conn)

    if set(current_schema) != set(original_schema):
        raise RuntimeError("Schema objects changed")

    allowed = {TABLE, STATE_TRIGGER, BINDING_TRIGGER}

    for key, sql in original_schema.items():
        if key[1] not in allowed:
            if current_schema[key] != sql:
                raise RuntimeError(
                    "Unrelated schema changed: " + key[1]
                )

    if _foreign_keys(conn) != baseline:
        raise RuntimeError("Foreign key baseline changed")

    if _rows(conn, "PRAGMA integrity_check") != [("ok",)]:
        raise RuntimeError("Database integrity failure")


def upgrade():
    _rebuild(op.get_bind(), reverse=False)


def downgrade():
    _rebuild(op.get_bind(), reverse=True)
