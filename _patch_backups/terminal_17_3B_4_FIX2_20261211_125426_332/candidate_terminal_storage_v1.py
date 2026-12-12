"""WCCR Terminal Storage V1.

Staged storage foundation.
Not connected to production routes or database.
Authorization must be enforced by the future service layer.
"""

import sqlite3


SCHEMA = (
    """
    CREATE TABLE wccr_terminals_v1 (
        id INTEGER PRIMARY KEY,
        terminal_uid TEXT NOT NULL UNIQUE
            CHECK(length(trim(terminal_uid)) > 0),
        display_name TEXT NOT NULL
            CHECK(length(trim(display_name)) > 0),
        scanner_uid TEXT NOT NULL UNIQUE
            CHECK(length(trim(scanner_uid)) > 0),
        enabled INTEGER NOT NULL DEFAULT 0
            CHECK(enabled IN (0, 1)),
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,

    """
    CREATE TABLE wccr_terminal_employee_policy_v1 (
        user_id INTEGER PRIMARY KEY
            REFERENCES "user"(id) ON DELETE RESTRICT,
        enabled INTEGER NOT NULL DEFAULT 0
            CHECK(enabled IN (0, 1)),
        enrollment_allowed INTEGER NOT NULL DEFAULT 0
            CHECK(enrollment_allowed IN (0, 1)),
        replacement_allowed INTEGER NOT NULL DEFAULT 0
            CHECK(replacement_allowed IN (0, 1)),
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,

    """
    CREATE TABLE wccr_terminal_fingerprint_v1 (
        id INTEGER PRIMARY KEY,
        terminal_id INTEGER NOT NULL
            REFERENCES wccr_terminals_v1(id)
            ON DELETE RESTRICT,
        user_id INTEGER NOT NULL
            REFERENCES "user"(id) ON DELETE RESTRICT,
        fingerprint_id INTEGER NOT NULL
            CHECK(fingerprint_id BETWEEN 1 AND 65534),
        finger_slot INTEGER NOT NULL
            CHECK(finger_slot IN (1, 2)),
        state TEXT NOT NULL DEFAULT 'pending'
            CHECK(state IN (
                'pending',
                'active',
                'recovery_required',
                'revoked'
            )),
        created_by INTEGER NOT NULL
            REFERENCES "user"(id) ON DELETE RESTRICT,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        verified_at TEXT,
        revoked_at TEXT,
        CHECK(
            state != 'active'
            OR verified_at IS NOT NULL
        ),
        CHECK(
            state != 'revoked'
            OR revoked_at IS NOT NULL
        )
    )
    """,

    """
    CREATE UNIQUE INDEX uq_wccr_terminal_fingerprint_v1
    ON wccr_terminal_fingerprint_v1(
        terminal_id, fingerprint_id
    )
    WHERE state != 'revoked'
    """,

    """
    CREATE UNIQUE INDEX uq_wccr_terminal_employee_slot_v1
    ON wccr_terminal_fingerprint_v1(
        user_id, finger_slot
    )
    WHERE state != 'revoked'
    """,

    """
    CREATE INDEX ix_wccr_terminal_fingerprint_user_v1
    ON wccr_terminal_fingerprint_v1(user_id)
    """,

    """
    CREATE TABLE wccr_terminal_audit_v1 (
        id INTEGER PRIMARY KEY,
        terminal_id INTEGER
            REFERENCES wccr_terminals_v1(id)
            ON DELETE RESTRICT,
        actor_user_id INTEGER NOT NULL
            REFERENCES "user"(id) ON DELETE RESTRICT,
        target_user_id INTEGER
            REFERENCES "user"(id) ON DELETE RESTRICT,
        action TEXT NOT NULL
            CHECK(length(trim(action)) > 0),
        reason TEXT NOT NULL
            CHECK(length(trim(reason)) > 0),
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,

    """
    CREATE TRIGGER wccr_terminal_binding_identity_guard_v1
    BEFORE UPDATE OF
        terminal_id, user_id, fingerprint_id, finger_slot,
        created_by, created_at
    ON wccr_terminal_fingerprint_v1
    BEGIN
        SELECT RAISE(
            ABORT, 'Fingerprint binding identity is immutable'
        );
    END
    """,

    """
    CREATE TRIGGER wccr_terminal_binding_state_guard_v1
    BEFORE UPDATE OF state
    ON wccr_terminal_fingerprint_v1
    WHEN NOT (
        OLD.state = NEW.state
        OR (
            OLD.state = 'pending'
            AND NEW.state IN (
                'active', 'recovery_required', 'revoked'
            )
        )
        OR (
            OLD.state = 'recovery_required'
            AND NEW.state IN ('active', 'revoked')
        )
        OR (
            OLD.state = 'active'
            AND NEW.state IN ('recovery_required', 'revoked')
        )
    )
    BEGIN
        SELECT RAISE(
            ABORT, 'Invalid fingerprint state transition'
        );
    END
    """,

    """
    CREATE TRIGGER wccr_terminal_binding_delete_guard_v1
    BEFORE DELETE ON wccr_terminal_fingerprint_v1
    BEGIN
        SELECT RAISE(
            ABORT, 'Fingerprint bindings must be revoked'
        );
    END
    """,

    """
    CREATE TRIGGER wccr_terminal_audit_update_guard_v1
    BEFORE UPDATE ON wccr_terminal_audit_v1
    BEGIN
        SELECT RAISE(ABORT, 'Audit records are immutable');
    END
    """,

    """
    CREATE TRIGGER wccr_terminal_audit_delete_guard_v1
    BEFORE DELETE ON wccr_terminal_audit_v1
    BEGIN
        SELECT RAISE(ABORT, 'Audit records cannot be deleted');
    END
    """
)


def install_isolated_schema(connection):
    """Install only into a caller-supplied SQLite connection.

    No production connection is opened by this module.
    Caller owns the transaction.
    """

    enabled = connection.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0]

    if enabled != 1:
        raise RuntimeError("Foreign keys must be enabled")

    for statement in SCHEMA:
        connection.execute(statement)


def resolve_fingerprint(connection, terminal_uid, fingerprint_id):
    """Resolve only an active binding on an enabled terminal.

    This is a storage lookup, not proof of biometric identity.
    Future API must authenticate terminal and verify its request.
    """

    if not isinstance(terminal_uid, str):
        return None

    if type(fingerprint_id) is not int:
        return None

    if not 1 <= fingerprint_id <= 65534:
        return None

    row = connection.execute(
        """
        SELECT f.user_id
        FROM wccr_terminal_fingerprint_v1 AS f
        JOIN wccr_terminals_v1 AS t
            ON t.id = f.terminal_id
        JOIN wccr_terminal_employee_policy_v1 AS p
            ON p.user_id = f.user_id
        JOIN "user" AS u
            ON u.id = f.user_id
        WHERE t.terminal_uid = ?
          AND f.fingerprint_id = ?
          AND f.state = 'active'
          AND f.verified_at IS NOT NULL
          AND t.enabled = 1
          AND p.enabled = 1
          AND u.employee_time_tracking_enabled = 1
          -- WCCR_EMPLOYEE_DELETE_LOOKUP_GUARD_V1
          AND NOT EXISTS (
              SELECT 1
              FROM wccr_terminal_employee_delete_v1 AS ed
              JOIN wccr_terminal_maintenance_approval_v1 AS ma
                ON ma.approval_id = ed.approval_id
              WHERE ed.user_id = f.user_id
                AND ma.state IN (
                    'approved',
                    'dispatched',
                    'recovery_required'
                )
          )
        """,
        (terminal_uid, fingerprint_id)
    ).fetchone()

    return None if row is None else int(row[0])


def self_test():
    db = sqlite3.connect(":memory:")
    db.execute("PRAGMA foreign_keys = ON")

    count = 0

    def check(condition, label):
        nonlocal count

        if not condition:
            raise AssertionError(label)

        count += 1
        print("PASS:", label)

    def reject(sql, params, label):
        try:
            db.execute(sql, params)
        except sqlite3.IntegrityError:
            check(True, label)
        else:
            raise AssertionError(
                "Unexpected acceptance: " + label
            )

    db.execute(
        """
        CREATE TABLE "user" (
            id INTEGER PRIMARY KEY,
            username TEXT NOT NULL UNIQUE,
            employee_time_tracking_enabled INTEGER NOT NULL
        )
        """
    )

    db.executemany(
        'INSERT INTO "user" VALUES (?, ?, ?)',
        [
            (1, "ADMIN", 1),
            (75, "EMPLOYEE_A", 1),
            (76, "EMPLOYEE_B", 1),
        ]
    )

    install_isolated_schema(db)

    check(True, "Isolated schema installed")

    db.execute(
        """
        INSERT INTO wccr_terminals_v1(
            id, terminal_uid, display_name, scanner_uid
        ) VALUES (1, 'TERMINAL-A', 'Office', 'SCANNER-A')
        """
    )

    check(
        db.execute(
            "SELECT enabled FROM wccr_terminals_v1"
        ).fetchone()[0] == 0,
        "New terminal disabled by default"
    )

    reject(
        """
        INSERT INTO wccr_terminals_v1(
            terminal_uid, display_name, scanner_uid
        ) VALUES (?, ?, ?)
        """,
        ("TERMINAL-A", "Duplicate", "SCANNER-B"),
        "Duplicate terminal identity rejected"
    )

    reject(
        """
        INSERT INTO wccr_terminals_v1(
            terminal_uid, display_name, scanner_uid
        ) VALUES (?, ?, ?)
        """,
        ("TERMINAL-B", "Duplicate", "SCANNER-A"),
        "Duplicate scanner identity rejected"
    )

    db.executemany(
        """
        INSERT INTO wccr_terminal_employee_policy_v1(user_id)
        VALUES (?)
        """,
        [(75,), (76,)]
    )

    check(
        db.execute(
            """
            SELECT enabled, enrollment_allowed,
                   replacement_allowed
            FROM wccr_terminal_employee_policy_v1
            WHERE user_id = 75
            """
        ).fetchone() == (0, 0, 0),
        "Employee permissions denied by default"
    )

    insert = """
        INSERT INTO wccr_terminal_fingerprint_v1(
            terminal_id, user_id, fingerprint_id,
            finger_slot, created_by
        ) VALUES (?, ?, ?, ?, ?)
    """

    db.execute(insert, (1, 75, 1, 1, 1))
    db.execute(insert, (1, 75, 3, 2, 1))
    db.execute(insert, (1, 76, 2, 1, 1))

    check(
        db.execute(
            """
            SELECT COUNT(*)
            FROM wccr_terminal_fingerprint_v1
            WHERE user_id = 75
            """
        ).fetchone()[0] == 2,
        "Two fingerprints per employee supported"
    )

    reject(
        insert, (1, 75, 4, 3, 1),
        "Third fingerprint slot rejected"
    )

    reject(
        insert, (1, 75, 4, 1, 1),
        "Duplicate employee slot rejected"
    )

    reject(
        insert, (1, 76, 1, 2, 1),
        "Cross-employee fingerprint assignment rejected"
    )

    reject(
        insert, (1, 999, 5, 1, 1),
        "Unknown ERP employee rejected"
    )

    reject(
        insert, (999, 76, 5, 2, 1),
        "Unknown terminal rejected"
    )

    reject(
        insert, (1, 76, 0, 2, 1),
        "Fingerprint zero rejected"
    )

    reject(
        insert, (1, 76, 65535, 2, 1),
        "Reserved fingerprint ID rejected"
    )

    reject(
        insert, (1, 76, 5, 2, 999),
        "Unknown administrative actor rejected"
    )

    db.execute(
        "UPDATE wccr_terminals_v1 SET enabled = 1"
    )

    db.execute(
        """
        UPDATE wccr_terminal_employee_policy_v1
        SET enabled = 1
        """
    )

    check(
        resolve_fingerprint(db, "TERMINAL-A", 1) is None,
        "Pending fingerprint cannot authenticate"
    )

    reject(
        """
        UPDATE wccr_terminal_fingerprint_v1
        SET state = 'active'
        WHERE fingerprint_id = 1
        """,
        (),
        "Activation without verification timestamp rejected"
    )

    db.execute(
        """
        UPDATE wccr_terminal_fingerprint_v1
        SET state = 'active',
            verified_at = CURRENT_TIMESTAMP
        """
    )

    check(
        resolve_fingerprint(db, "TERMINAL-A", 1) == 75,
        "First fingerprint resolves to ERP employee"
    )

    check(
        resolve_fingerprint(db, "TERMINAL-A", 3) == 75,
        "Second fingerprint resolves to same employee"
    )

    check(
        resolve_fingerprint(db, "TERMINAL-A", 2) == 76,
        "Other employee remains separate"
    )

    check(
        resolve_fingerprint(db, "TERMINAL-B", 1) is None,
        "Unknown terminal denied"
    )

    check(
        resolve_fingerprint(db, "TERMINAL-A", 99) is None,
        "Unknown fingerprint denied"
    )

    check(
        resolve_fingerprint(db, "TERMINAL-A", "0001") is None,
        "Invalid fingerprint type denied"
    )

    db.execute(
        """
        UPDATE wccr_terminal_fingerprint_v1
        SET state = 'recovery_required'
        WHERE fingerprint_id = 3
        """
    )

    check(
        resolve_fingerprint(db, "TERMINAL-A", 3) is None,
        "Uncertain registration cannot authenticate"
    )

    check(
        resolve_fingerprint(db, "TERMINAL-A", 1) == 75,
        "Other verified finger remains usable"
    )

    reject(
        """
        UPDATE wccr_terminal_fingerprint_v1
        SET user_id = 76
        WHERE fingerprint_id = 3
        """,
        (),
        "Existing binding cannot change owner"
    )

    reject(
        """
        UPDATE wccr_terminal_fingerprint_v1
        SET fingerprint_id = 5
        WHERE fingerprint_id = 3
        """,
        (),
        "Existing fingerprint ID is immutable"
    )

    reject(
        """
        DELETE FROM wccr_terminal_fingerprint_v1
        WHERE fingerprint_id = 3
        """,
        (),
        "Direct binding deletion rejected"
    )

    db.execute(
        """
        UPDATE wccr_terminal_fingerprint_v1
        SET state = 'revoked',
            revoked_at = CURRENT_TIMESTAMP
        WHERE fingerprint_id = 3
        """
    )

    check(
        resolve_fingerprint(db, "TERMINAL-A", 3) is None,
        "Revoked fingerprint denied"
    )

    reject(
        """
        UPDATE wccr_terminal_fingerprint_v1
        SET state = 'active'
        WHERE fingerprint_id = 3
        """,
        (),
        "Revoked binding cannot reactivate"
    )

    db.execute(insert, (1, 75, 4, 2, 1))

    check(
        resolve_fingerprint(db, "TERMINAL-A", 4) is None,
        "Replacement starts inactive"
    )

    db.execute(
        """
        UPDATE wccr_terminal_employee_policy_v1
        SET enabled = 0 WHERE user_id = 75
        """
    )

    check(
        resolve_fingerprint(db, "TERMINAL-A", 1) is None,
        "Employee terminal access disabled immediately"
    )

    check(
        resolve_fingerprint(db, "TERMINAL-A", 2) == 76,
        "Other employee access unaffected"
    )

    db.execute(
        """
        UPDATE "user"
        SET employee_time_tracking_enabled = 0
        WHERE id = 76
        """
    )

    check(
        resolve_fingerprint(db, "TERMINAL-A", 2) is None,
        "Existing ERP Time Tracking OFF respected"
    )

    db.execute(
        """
        UPDATE "user"
        SET employee_time_tracking_enabled = 1
        WHERE id = 76
        """
    )

    db.execute(
        "UPDATE wccr_terminals_v1 SET enabled = 0"
    )

    check(
        resolve_fingerprint(db, "TERMINAL-A", 2) is None,
        "Disabled terminal denies authentication"
    )

    db.execute(
        """
        INSERT INTO wccr_terminal_audit_v1(
            terminal_id, actor_user_id,
            target_user_id, action, reason
        ) VALUES (
            1, 1, 75, 'test_enrollment',
            'Isolated test'
        )
        """
    )

    reject(
        """
        UPDATE wccr_terminal_audit_v1
        SET reason = 'changed'
        """,
        (),
        "Audit modification rejected"
    )

    reject(
        "DELETE FROM wccr_terminal_audit_v1",
        (),
        "Audit deletion rejected"
    )

    check(
        not db.execute(
            "PRAGMA foreign_key_check"
        ).fetchall(),
        "Foreign key integrity verified"
    )

    db.commit()
    db.close()

    print("TOTAL CHECKS:", count)
    print("ISOLATED DATABASE: MEMORY ONLY")
    print("RESULT: PASS")


if __name__ == "__main__":
    self_test()