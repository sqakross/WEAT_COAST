"""WCCR Terminal Transaction Service V1.

Staged module. No production connection or route registration.

Authorization and scanner evidence validators must be
provided by trusted server-side adapters.

Fingerprint IDs are never reused within the same terminal.
"""

import sqlite3
from contextlib import contextmanager

from services.terminal_storage_v1 import (
    install_isolated_schema,
    resolve_fingerprint,
)


HARDENING_SCHEMA = (
    """
    CREATE UNIQUE INDEX uq_wccr_terminal_lifetime_id_v1
    ON wccr_terminal_fingerprint_v1(
        terminal_id, fingerprint_id
    )
    """,

    """
    CREATE TRIGGER wccr_terminal_scanner_identity_guard_v1
    BEFORE UPDATE OF terminal_uid, scanner_uid
    ON wccr_terminals_v1
    WHEN OLD.terminal_uid != NEW.terminal_uid
      OR OLD.scanner_uid != NEW.scanner_uid
    BEGIN
        SELECT RAISE(
            ABORT, 'Terminal identity is immutable'
        );
    END
    """,

    """
    CREATE TRIGGER wccr_terminal_initial_state_guard_v1
    BEFORE INSERT ON wccr_terminal_fingerprint_v1
    WHEN NEW.state != 'pending'
      OR NEW.verified_at IS NOT NULL
      OR NEW.revoked_at IS NOT NULL
    BEGIN
        SELECT RAISE(
            ABORT, 'New binding must start pending'
        );
    END
    """
)


def install_hardening(connection):

    if connection.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0] != 1:
        raise RuntimeError("Foreign keys required")

    for statement in HARDENING_SCHEMA:
        connection.execute(statement)


class TerminalTransactionService:

    def __init__(
        self,
        connection,
        authorize,
        validate_evidence
    ):

        if not callable(authorize):
            raise TypeError("Authorization adapter required")

        if not callable(validate_evidence):
            raise TypeError("Evidence adapter required")

        self.db = connection
        self.authorize = authorize
        self.validate_evidence = validate_evidence

    @contextmanager
    def transaction(self):

        if self.db.in_transaction:
            raise RuntimeError(
                "Service requires transaction ownership"
            )

        if self.db.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] != 1:
            raise RuntimeError("Foreign keys required")

        self.db.execute("BEGIN IMMEDIATE")

        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def require_permission(
        self, actor, action, terminal_id, user_id
    ):

        if type(actor) is not int or actor <= 0:
            raise PermissionError("Invalid actor")

        if not self.db.execute(
            'SELECT 1 FROM "user" WHERE id = ?',
            (actor,)
        ).fetchone():
            raise PermissionError("Unknown actor")

        if self.authorize(
            actor, action, terminal_id, user_id
        ) is not True:
            raise PermissionError("Permission denied")

    @staticmethod
    def require_reason(reason):

        if not isinstance(reason, str):
            raise ValueError("Reason required")

        reason = reason.strip()

        if not reason or len(reason) > 500:
            raise ValueError("Invalid reason")

        return reason

    def audit(
        self, terminal_id, actor,
        user_id, action, reason
    ):

        self.db.execute(
            """
            INSERT INTO wccr_terminal_audit_v1(
                terminal_id,
                actor_user_id,
                target_user_id,
                action,
                reason
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                terminal_id, actor,
                user_id, action, reason
            )
        )

    def require_enrollment_policy(
        self, terminal_id, user_id, replacement=False
    ):

        row = self.db.execute(
            """
            SELECT
                t.enabled,
                p.enabled,
                p.enrollment_allowed,
                p.replacement_allowed,
                u.employee_time_tracking_enabled
            FROM wccr_terminals_v1 AS t
            JOIN wccr_terminal_employee_policy_v1 AS p
                ON p.user_id = ?
            JOIN "user" AS u
                ON u.id = p.user_id
            WHERE t.id = ?
            """,
            (user_id, terminal_id)
        ).fetchone()

        if row is None:
            raise PermissionError("Enrollment unavailable")

        terminal_on, employee_on, enroll, replace, time_on = row

        if not (
            terminal_on == 1
            and employee_on == 1
            and time_on == 1
            and enroll == 1
        ):
            raise PermissionError("Enrollment disabled")

        if replacement and replace != 1:
            raise PermissionError("Replacement disabled")

    def allocate_id(self, terminal_id):

        # Deliberately include revoked records.
        # Never reuse an old scanner ID.

        used = {
            row[0]
            for row in self.db.execute(
                """
                SELECT fingerprint_id
                FROM wccr_terminal_fingerprint_v1
                WHERE terminal_id = ?
                """,
                (terminal_id,)
            )
        }

        for fingerprint_id in range(1, 65535):

            if fingerprint_id not in used:
                return fingerprint_id

        raise RuntimeError("Fingerprint ID space exhausted")

    def get_binding(self, binding_id):

        if type(binding_id) is not int:
            raise ValueError("Invalid binding ID")

        row = self.db.execute(
            """
            SELECT
                id,
                terminal_id,
                user_id,
                fingerprint_id,
                finger_slot,
                state
            FROM wccr_terminal_fingerprint_v1
            WHERE id = ?
            """,
            (binding_id,)
        ).fetchone()

        if row is None:
            raise LookupError("Binding not found")

        return dict(zip(
            (
                "id",
                "terminal_id",
                "user_id",
                "fingerprint_id",
                "finger_slot",
                "state"
            ),
            row
        ))

    def reserve(
        self, actor, terminal_id,
        user_id, slot, reason
    ):

        reason = self.require_reason(reason)

        if type(slot) is not int or slot not in (1, 2):
            raise ValueError("Invalid finger slot")

        if type(terminal_id) is not int or terminal_id <= 0:
            raise ValueError("Invalid terminal")

        if type(user_id) is not int or user_id <= 0:
            raise ValueError("Invalid employee")

        with self.transaction():

            self.require_permission(
                actor, "enroll", terminal_id, user_id
            )

            self.require_enrollment_policy(
                terminal_id, user_id
            )

            occupied = self.db.execute(
                """
                SELECT 1
                FROM wccr_terminal_fingerprint_v1
                WHERE user_id = ?
                  AND finger_slot = ?
                  AND state != 'revoked'
                """,
                (user_id, slot)
            ).fetchone()

            if occupied:
                raise ValueError("Finger slot occupied")

            # WCCR_RECOVERY_RETRY_POLICY_V1
            historical = self.db.execute(
                """
                SELECT 1
                FROM wccr_terminal_fingerprint_v1
                WHERE user_id = ?
                  AND finger_slot = ?
                  AND state = 'revoked'
                  AND verified_at IS NOT NULL
                """,
                (user_id, slot)
            ).fetchone()

            if historical:

                self.require_permission(
                    actor, "replace",
                    terminal_id, user_id
                )

                self.require_enrollment_policy(
                    terminal_id, user_id,
                    replacement=True
                )

            fingerprint_id = self.allocate_id(
                terminal_id
            )

            cursor = self.db.execute(
                """
                INSERT INTO wccr_terminal_fingerprint_v1(
                    terminal_id,
                    user_id,
                    fingerprint_id,
                    finger_slot,
                    created_by
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    terminal_id, user_id,
                    fingerprint_id, slot, actor
                )
            )

            binding_id = cursor.lastrowid

            self.audit(
                terminal_id, actor, user_id,
                "fingerprint_reserved",
                reason
            )

            result = self.get_binding(binding_id)

        return result

    def confirm(
        self, actor, binding_id,
        evidence, reason
    ):

        reason = self.require_reason(reason)

        with self.transaction():

            binding = self.get_binding(binding_id)

            terminal_id = binding["terminal_id"]
            user_id = binding["user_id"]

            if binding["state"] not in (
                "pending", "recovery_required"
            ):
                raise ValueError("Binding not confirmable")

            # WCCR_TERMINAL_RECOVERY_CONFIRM_GUARD_V1
            if binding["state"] == "recovery_required":
                self.require_permission(
                    actor,
                    "recover",
                    terminal_id,
                    user_id,
                )

            self.require_permission(
                actor, "enroll",
                terminal_id, user_id
            )

            self.require_enrollment_policy(
                terminal_id, user_id
            )

            # WCCR_CONFIRM_RETRY_POLICY_V1
            historical = self.db.execute(
                """
                SELECT 1
                FROM wccr_terminal_fingerprint_v1
                WHERE user_id = ?
                  AND finger_slot = ?
                  AND state = 'revoked'
                  AND verified_at IS NOT NULL
                """,
                (
                    user_id,
                    binding["finger_slot"]
                )
            ).fetchone()

            if historical:

                self.require_permission(
                    actor, "replace",
                    terminal_id, user_id
                )

                self.require_enrollment_policy(
                    terminal_id, user_id,
                    replacement=True
                )

            if self.validate_evidence(
                binding.copy(), evidence
            ) is not True:
                raise PermissionError(
                    "Scanner verification not accepted"
                )

            self.db.execute(
                """
                UPDATE wccr_terminal_fingerprint_v1
                SET state = 'active',
                    verified_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (binding_id,)
            )

            self.audit(
                terminal_id, actor, user_id,
                "fingerprint_confirmed",
                reason
            )

            result = self.get_binding(binding_id)

        return result

    def require_recovery(
        self, actor, binding_id, reason
    ):

        reason = self.require_reason(reason)

        with self.transaction():

            binding = self.get_binding(binding_id)

            terminal_id = binding["terminal_id"]
            user_id = binding["user_id"]

            self.require_permission(
                actor, "recover",
                terminal_id, user_id
            )

            if binding["state"] not in (
                "pending", "active"
            ):
                raise ValueError("Invalid recovery state")

            self.db.execute(
                """
                UPDATE wccr_terminal_fingerprint_v1
                SET state = 'recovery_required'
                WHERE id = ?
                """,
                (binding_id,)
            )

            self.audit(
                terminal_id, actor, user_id,
                "fingerprint_recovery_required",
                reason
            )

            result = self.get_binding(binding_id)

        return result

    def revoke(
        self, actor, binding_id, reason
    ):

        reason = self.require_reason(reason)

        with self.transaction():

            binding = self.get_binding(binding_id)

            terminal_id = binding["terminal_id"]
            user_id = binding["user_id"]

            self.require_permission(
                actor, "revoke",
                terminal_id, user_id
            )

            if binding["state"] == "revoked":
                raise ValueError("Already revoked")

            self.db.execute(
                """
                UPDATE wccr_terminal_fingerprint_v1
                SET state = 'revoked',
                    revoked_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (binding_id,)
            )

            self.audit(
                terminal_id, actor, user_id,
                "fingerprint_revoked",
                reason
            )

            result = self.get_binding(binding_id)

        return result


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

    def snapshot():

        tables = (
            "wccr_terminals_v1",
            "wccr_terminal_employee_policy_v1",
            "wccr_terminal_fingerprint_v1",
            "wccr_terminal_audit_v1"
        )

        return tuple(
            tuple(db.execute(
                "SELECT * FROM " + table + " ORDER BY 1"
            ).fetchall())
            for table in tables
        )

    def reject(operation, error, label):

        before = snapshot()

        try:
            operation()
        except error:
            pass
        else:
            raise AssertionError(
                "Unexpected acceptance: " + label
            )

        check(
            before == snapshot()
            and not db.in_transaction,
            label
        )

    db.execute(
        """
        CREATE TABLE "user" (
            id INTEGER PRIMARY KEY,
            username TEXT NOT NULL,
            employee_time_tracking_enabled
                INTEGER NOT NULL
        )
        """
    )

    db.executemany(
        'INSERT INTO "user" VALUES (?, ?, ?)',
        [
            (1, "ADMIN", 1),
            (75, "EMPLOYEE_A", 1),
            (76, "EMPLOYEE_B", 1),
            (77, "EMPLOYEE_C", 0)
        ]
    )

    install_isolated_schema(db)
    install_hardening(db)

    check(True, "Storage hardening installed")

    db.execute(
        """
        INSERT INTO wccr_terminals_v1(
            id, terminal_uid, display_name,
            scanner_uid, enabled
        ) VALUES (
            1, 'TERMINAL-A', 'Office',
            'SCANNER-A', 1
        )
        """
    )

    db.executemany(
        """
        INSERT INTO wccr_terminal_employee_policy_v1(
            user_id, enabled,
            enrollment_allowed,
            replacement_allowed
        ) VALUES (?, ?, ?, ?)
        """,
        [
            (75, 1, 1, 1),
            (76, 1, 1, 0),
            (77, 1, 1, 1)
        ]
    )

    db.commit()

    permissions = {
        "enroll", "replace", "recover", "revoke"
    }

    def test_authorize(
        actor, action, terminal_id, user_id
    ):
        return (
            actor == 1
            and action in permissions
            and terminal_id == 1
        )

    # Test-only evidence adapter.
    # NOT a production scanner authentication mechanism.

    def test_evidence(binding, evidence):

        return evidence == (
            binding["id"],
            binding["terminal_id"],
            binding["fingerprint_id"],
            "TEST_VERIFIED"
        )

    def proof(binding):

        return (
            binding["id"],
            binding["terminal_id"],
            binding["fingerprint_id"],
            "TEST_VERIFIED"
        )

    service = TerminalTransactionService(
        db, test_authorize, test_evidence
    )

    reject(
        lambda: service.reserve(
            75, 1, 75, 1, "Unauthorized"
        ),
        PermissionError,
        "Ordinary employee cannot enroll"
    )

    reject(
        lambda: service.reserve(
            1, 1, 77, 1, "Time tracking disabled"
        ),
        PermissionError,
        "ERP Time Tracking OFF blocks enrollment"
    )

    reject(
        lambda: service.reserve(
            1, 1, 75, 3, "Third finger"
        ),
        ValueError,
        "Third finger slot rejected"
    )

    reject(
        lambda: service.reserve(
            1, 1, 75, 1, ""
        ),
        ValueError,
        "Missing reason rejected"
    )

    first = service.reserve(
        1, 1, 75, 1, "First finger"
    )

    check(
        first["fingerprint_id"] == 1
        and first["state"] == "pending",
        "First fingerprint reserved automatically"
    )

    check(
        resolve_fingerprint(
            db, "TERMINAL-A", 1
        ) is None,
        "Reserved fingerprint cannot authenticate"
    )

    reject(
        lambda: service.reserve(
            1, 1, 75, 1, "Duplicate slot"
        ),
        ValueError,
        "Occupied slot rejected"
    )

    reject(
        lambda: service.confirm(
            1, first["id"], None,
            "Missing evidence"
        ),
        PermissionError,
        "Missing scanner evidence rejected"
    )

    reject(
        lambda: service.confirm(
            1, first["id"],
            (first["id"], 1, 99, "TEST_VERIFIED"),
            "Wrong scanner ID"
        ),
        PermissionError,
        "Wrong fingerprint evidence rejected"
    )

    first = service.confirm(
        1, first["id"],
        proof(first), "Verified first finger"
    )

    check(
        first["state"] == "active"
        and resolve_fingerprint(
            db, "TERMINAL-A", 1
        ) == 75,
        "Verified first finger activated"
    )

    second = service.reserve(
        1, 1, 75, 2, "Second finger"
    )

    check(
        second["fingerprint_id"] == 2,
        "Second finger gets separate ID"
    )

    second = service.require_recovery(
        1, second["id"],
        "Interrupted registration"
    )

    check(
        second["state"] == "recovery_required"
        and resolve_fingerprint(
            db, "TERMINAL-A", 2
        ) is None,
        "Recovery fingerprint remains inactive"
    )

    check(
        resolve_fingerprint(
            db, "TERMINAL-A", 1
        ) == 75,
        "First finger works during recovery"
    )

    second = service.confirm(
        1, second["id"],
        proof(second), "Recovery verified"
    )

    check(
        resolve_fingerprint(
            db, "TERMINAL-A", 2
        ) == 75,
        "Recovered second finger resolves same employee"
    )

    other = service.reserve(
        1, 1, 76, 1, "Other employee"
    )

    other = service.confirm(
        1, other["id"],
        proof(other), "Verified"
    )

    check(
        resolve_fingerprint(
            db, "TERMINAL-A", 3
        ) == 76,
        "Other employee remains isolated"
    )

    reject(
        lambda: service.confirm(
            1, first["id"],
            proof(first), "Replay"
        ),
        ValueError,
        "Completed binding cannot confirm again"
    )

    service.revoke(
        1, second["id"], "Replace second finger"
    )

    check(
        resolve_fingerprint(
            db, "TERMINAL-A", 2
        ) is None,
        "Revoked fingerprint immediately denied"
    )

    replacement = service.reserve(
        1, 1, 75, 2, "Replacement"
    )

    check(
        replacement["fingerprint_id"] == 4,
        "Replacement never reuses revoked ID"
    )

    def direct_reuse():

        with service.transaction():

            db.execute(
                """
                INSERT INTO wccr_terminal_fingerprint_v1(
                    terminal_id,
                    user_id,
                    fingerprint_id,
                    finger_slot,
                    created_by
                ) VALUES (1, 76, 2, 2, 1)
                """
            )

    reject(
        direct_reuse,
        sqlite3.IntegrityError,
        "Database rejects reuse of revoked ID"
    )

    def direct_active():

        with service.transaction():

            db.execute(
                """
                INSERT INTO wccr_terminal_fingerprint_v1(
                    terminal_id,
                    user_id,
                    fingerprint_id,
                    finger_slot,
                    created_by,
                    state,
                    verified_at
                ) VALUES (
                    1, 76, 99, 2, 1,
                    'active', CURRENT_TIMESTAMP
                )
                """
            )

    reject(
        direct_active,
        sqlite3.IntegrityError,
        "Direct active binding insertion rejected"
    )

    def change_scanner():

        with service.transaction():

            db.execute(
                """
                UPDATE wccr_terminals_v1
                SET scanner_uid = 'OTHER-SCANNER'
                WHERE id = 1
                """
            )

    reject(
        change_scanner,
        sqlite3.IntegrityError,
        "Scanner identity cannot silently change"
    )

    db.execute(
        """
        UPDATE wccr_terminal_employee_policy_v1
        SET replacement_allowed = 0
        WHERE user_id = 75
        """
    )
    db.commit()

    reject(
        lambda: service.confirm(
            1, replacement["id"],
            proof(replacement),
            "Replacement permission removed"
        ),
        PermissionError,
        "Replacement permission rechecked at confirmation"
    )

    db.execute(
        """
        UPDATE wccr_terminal_employee_policy_v1
        SET replacement_allowed = 1
        WHERE user_id = 75
        """
    )
    db.commit()

    db.execute(
        """
        CREATE TRIGGER test_audit_failure
        BEFORE INSERT ON wccr_terminal_audit_v1
        BEGIN
            SELECT RAISE(
                ABORT, 'Injected audit failure'
            );
        END
        """
    )
    db.commit()

    reject(
        lambda: service.confirm(
            1, replacement["id"],
            proof(replacement),
            "Audit failure test"
        ),
        sqlite3.IntegrityError,
        "Audit failure rolls back activation"
    )

    reject(
        lambda: service.reserve(
            1, 1, 76, 2,
            "Audit failure reservation"
        ),
        sqlite3.IntegrityError,
        "Audit failure rolls back reservation"
    )

    reject(
        lambda: service.revoke(
            1, first["id"],
            "Audit failure revocation"
        ),
        sqlite3.IntegrityError,
        "Audit failure rolls back revocation"
    )

    db.execute("DROP TRIGGER test_audit_failure")
    db.commit()

    replacement = service.confirm(
        1, replacement["id"],
        proof(replacement),
        "Verified replacement"
    )

    check(
        resolve_fingerprint(
            db, "TERMINAL-A", 4
        ) == 75,
        "Replacement activated after verification"
    )

    service.revoke(
        1, other["id"],
        "Revoke other employee finger"
    )

    reject(
        lambda: service.reserve(
            1, 1, 76, 1,
            "Replacement not allowed"
        ),
        PermissionError,
        "Replacement denied by employee policy"
    )

    permissions.remove("enroll")

    reject(
        lambda: service.reserve(
            1, 1, 76, 2,
            "Permission removed"
        ),
        PermissionError,
        "Administrator permission rechecked"
    )

    permissions.add("enroll")

    db.execute(
        """
        UPDATE wccr_terminals_v1
        SET enabled = 0
        WHERE id = 1
        """
    )
    db.commit()

    reject(
        lambda: service.reserve(
            1, 1, 76, 2,
            "Disabled terminal"
        ),
        PermissionError,
        "Disabled terminal cannot enroll"
    )

    check(
        resolve_fingerprint(
            db, "TERMINAL-A", 1
        ) is None,
        "Disabled terminal cannot authenticate"
    )

    check(
        not db.execute(
            "PRAGMA foreign_key_check"
        ).fetchall(),
        "Foreign key integrity verified"
    )

    check(
        db.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0] == "ok",
        "SQLite integrity verified"
    )

    check(
        db.execute(
            """
            SELECT COUNT(*)
            FROM wccr_terminal_audit_v1
            """
        ).fetchone()[0] == 11,
        "Exactly eleven committed operations audited"
    )

    db.close()

    print("TOTAL CHECKS:", count)
    print("ISOLATED DATABASE: MEMORY ONLY")
    print("RESULT: PASS")


if __name__ == "__main__":
    self_test()