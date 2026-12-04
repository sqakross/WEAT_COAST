"""WCCR Terminal Administration V1.

Staged server-side administration service.

No Flask routes.
No production database connection.
No independent employee accounts.
No biometric template storage.

The authorization callback must be supplied by a trusted
server-side ERP adapter.
"""

import sqlite3
import json
import re

from services.terminal_storage_v1 import (
    install_isolated_schema,
    resolve_fingerprint,
)

from services.terminal_transaction_v1 import (
    TerminalTransactionService,
    install_hardening,
)


class TerminalAdminService(TerminalTransactionService):

    def __init__(self, connection, authorize):

        super().__init__(
            connection,
            authorize,
            lambda binding, evidence: False
        )

    @staticmethod
    def require_id(value, label):

        if type(value) is not int or value <= 0:
            raise ValueError("Invalid " + label)

        return value

    @staticmethod
    def require_flag(value):

        if type(value) is not bool:
            raise ValueError("Boolean flag required")

        return int(value)

    @staticmethod
    def require_uid(value):

        if not isinstance(value, str):
            raise ValueError("Invalid identity")

        if not re.fullmatch(
            r"[A-Z0-9][A-Z0-9_.:-]{0,127}",
            value
        ):
            raise ValueError("Invalid identity")

        return value

    @staticmethod
    def require_name(value):

        if not isinstance(value, str):
            raise ValueError("Invalid terminal name")

        value = value.strip()

        if not value or len(value) > 120:
            raise ValueError("Invalid terminal name")

        return value

    def get_terminal(self, terminal_id):

        self.require_id(terminal_id, "terminal ID")

        row = self.db.execute(
            """
            SELECT
                id,
                terminal_uid,
                display_name,
                scanner_uid,
                enabled
            FROM wccr_terminals_v1
            WHERE id = ?
            """,
            (terminal_id,)
        ).fetchone()

        if row is None:
            raise LookupError("Terminal not found")

        return {
            "id": row[0],
            "terminal_uid": row[1],
            "display_name": row[2],
            "scanner_uid": row[3],
            "enabled": bool(row[4])
        }

    def register_terminal(
        self,
        actor,
        terminal_uid,
        display_name,
        scanner_uid,
        reason
    ):

        terminal_uid = self.require_uid(terminal_uid)
        scanner_uid = self.require_uid(scanner_uid)
        display_name = self.require_name(display_name)
        reason = self.require_reason(reason)

        with self.transaction():

            self.require_permission(
                actor,
                "terminal_register",
                None,
                None
            )

            cursor = self.db.execute(
                """
                INSERT INTO wccr_terminals_v1(
                    terminal_uid,
                    display_name,
                    scanner_uid,
                    enabled
                ) VALUES (?, ?, ?, 0)
                """,
                (
                    terminal_uid,
                    display_name,
                    scanner_uid
                )
            )

            terminal_id = cursor.lastrowid

            self.audit(
                terminal_id,
                actor,
                None,
                "terminal_registered",
                reason
            )

            result = self.get_terminal(terminal_id)

        return result

    def set_terminal_enabled(
        self,
        actor,
        terminal_id,
        enabled,
        reason
    ):

        self.require_id(terminal_id, "terminal ID")
        enabled = self.require_flag(enabled)
        reason = self.require_reason(reason)

        with self.transaction():

            self.require_permission(
                actor,
                "terminal_manage",
                terminal_id,
                None
            )

            old = self.get_terminal(terminal_id)

            if old["enabled"] == bool(enabled):

                result = old

            else:

                self.db.execute(
                    """
                    UPDATE wccr_terminals_v1
                    SET enabled = ?
                    WHERE id = ?
                    """,
                    (enabled, terminal_id)
                )

                self.audit(
                    terminal_id,
                    actor,
                    None,
                    (
                        "terminal_enabled"
                        if enabled
                        else "terminal_disabled"
                    ),
                    reason
                )

                result = self.get_terminal(
                    terminal_id
                )

        return result

    def get_policy(self, user_id):

        self.require_id(user_id, "employee ID")

        user = self.db.execute(
            """
            SELECT
                id,
                employee_time_tracking_enabled
            FROM "user"
            WHERE id = ?
            """,
            (user_id,)
        ).fetchone()

        if user is None:
            raise LookupError("Employee not found")

        row = self.db.execute(
            """
            SELECT
                enabled,
                enrollment_allowed,
                replacement_allowed
            FROM wccr_terminal_employee_policy_v1
            WHERE user_id = ?
            """,
            (user_id,)
        ).fetchone()

        if row is None:
            row = (0, 0, 0)

        return {
            "user_id": user_id,
            "time_tracking_enabled": bool(user[1]),
            "enabled": bool(row[0]),
            "enrollment_allowed": bool(row[1]),
            "replacement_allowed": bool(row[2])
        }

    def set_employee_policy(
        self,
        actor,
        user_id,
        enabled,
        enrollment_allowed,
        replacement_allowed,
        reason
    ):

        self.require_id(user_id, "employee ID")

        enabled = self.require_flag(enabled)

        enrollment_allowed = self.require_flag(
            enrollment_allowed
        )

        replacement_allowed = self.require_flag(
            replacement_allowed
        )

        reason = self.require_reason(reason)

        if not enabled and (
            enrollment_allowed or replacement_allowed
        ):
            raise ValueError(
                "Disabled employee cannot enroll"
            )

        if replacement_allowed and not enrollment_allowed:
            raise ValueError(
                "Replacement requires enrollment permission"
            )

        with self.transaction():

            self.require_permission(
                actor,
                "terminal_employee_manage",
                None,
                user_id
            )

            old = self.get_policy(user_id)

            if enabled and not old["time_tracking_enabled"]:
                raise PermissionError(
                    "ERP Time Tracking is disabled"
                )

            new = dict(old)

            new.update({
                "enabled": bool(enabled),
                "enrollment_allowed": bool(
                    enrollment_allowed
                ),
                "replacement_allowed": bool(
                    replacement_allowed
                )
            })

            if old != new:

                self.db.execute(
                    """
                    INSERT INTO
                        wccr_terminal_employee_policy_v1(
                            user_id,
                            enabled,
                            enrollment_allowed,
                            replacement_allowed
                        )
                    VALUES (?, ?, ?, ?)

                    ON CONFLICT(user_id) DO UPDATE SET
                        enabled = excluded.enabled,
                        enrollment_allowed =
                            excluded.enrollment_allowed,
                        replacement_allowed =
                            excluded.replacement_allowed,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (
                        user_id,
                        enabled,
                        enrollment_allowed,
                        replacement_allowed
                    )
                )

                detail = json.dumps(
                    {
                        "reason": reason,
                        "before": old,
                        "after": new
                    },
                    sort_keys=True,
                    ensure_ascii=True
                )

                self.audit(
                    None,
                    actor,
                    user_id,
                    "terminal_employee_policy_changed",
                    detail
                )

            result = self.get_policy(user_id)

        return result

    def employee_status_internal(self, user_id):

        result = self.get_policy(user_id)

        slots = []

        for slot in (1, 2):

            row = self.db.execute(
                """
                SELECT
                    f.id,
                    f.terminal_id,
                    f.state,
                    t.enabled
                FROM wccr_terminal_fingerprint_v1 AS f
                JOIN wccr_terminals_v1 AS t
                    ON t.id = f.terminal_id
                WHERE f.user_id = ?
                  AND f.finger_slot = ?
                  AND f.state != 'revoked'
                """,
                (user_id, slot)
            ).fetchone()

            historical = bool(
                self.db.execute(
                    """
                    SELECT 1
                    FROM wccr_terminal_fingerprint_v1
                    WHERE user_id = ?
                      AND finger_slot = ?
                      AND state = 'revoked'
                    """,
                    (user_id, slot)
                ).fetchone()
            )

            if row is None:

                slots.append({
                    "slot": slot,
                    "state": "not_registered",
                    "binding_id": None,
                    "terminal_id": None,
                    "replacement_required": historical,
                    "usable": False
                })

            else:

                usable = (
                    row[2] == "active"
                    and row[3] == 1
                    and result["enabled"]
                    and result["time_tracking_enabled"]
                )

                slots.append({
                    "slot": slot,
                    "state": row[2],
                    "binding_id": row[0],
                    "terminal_id": row[1],
                    "replacement_required": historical,
                    "usable": bool(usable)
                })

        result["slots"] = slots

        result["registered_count"] = sum(
            slot["state"] == "active"
            for slot in slots
        )

        result["usable_count"] = sum(
            slot["usable"]
            for slot in slots
        )

        return result

    def employee_status(self, actor, user_id):

        self.require_id(user_id, "employee ID")

        with self.transaction():

            self.require_permission(
                actor,
                "terminal_employee_view",
                None,
                user_id
            )

            result = self.employee_status_internal(
                user_id
            )

        return result

    def enrollment_candidates(
        self,
        actor,
        terminal_id
    ):

        self.require_id(terminal_id, "terminal ID")

        with self.transaction():

            self.require_permission(
                actor,
                "terminal_enrollment_list",
                terminal_id,
                None
            )

            terminal = self.get_terminal(
                terminal_id
            )

            if not terminal["enabled"]:
                raise PermissionError(
                    "Terminal disabled"
                )

            rows = self.db.execute(
                """
                SELECT u.id, u.username
                FROM "user" AS u
                JOIN
                    wccr_terminal_employee_policy_v1 AS p
                    ON p.user_id = u.id
                WHERE u.employee_time_tracking_enabled = 1
                  AND p.enabled = 1
                  AND p.enrollment_allowed = 1
                ORDER BY u.username, u.id
                """
            ).fetchall()

            result = []

            for user_id, username in rows:

                if self.authorize(
                    actor,
                    "enroll",
                    terminal_id,
                    user_id
                ) is not True:
                    continue

                status = self.employee_status_internal(
                    user_id
                )

                available = []
                recovery = []

                for slot in status["slots"]:

                    if slot["state"] == "not_registered":

                        if slot["replacement_required"]:

                            if not status[
                                "replacement_allowed"
                            ]:
                                continue

                            if self.authorize(
                                actor,
                                "replace",
                                terminal_id,
                                user_id
                            ) is not True:
                                continue

                        available.append(slot["slot"])

                    elif (
                        slot["state"] in (
                            "pending",
                            "recovery_required"
                        )
                        and slot["terminal_id"] == terminal_id
                    ):

                        if slot["replacement_required"]:

                            if not status[
                                "replacement_allowed"
                            ]:
                                continue

                            if self.authorize(
                                actor,
                                "replace",
                                terminal_id,
                                user_id
                            ) is not True:
                                continue

                        if self.authorize(
                            actor,
                            "recover",
                            terminal_id,
                            user_id
                        ) is True:

                            recovery.append({
                                "slot": slot["slot"],
                                "binding_id": slot[
                                    "binding_id"
                                ]
                            })

                if available or recovery:

                    result.append({
                        "user_id": user_id,
                        "username": username,
                        "registered_count": status[
                            "registered_count"
                        ],
                        "available_slots": available,
                        "recovery_slots": recovery
                    })

        return result

    # Prevent accidental use of inherited enrollment
    # mutation methods through the administration facade.

    def reserve(self, *args, **kwargs):
        raise PermissionError(
            "Use the enrollment transaction service"
        )

    def confirm(self, *args, **kwargs):
        raise PermissionError(
            "Use the enrollment transaction service"
        )

    def require_recovery(self, *args, **kwargs):
        raise PermissionError(
            "Use the enrollment transaction service"
        )

    def revoke(self, *args, **kwargs):
        raise PermissionError(
            "Use the enrollment transaction service"
        )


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

        return tuple(
            tuple(db.execute(
                "SELECT * FROM " + table + " ORDER BY 1"
            ).fetchall())
            for table in (
                "wccr_terminals_v1",
                "wccr_terminal_employee_policy_v1",
                "wccr_terminal_fingerprint_v1",
                "wccr_terminal_audit_v1"
            )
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
            (77, "EMPLOYEE_C", 0),
            (78, "EMPLOYEE_D", 1)
        ]
    )

    install_isolated_schema(db)
    install_hardening(db)
    db.commit()

    permissions = {
        "terminal_register",
        "terminal_manage",
        "terminal_employee_manage",
        "terminal_employee_view",
        "terminal_enrollment_list",
        "enroll",
        "replace",
        "recover",
        "revoke"
    }

    denied_users = set()

    def authorize(
        actor, action, terminal_id, user_id
    ):

        return (
            actor == 1
            and action in permissions
            and user_id not in denied_users
        )

    admin = TerminalAdminService(
        db, authorize
    )

    enrollment = TerminalTransactionService(
        db,
        authorize,
        lambda binding, evidence:
            evidence == ("TEST_ONLY", binding["id"])
    )

    def activate(binding):

        return enrollment.confirm(
            1,
            binding["id"],
            ("TEST_ONLY", binding["id"]),
            "Isolated verification"
        )

    def candidates():

        return {
            row["user_id"]: row
            for row in admin.enrollment_candidates(
                1, terminal_id
            )
        }

    reject(
        lambda: admin.register_terminal(
            75, "TERM-A", "Office",
            "SCAN-A", "Unauthorized"
        ),
        PermissionError,
        "Ordinary employee cannot register terminal"
    )

    terminal = admin.register_terminal(
        1, "TERM-A", "Office",
        "SCAN-A", "New terminal"
    )

    terminal_id = terminal["id"]

    check(
        terminal["enabled"] is False,
        "New terminal disabled by default"
    )

    reject(
        lambda: admin.register_terminal(
            1, "TERM-A", "Duplicate",
            "SCAN-B", "Duplicate terminal"
        ),
        sqlite3.IntegrityError,
        "Duplicate terminal rejected"
    )

    reject(
        lambda: admin.register_terminal(
            1, "TERM-B", "Duplicate scanner",
            "SCAN-A", "Duplicate scanner"
        ),
        sqlite3.IntegrityError,
        "Duplicate scanner rejected"
    )

    reject(
        lambda: admin.register_terminal(
            1, "", "Invalid",
            "SCAN-C", "Invalid identity"
        ),
        ValueError,
        "Empty terminal identity rejected"
    )

    reject(
        lambda: admin.enrollment_candidates(
            1, terminal_id
        ),
        PermissionError,
        "Disabled terminal cannot request enrollment list"
    )

    reject(
        lambda: admin.set_terminal_enabled(
            75, terminal_id, True,
            "Unauthorized enable"
        ),
        PermissionError,
        "Unauthorized terminal activation rejected"
    )

    terminal = admin.set_terminal_enabled(
        1, terminal_id, True,
        "Enable office terminal"
    )

    check(
        terminal["enabled"] is True,
        "Administrator can enable terminal"
    )

    before = snapshot()

    admin.set_terminal_enabled(
        1, terminal_id, True,
        "Already enabled"
    )

    check(
        before == snapshot(),
        "Unchanged terminal creates no duplicate audit"
    )

    status = admin.employee_status(1, 75)

    check(
        not status["enabled"]
        and status["registered_count"] == 0,
        "Missing employee policy defaults to denied"
    )

    reject(
        lambda: admin.employee_status(75, 76),
        PermissionError,
        "Unauthorized employee status access rejected"
    )

    reject(
        lambda: admin.set_employee_policy(
            75, 75, True, True, True,
            "Self enrollment"
        ),
        PermissionError,
        "Employee cannot grant own permissions"
    )

    reject(
        lambda: admin.set_employee_policy(
            1, 77, True, True, True,
            "Time tracking disabled"
        ),
        PermissionError,
        "Existing ERP Time Tracking OFF respected"
    )

    reject(
        lambda: admin.set_employee_policy(
            1, 999, True, True, True,
            "Unknown employee"
        ),
        LookupError,
        "Unknown employee rejected"
    )

    reject(
        lambda: admin.set_employee_policy(
            1, 75, False, True, False,
            "Invalid policy"
        ),
        ValueError,
        "Disabled access cannot allow enrollment"
    )

    reject(
        lambda: admin.set_employee_policy(
            1, 75, True, False, True,
            "Invalid replacement"
        ),
        ValueError,
        "Replacement requires enrollment permission"
    )

    reject(
        lambda: admin.set_employee_policy(
            1, 75, "true", True, True,
            "Invalid flag"
        ),
        ValueError,
        "Non-boolean flag rejected"
    )

    reject(
        lambda: admin.set_employee_policy(
            1, 75, True, True, True, ""
        ),
        ValueError,
        "Missing administrative reason rejected"
    )

    admin.set_employee_policy(
        1, 75, True, True, True,
        "Allow enrollment"
    )

    admin.set_employee_policy(
        1, 76, True, False, False,
        "Access only"
    )

    check(
        set(candidates()) == {75},
        "Only enrollment-authorized employee listed"
    )

    check(
        candidates()[75]["available_slots"] == [1, 2],
        "Both empty finger slots available"
    )

    before = snapshot()

    admin.set_employee_policy(
        1, 75, True, True, True,
        "No change"
    )

    check(
        before == snapshot(),
        "Unchanged policy creates no duplicate audit"
    )

    first = enrollment.reserve(
        1, terminal_id, 75, 1,
        "First finger"
    )

    status = admin.employee_status(1, 75)

    check(
        status["registered_count"] == 0
        and status["slots"][0]["state"] == "pending",
        "Pending fingerprint not counted as registered"
    )

    check(
        candidates()[75]["available_slots"] == [2]
        and candidates()[75]["recovery_slots"] == [
            {
                "slot": 1,
                "binding_id": first["id"]
            }
        ],
        "Pending slot offered for recovery, not new enrollment"
    )

    first = activate(first)

    status = admin.employee_status(1, 75)

    check(
        status["registered_count"] == 1
        and status["usable_count"] == 1,
        "First verified finger shown as registered"
    )

    check(
        candidates()[75]["available_slots"] == [2],
        "Only second finger available"
    )

    second = enrollment.reserve(
        1, terminal_id, 75, 2,
        "Second finger"
    )

    second = enrollment.require_recovery(
        1, second["id"],
        "Interrupted registration"
    )

    check(
        candidates()[75]["recovery_slots"] == [
            {
                "slot": 2,
                "binding_id": second["id"]
            }
        ],
        "Interrupted second finger available for recovery"
    )

    second = activate(second)

    status = admin.employee_status(1, 75)

    check(
        status["registered_count"] == 2
        and status["usable_count"] == 2,
        "Both fingerprints shown as registered"
    )

    check(
        75 not in candidates(),
        "Fully enrolled employee excluded from new enrollment"
    )

    admin.set_employee_policy(
        1, 75, False, False, False,
        "Disable terminal access"
    )

    status = admin.employee_status(1, 75)

    check(
        status["registered_count"] == 2
        and status["usable_count"] == 0,
        "Disabling access preserves existing fingerprints"
    )

    check(
        resolve_fingerprint(
            db, "TERM-A", first["fingerprint_id"]
        ) is None,
        "Disabled employee cannot authenticate"
    )

    admin.set_employee_policy(
        1, 75, True, True, True,
        "Restore access"
    )

    check(
        resolve_fingerprint(
            db, "TERM-A", first["fingerprint_id"]
        ) == 75,
        "Restored access uses existing verified binding"
    )

    enrollment.revoke(
        1, second["id"],
        "Replace second finger"
    )

    admin.set_employee_policy(
        1, 75, True, True, False,
        "Disallow replacement"
    )

    check(
        75 not in candidates(),
        "Revoked slot hidden without replacement permission"
    )

    admin.set_employee_policy(
        1, 75, True, True, True,
        "Allow replacement"
    )

    check(
        candidates()[75]["available_slots"] == [2],
        "Replacement slot available when authorized"
    )

    denied_users.add(75)

    check(
        75 not in candidates(),
        "Actor employee scope enforced"
    )

    denied_users.clear()

    permissions.remove("replace")

    check(
        75 not in candidates(),
        "Actor replacement permission enforced"
    )

    permissions.add("replace")

    admin.set_employee_policy(
        1, 76, True, True, False,
        "Allow employee B enrollment"
    )

    check(
        set(candidates()) == {75, 76},
        "Multiple eligible ERP employees supported"
    )

    db.execute(
        """
        UPDATE "user"
        SET employee_time_tracking_enabled = 0
        WHERE id = 76
        """
    )
    db.commit()

    check(
        76 not in candidates(),
        "Time Tracking OFF immediately removes candidate"
    )

    reject(
        lambda: admin.enrollment_candidates(
            75, terminal_id
        ),
        PermissionError,
        "Unauthorized enrollment list rejected"
    )

    db.execute(
        """
        CREATE TRIGGER test_admin_audit_failure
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
        lambda: admin.set_employee_policy(
            1, 75, False, False, False,
            "Audit failure"
        ),
        sqlite3.IntegrityError,
        "Policy change rolls back if audit fails"
    )

    reject(
        lambda: admin.set_terminal_enabled(
            1, terminal_id, False,
            "Audit failure"
        ),
        sqlite3.IntegrityError,
        "Terminal change rolls back if audit fails"
    )

    reject(
        lambda: admin.register_terminal(
            1, "TERM-C", "Other office",
            "SCAN-C", "Audit failure"
        ),
        sqlite3.IntegrityError,
        "Terminal registration rolls back if audit fails"
    )

    db.execute(
        "DROP TRIGGER test_admin_audit_failure"
    )
    db.commit()

    admin.set_terminal_enabled(
        1, terminal_id, False,
        "Disable office terminal"
    )

    status = admin.employee_status(1, 75)

    check(
        status["registered_count"] == 1
        and status["usable_count"] == 0,
        "Terminal disable preserves registered fingerprint"
    )

    check(
        resolve_fingerprint(
            db, "TERM-A", first["fingerprint_id"]
        ) is None,
        "Disabled terminal denies fingerprint authentication"
    )

    reject(
        lambda: admin.enrollment_candidates(
            1, terminal_id
        ),
        PermissionError,
        "Disabled terminal enrollment list blocked"
    )

    reject(
        lambda: admin.confirm(
            1, first["id"], None,
            "Invalid admin activation"
        ),
        PermissionError,
        "Administration facade cannot activate fingerprint"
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

    db.close()

    print("TOTAL CHECKS:", count)
    print("ISOLATED DATABASE: MEMORY ONLY")
    print("RESULT: PASS")


if __name__ == "__main__":
    self_test()