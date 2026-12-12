"""WCCR enrollment job projection.

Existing pending fingerprint bindings are the source of truth.
Only trusted server-side callers may use this service.
No HTTP routes or scanner mutations are performed here.
"""

import sqlite3

from services.terminal_enrollment_transaction_v1 import (
    EnrollmentTransactionAdapter,
)


class EnrollmentJobService:

    def __init__(self, connection, authorize):

        if not isinstance(connection, sqlite3.Connection):
            raise TypeError("SQLite connection required")

        if not callable(authorize):
            raise TypeError("Authorization adapter required")

        self.db = connection
        self.authorize = authorize

    def require_transaction(self):

        if not self.db.in_transaction:
            raise RuntimeError("Active transaction required")

        if self.db.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] != 1:
            raise RuntimeError("Foreign keys required")

    @staticmethod
    def require_id(value):

        if type(value) is not int or value <= 0:
            raise ValueError("Invalid identifier")

    def create(
        self, actor, terminal_id, user_id, slot, reason
    ):

        self.require_transaction()

        for value in (actor, terminal_id, user_id):
            self.require_id(value)

        if type(slot) is not int or slot not in (1, 2):
            raise ValueError("Invalid fingerprint slot")

        service = EnrollmentTransactionAdapter(
            self.db,
            self.authorize,
            lambda *args: False
        )

        with service.transaction():

            service.require_permission(
                actor, "enroll", terminal_id, user_id
            )

            existing = self.db.execute(
                """
                SELECT id
                FROM wccr_terminal_fingerprint_v1
                WHERE terminal_id=?
                  AND state IN (
                      'pending', 'recovery_required'
                  )
                LIMIT 1
                """,
                (terminal_id,)
            ).fetchone()

            if existing is not None:
                raise ValueError(
                    "Terminal already has unfinished enrollment"
                )

            binding = service.reserve(
                actor,
                terminal_id,
                user_id,
                slot,
                reason
            )

            if binding["state"] != "pending":
                raise RuntimeError("Expected pending binding")

            return {
                "binding_id": binding["id"],
                "terminal_id": terminal_id,
                "user_id": user_id,
                "fingerprint_id": binding["fingerprint_id"],
                "finger_slot": slot,
                "state": "pending"
            }

    def pending_for_terminal(self, terminal_id):

        self.require_transaction()
        self.require_id(terminal_id)

        rows = self.db.execute(
            """
            SELECT
                f.id,
                f.terminal_id,
                f.user_id,
                f.fingerprint_id,
                f.finger_slot,
                f.created_by,
                u.username
            FROM wccr_terminal_fingerprint_v1 f
            JOIN wccr_terminals_v1 t
              ON t.id=f.terminal_id
            JOIN wccr_terminal_employee_policy_v1 p
              ON p.user_id=f.user_id
            JOIN "user" u
              ON u.id=f.user_id
            WHERE f.terminal_id=?
              AND f.state='pending'
              AND t.enabled=1
              AND p.enabled=1
              AND p.enrollment_allowed=1
              AND u.employee_time_tracking_enabled=1
            ORDER BY f.id
            LIMIT 2
            """,
            (terminal_id,)
        ).fetchall()

        if not rows:
            return None

        if len(rows) != 1:
            raise RuntimeError(
                "Multiple pending enrollments"
            )

        row = rows[0]

        if self.authorize(
            row[5], "enroll", terminal_id, row[2]
        ) is not True:
            return None

        return {
            "binding_id": row[0],
            "terminal_id": row[1],
            "user_id": row[2],
            "fingerprint_id": row[3],
            "finger_slot": row[4],
            "employee_name": row[6],
            "state": "pending"
        }
