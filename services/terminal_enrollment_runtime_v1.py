"""WCCR enrollment runtime authorization.

Only for authenticated, guarded terminal operations.
Actor identity is resolved from persisted ERP enrollment intent.
"""

import sqlite3

from services.erp_permission_registry import ERP_PERMISSION_INDEX

from services.terminal_permission_registry_v1 import (
    PERMISSION_CODES,
)

from services.terminal_erp_bridge_v1 import (
    TerminalErpBridge,
)


def require_transaction(connection):

    if not isinstance(connection, sqlite3.Connection):
        raise TypeError("SQLite connection required")

    if not connection.in_transaction:
        raise RuntimeError("Active transaction required")

    if connection.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0] != 1:
        raise RuntimeError("Foreign keys required")


def valid_id(value):
    return type(value) is int and value > 0


def authorization_factory(connection):

    require_transaction(connection)

    def authorize(actor_id, action, terminal_id, user_id):

        require_transaction(connection)

        if not all(
            valid_id(value)
            for value in (actor_id, terminal_id, user_id)
        ):
            return False

        if action not in ("enroll", "replace", "recover"):
            return False

        rows = connection.execute(
            """
            SELECT actor_id
            FROM wccr_terminal_enrollment_intent_v1
            WHERE terminal_id=?
              AND user_id=?
              AND state IN ('queued','reserved')
            """,
            (terminal_id, user_id)
        ).fetchall()

        if len(rows) != 1:
            return False

        if rows[0][0] != actor_id:
            return False

        def account_active(uid):

            if not valid_id(uid):
                return False

            # Current ERP User inherits UserMixin.is_active.
            # Account existence is checked in the same transaction.
            return connection.execute(
                'SELECT 1 FROM "user" WHERE id=?',
                (uid,)
            ).fetchone() is not None

        bridge = TerminalErpBridge(
            connection,
            authenticated_actor_id=rows[0][0],
            account_active=account_active,
            permission_registered=lambda code: (
                code in PERMISSION_CODES
                and code in ERP_PERMISSION_INDEX
            ),
            runtime_enabled=True
        )

        if action == "recover":
            recovery_rows = connection.execute(
                """
                SELECT i.id
                FROM wccr_terminal_enrollment_intent_v1 i
                JOIN wccr_terminal_enrollment_binding_v1 b
                  ON b.binding_id=i.binding_id
                JOIN wccr_terminal_fingerprint_v1 f
                  ON f.id=i.binding_id
                WHERE i.terminal_id=?
                  AND i.user_id=?
                  AND i.actor_id=?
                  AND i.state='reserved'
                  AND b.terminal_id=i.terminal_id
                  AND b.user_id=i.user_id
                  AND b.actor_id=i.actor_id
                  AND b.finger_slot=i.finger_slot
                  AND f.terminal_id=i.terminal_id
                  AND f.user_id=i.user_id
                  AND f.created_by=i.actor_id
                  AND f.finger_slot=i.finger_slot
                  AND f.fingerprint_id=b.fingerprint_id
                  AND f.state='pending'
                """,
                (terminal_id,user_id,actor_id)
            ).fetchall()
            if len(recovery_rows) != 1:
                return False

        return bridge(
            actor_id,
            action,
            terminal_id,
            user_id
        ) is True

    return authorize


def evidence_factory(connection, context):

    require_transaction(connection)

    if context.get("action") != "ENROLLMENT_CONFIRM":

        def reject_evidence(binding, evidence):
            return False

        return reject_evidence

    terminal_id = context["terminal_id"]
    session_id = context["session_id"]
    key_id = context["key_id"]
    scanner_uid = context["scanner_uid"]

    def verify_evidence(binding, evidence):

        require_transaction(connection)

        if type(binding) is not dict:
            return False

        if type(evidence) is not dict:
            return False

        expected = {
            "empty_before",
            "enroll_ack",
            "occupied_after"
        }

        if set(evidence) != expected:
            return False

        if not all(
            evidence[name] is True
            for name in expected
        ):
            return False

        if binding.get("terminal_id") != terminal_id:
            return False

        user_id = binding.get("user_id")
        fingerprint_id = binding.get("fingerprint_id")

        if not valid_id(user_id):
            return False

        if not valid_id(fingerprint_id):
            return False

        rows = connection.execute(
            """
            SELECT b.binding_id
            FROM wccr_terminal_enrollment_binding_v1 b
            JOIN wccr_terminal_enrollment_intent_v1 i
              ON i.binding_id=b.binding_id
            JOIN wccr_terminal_fingerprint_v1 f
              ON f.id=b.binding_id
            WHERE b.terminal_id=?
              AND b.user_id=?
              AND b.fingerprint_id=?
              AND b.session_id=?
              AND b.key_id=?
              AND b.scanner_uid=?
              AND i.state='reserved'
              AND f.state='pending'
              AND i.terminal_id=b.terminal_id
              AND i.user_id=b.user_id
              AND i.actor_id=b.actor_id
              AND i.finger_slot=b.finger_slot
              AND f.terminal_id=b.terminal_id
              AND f.user_id=b.user_id
              AND f.fingerprint_id=b.fingerprint_id
              AND f.created_by=b.actor_id
              AND f.finger_slot=b.finger_slot
            """,
            (
                terminal_id,
                user_id,
                fingerprint_id,
                session_id,
                key_id,
                scanner_uid
            )
        ).fetchall()

        if len(rows) != 1:
            return False

        return binding.get("id") == rows[0][0]

    return verify_evidence
