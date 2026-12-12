"""Internal recovery resolution transaction.

Not an HTTP endpoint.
Caller must authenticate the administrator and verify
fresh signed physical inventory using the terminal
session authorization service.

This module never deletes physical fingerprints.
"""

import sqlite3
from datetime import datetime, timezone


def resolve(
    connection,
    *,
    context,
    actor_id,
    binding_id,
    physical_inventory,
    authorize,
    verify_evidence
):
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError("SQLite connection required")

    if not connection.in_transaction:
        raise RuntimeError("Active transaction required")

    if connection.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0] != 1:
        raise RuntimeError("Foreign keys required")

    for value in (actor_id, binding_id):
        if type(value) is not int or value <= 0:
            raise ValueError("Invalid identity")

    if not isinstance(context, dict):
        raise ValueError("Invalid context")

    terminal_id = context.get("terminal_id")

    if type(terminal_id) is not int or terminal_id <= 0:
        raise ValueError("Invalid terminal identity")

    if type(physical_inventory) not in (list, tuple):
        raise ValueError("Invalid physical inventory")

    inventory = tuple(physical_inventory)

    if len(inventory) > 256:
        raise ValueError("Inventory too large")

    if any(
        type(item) is not int
        or not 1 <= item <= 65534
        for item in inventory
    ):
        raise ValueError("Invalid fingerprint ID")

    if len(set(inventory)) != len(inventory):
        raise ValueError("Duplicate physical ID")

    connection.execute(
        "SAVEPOINT wccr_recovery_resolution_v1"
    )

    try:
        row = connection.execute("""
            SELECT i.id,
                   i.user_id,
                   i.finger_slot,
                   b.fingerprint_id,
                   b.key_id,
                   b.scanner_uid
            FROM wccr_terminal_enrollment_intent_v1 i
            JOIN wccr_terminal_enrollment_binding_v1 b
              ON b.binding_id=i.binding_id
            JOIN wccr_terminal_fingerprint_v1 f
              ON f.id=i.binding_id
            WHERE i.binding_id=?
              AND i.terminal_id=?
              AND i.state='recovery_required'
              AND f.state='recovery_required'
              AND b.terminal_id=i.terminal_id
              AND b.user_id=i.user_id
              AND b.actor_id=i.actor_id
              AND b.finger_slot=i.finger_slot
              AND f.terminal_id=i.terminal_id
              AND f.user_id=i.user_id
              AND f.created_by=i.actor_id
              AND f.finger_slot=i.finger_slot
              AND f.fingerprint_id=b.fingerprint_id
        """, (binding_id, terminal_id)).fetchone()

        if row is None:
            raise PermissionError(
                "Recovery reservation unavailable"
            )

        intent_id, user_id, slot, fid, key, scanner = row

        if (
            context.get("key_id") != key
            or context.get("scanner_uid") != scanner
        ):
            raise PermissionError(
                "Recovery terminal identity mismatch"
            )

        if authorize(
            actor_id, terminal_id, user_id, "recover"
        ) is not True:
            raise PermissionError(
                "Recovery authorization denied"
            )

        if verify_evidence(
            context, binding_id, inventory
        ) is not True:
            raise PermissionError(
                "Verified inventory required"
            )

        if fid in inventory:
            raise PermissionError(
                "Fingerprint still physically occupied"
            )

        now = datetime.now(timezone.utc)

        cursor = connection.execute("""
            UPDATE wccr_terminal_fingerprint_v1
            SET state='revoked',
                revoked_at=?
            WHERE id=?
              AND terminal_id=?
              AND state='recovery_required'
        """, (
            now.strftime("%Y-%m-%d %H:%M:%S"),
            binding_id,
            terminal_id
        ))

        if cursor.rowcount != 1:
            raise RuntimeError(
                "Fingerprint state changed"
            )

        cursor = connection.execute("""
            UPDATE wccr_terminal_enrollment_intent_v1
            SET state='recovery_resolved',
                updated_at=?
            WHERE id=?
              AND binding_id=?
              AND state='recovery_required'
        """, (
            now.isoformat(),
            intent_id,
            binding_id
        ))

        if cursor.rowcount != 1:
            raise RuntimeError("Intent state changed")

        connection.execute("""
            INSERT INTO wccr_terminal_audit_v1
            (
                terminal_id,
                actor_user_id,
                target_user_id,
                action,
                reason,
                created_at
            )
            VALUES (?,?,?,?,?,?)
        """, (
            terminal_id,
            actor_id,
            user_id,
            "fingerprint_recovery_resolved",
            "Verified physical inventory: reserved ID absent",
            now.strftime("%Y-%m-%d %H:%M:%S")
        ))

        result = {
            "intent_id": intent_id,
            "binding_id": binding_id,
            "terminal_id": terminal_id,
            "user_id": user_id,
            "fingerprint_id": fid,
            "finger_slot": slot,
            "state": "recovery_resolved"
        }

        connection.execute(
            "RELEASE wccr_recovery_resolution_v1"
        )

        return result

    except BaseException:
        connection.execute(
            "ROLLBACK TO wccr_recovery_resolution_v1"
        )
        connection.execute(
            "RELEASE wccr_recovery_resolution_v1"
        )
        raise
