"""Employee-scoped fingerprint deletion policy.

Validation only. No authorization grants, database writes,
scanner commands or changes to existing maintenance policy.
"""

from services.terminal_maintenance_policy_v1 import (
    require,
    identity,
    fingerprint_id,
    inventory,
)

import sqlite3


def plan_employee_delete(
    connection,
    *,
    terminal_id,
    user_id,
    finger_slot,
    target_id,
    physical_inventory,
):
    identity(terminal_id)
    identity(user_id)
    fingerprint_id(target_id)

    require(
        type(finger_slot) is int
        and finger_slot in (1, 2),
        "Invalid employee fingerprint slot"
    )

    require(
        isinstance(connection, sqlite3.Connection),
        "SQLite connection required"
    )

    require(
        connection.in_transaction,
        "Active transaction required"
    )

    require(
        connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] == 1,
        "Foreign keys required"
    )

    before = inventory(physical_inventory)

    require(
        target_id in before,
        "Target fingerprint missing from scanner"
    )

    rows = connection.execute(
        """
        SELECT user_id, finger_slot, fingerprint_id,
               state, verified_at
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=?
          AND state != 'revoked'
        """,
        (terminal_id,)
    ).fetchall()

    active = set()
    occupied = set()
    employee_slots = set()
    matched = []

    for owner, slot, fid, state, verified in rows:

        require(
            state in (
                "active",
                "pending",
                "recovery_required",
            ),
            "Unknown live fingerprint state"
        )

        require(
            state == "active",
            "Unfinished enrollment or recovery exists"
        )

        identity(owner)
        fingerprint_id(fid)

        require(
            type(slot) is int and slot in (1, 2),
            "Invalid live fingerprint slot"
        )

        require(
            fid not in occupied,
            "Conflicting live fingerprint ID"
        )

        require(
            (owner, slot) not in employee_slots,
            "Conflicting employee fingerprint slot"
        )

        occupied.add(fid)
        employee_slots.add((owner, slot))
        active.add(fid)

        if fid == target_id:

            require(
                owner == user_id,
                "Fingerprint belongs to another employee"
            )

            require(
                slot == finger_slot,
                "Fingerprint slot mismatch"
            )

            require(
                verified is not None,
                "Fingerprint binding not verified"
            )

            matched.append((owner, slot, fid))

    require(
        len(matched) == 1,
        "Unique active employee binding required"
    )

    require(
        active.issubset(set(before)),
        "Active ERP binding missing from scanner"
    )

    unfinished = connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_enrollment_intent_v1
        WHERE terminal_id=?
          AND state IN (
              'queued',
              'reserved',
              'recovery_required'
          )
        LIMIT 1
        """,
        (terminal_id,)
    ).fetchone()

    require(
        unfinished is None,
        "Unfinished enrollment blocks employee deletion"
    )

    after = tuple(
        fid for fid in before
        if fid != target_id
    )

    require(
        (active - {target_id}).issubset(set(after)),
        "Another active fingerprint would be removed"
    )

    return {
        "terminal_id": terminal_id,
        "user_id": user_id,
        "finger_slot": finger_slot,
        "target_id": target_id,
        "action": "delete_one",
        "before": before,
        "expected_after": after,
    }
