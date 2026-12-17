
"""WCCR native terminal administration safety checks."""

import sqlite3

BUSY_RULES = (
    (
        "wccr_terminal_enrollment_intent_v1",
        ("queued", "reserved", "recovery_required"),
    ),
    (
        "wccr_terminal_fingerprint_v1",
        ("pending", "recovery_required"),
    ),
    (
        'wccr_terminal_employee_delete_intent_v1',
        ("waiting_inventory",),
    ),
    (
        'wccr_terminal_maintenance_approval_v1',
        ("approved", "dispatched", "recovery_required"),
    ),
)


def require_transaction(connection):

    if (
        not isinstance(connection, sqlite3.Connection)
        or not connection.in_transaction
        or connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] != 1
    ):
        raise PermissionError("Invalid terminal transaction")


def valid_id(value):

    return type(value) is int and value > 0


def terminal_busy(connection, terminal_id):

    require_transaction(connection)

    if not valid_id(terminal_id):
        raise PermissionError("Invalid terminal identity")

    for table, states in BUSY_RULES:

        placeholders = ",".join("?" for _ in states)

        row = connection.execute(
            "SELECT 1 FROM " + table
            + " WHERE terminal_id=?"
            + " AND state IN (" + placeholders + ")"
            + " LIMIT 1",
            (terminal_id, *states),
        ).fetchone()

        if row is not None:
            return True

    return False


def slot_facts(connection, user_id, finger_slot):

    require_transaction(connection)

    if (
        not valid_id(user_id)
        or type(finger_slot) is not int
        or finger_slot not in (1, 2)
    ):
        raise PermissionError("Invalid employee slot")

    occupied = connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_fingerprint_v1
        WHERE user_id=?
          AND finger_slot=?
          AND state != 'revoked'
        LIMIT 1
        """,
        (user_id, finger_slot),
    ).fetchone() is not None

    historical = connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_fingerprint_v1
        WHERE user_id=?
          AND finger_slot=?
          AND state='revoked'
          AND verified_at IS NOT NULL
        LIMIT 1
        """,
        (user_id, finger_slot),
    ).fetchone() is not None

    return occupied, historical


def foreign_slot_occupied(
    connection, terminal_id, user_id, finger_slot
):

    require_transaction(connection)

    if (
        not valid_id(terminal_id)
        or not valid_id(user_id)
        or type(finger_slot) is not int
        or finger_slot not in (1, 2)
    ):
        raise PermissionError("Invalid employee slot")

    return connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id != ?
          AND user_id=?
          AND finger_slot=?
          AND state != 'revoked'
        LIMIT 1
        """,
        (terminal_id, user_id, finger_slot),
    ).fetchone() is not None


# WCCR_NATIVE_EXPIRATION_HOUSEKEEPING_V1

def expire_native_waiting(connection, terminal_id):

    import time

    from services.terminal_employee_delete_intent_v1 import (
        expire_waiting,
    )

    require_transaction(connection)

    if not valid_id(terminal_id):
        raise PermissionError("Invalid terminal identity")

    if connection.execute(
        "PRAGMA recursive_triggers"
    ).fetchone()[0] != 1:
        raise PermissionError("Recursive triggers required")

    now = int(time.time())

    connection.execute(
        "SAVEPOINT wccr_native_housekeeping_v1"
    )

    try:

        expire_waiting(
            connection,
            terminal_id,
            now,
        )

        connection.execute(
            "\n        UPDATE wccr_terminal_maintenance_approval_v1\n        SET state='expired'\n        WHERE terminal_id=?\n          AND state='approved'\n          AND expires_at<=?\n        ",
            (terminal_id, now),
        )

        connection.execute(
            "RELEASE wccr_native_housekeeping_v1"
        )

    except BaseException:

        connection.execute(
            "ROLLBACK TO wccr_native_housekeeping_v1"
        )

        connection.execute(
            "RELEASE wccr_native_housekeeping_v1"
        )

        raise
