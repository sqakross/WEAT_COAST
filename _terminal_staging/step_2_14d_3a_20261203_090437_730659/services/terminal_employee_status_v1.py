
import sqlite3

from services.terminal_erp_bridge_v1 import (
    TerminalErpBridge
)


def employee_status_bulk(connection, authorization, employee_ids):
    if not isinstance(connection, sqlite3.Connection):
        raise TypeError("SQLite connection required")

    if not isinstance(authorization, TerminalErpBridge):
        raise TypeError("Terminal authorization required")

    if authorization.connection is not connection:
        raise PermissionError("Authorization connection mismatch")

    if not connection.in_transaction:
        raise RuntimeError("Active transaction required")

    if connection.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0] != 1:
        raise RuntimeError("Foreign keys required")

    if authorization.runtime_enabled is not True:
        return {}

    requested = set()

    for user_id in employee_ids:
        if type(user_id) is not int or user_id <= 0:
            raise ValueError("Invalid employee identity")
        requested.add(user_id)

    if not requested:
        return {}

    allowed = [
        user_id
        for user_id in sorted(requested)
        if authorization(
            authorization.actor_id,
            "terminal_employee_view",
            None,
            user_id
        ) is True
    ]

    if not allowed:
        return {}

    result = {}

    # Bound parameters only. Chunk large employee lists.
    for offset in range(0, len(allowed), 500):

        batch = allowed[offset:offset + 500]
        placeholders = ",".join("?" for _ in batch)

        sql = '''
            SELECT
                u.id,
                u.employee_time_tracking_enabled,
                COALESCE(p.enabled, 0),
                COALESCE(p.enrollment_allowed, 0),
                COALESCE(p.replacement_allowed, 0),
                f.finger_slot,
                f.state,
                f.verified_at,
                COALESCE(t.enabled, 0)
            FROM "user" AS u
            LEFT JOIN wccr_terminal_employee_policy_v1 AS p
                ON p.user_id = u.id
            LEFT JOIN wccr_terminal_fingerprint_v1 AS f
                ON f.user_id = u.id
            LEFT JOIN wccr_terminals_v1 AS t
                ON t.id = f.terminal_id
            WHERE u.id IN (''' + placeholders + ''')
              AND LOWER(TRIM(u.role)) != 'technician'
            ORDER BY u.id, f.finger_slot, f.id
        '''

        rows = connection.execute(sql, batch).fetchall()

        for row in rows:

            (
                user_id,
                tracking,
                enabled,
                enrollment,
                replacement,
                finger_slot,
                state,
                verified_at,
                terminal_enabled
            ) = row

            if user_id not in result:

                result[user_id] = {
                    "time_tracking_enabled": tracking == 1,
                    "enabled": enabled == 1,
                    "enrollment_allowed": enrollment == 1,
                    "replacement_allowed": replacement == 1,
                    "registered_count": 0,
                    "usable_count": 0,
                    "slots": [
                        {
                            "slot": 1,
                            "state": "not_registered",
                            "usable": False,
                            "replacement_required": False
                        },
                        {
                            "slot": 2,
                            "state": "not_registered",
                            "usable": False,
                            "replacement_required": False
                        }
                    ]
                }

            if finger_slot is None:
                continue

            if finger_slot not in (1, 2):
                raise RuntimeError("Invalid fingerprint slot")

            slot = result[user_id]["slots"][finger_slot - 1]

            if state == "revoked":
                if slot["state"] == "not_registered":
                    slot["replacement_required"] = True
                continue

            if state not in (
                "pending",
                "active",
                "recovery_required"
            ):
                raise RuntimeError("Unknown fingerprint state")

            if slot["state"] != "not_registered":
                raise RuntimeError("Duplicate live fingerprint slot")

            slot["state"] = state
            slot["replacement_required"] = False

            slot["usable"] = (
                state == "active"
                and verified_at is not None
                and terminal_enabled == 1
                and enabled == 1
                and tracking == 1
            )

        for user_id in batch:

            if user_id not in result:
                continue

            item = result[user_id]

            item["registered_count"] = sum(
                slot["state"] == "active"
                for slot in item["slots"]
            )

            item["usable_count"] = sum(
                slot["usable"]
                for slot in item["slots"]
            )

    return result
