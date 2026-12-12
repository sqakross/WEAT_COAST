"""WCCR terminal maintenance safety policy.

Pure validation layer. No HTTP endpoints, authorization grants,
database writes, or scanner commands.
"""

import sqlite3


class MaintenanceRejected(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise MaintenanceRejected(message)


def identity(value):
    require(
        type(value) is int and value > 0,
        "Invalid identity"
    )
    return value


def fingerprint_id(value):
    require(
        type(value) is int and 1 <= value <= 65534,
        "Invalid fingerprint ID"
    )
    return value


def inventory(values):
    require(
        type(values) in (list, tuple),
        "Missing inventory"
    )
    require(len(values) <= 256, "Inventory limit")

    result = tuple(sorted(
        fingerprint_id(value) for value in values
    ))

    require(
        len(result) == len(set(result)),
        "Duplicate fingerprint ID"
    )

    return result


def plan_delete(
    connection,
    *,
    terminal_id,
    physical_inventory,
    action,
    target_id=None,
):
    """Validate a proposed operation.

    Caller must provide authenticated administrator authorization,
    verified scanner evidence, and an active write transaction.
    This function alone does not authorize deletion.
    """

    identity(terminal_id)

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
        action in ("delete_one", "delete_all"),
        "Unknown maintenance action"
    )

    require(before, "Scanner already empty")

    rows = connection.execute(
        """
        SELECT fingerprint_id, state
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=?
        """,
        (terminal_id,)
    ).fetchall()

    active = set()
    pending = set()
    recovery = set()

    for raw_id, state in rows:

        require(
            state in (
                "active",
                "pending",
                "recovery_required",
                "revoked",
            ),
            "Unknown fingerprint state"
        )

        if state == "revoked":
            continue

        if raw_id is None and state == "pending":
            raise MaintenanceRejected(
                "Unfinished enrollment exists"
            )

        fid = fingerprint_id(raw_id)

        if state == "active":
            active.add(fid)

        elif state == "pending":
            pending.add(fid)

        elif state == "recovery_required":
            recovery.add(fid)

    require(
        not pending,
        "Unfinished enrollment exists"
    )

    require(
        not (active & recovery),
        "Conflicting fingerprint state"
    )

    require(
        active.issubset(set(before)),
        "Active ERP binding missing from scanner"
    )

    if action == "delete_all":

        require(
            target_id is None,
            "Unexpected target ID"
        )

        require(
            not active,
            "Active ERP bindings prevent full cleanup"
        )

        removed = before
        after = ()

    else:

        fid = fingerprint_id(target_id)

        require(
            fid in before,
            "Fingerprint not present"
        )

        require(
            fid not in active,
            "Active fingerprint deletion forbidden"
        )

        removed = (fid,)

        after = tuple(
            value for value in before
            if value != fid
        )

    return {
        "terminal_id": terminal_id,
        "action": action,
        "before": before,
        "remove": removed,
        "expected_after": after,
        "recovery_ids": tuple(
            sorted(recovery.intersection(removed))
        ),
    }


def verify_before(plan, current_inventory):

    require(
        inventory(current_inventory) == plan["before"],
        "Inventory changed after approval"
    )

    return True


def verify_after(plan, current_inventory):

    require(
        inventory(current_inventory)
        == plan["expected_after"],
        "Unexpected inventory after deletion"
    )

    return True