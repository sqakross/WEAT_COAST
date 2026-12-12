
import sqlite3
import time

from services.terminal_scanner_inventory_runtime_v1 import (
    read_snapshot,
    require_fresh_snapshot,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE,
    approve,
)

from services.terminal_maintenance_admin_v1 import (
    authorization,
)

from services.terminal_maintenance_policy_v1 import (
    plan_delete,
)

from services.terminal_maintenance_recovery_v1 import (
    housekeeping,
)


def _require_transaction(connection):

    if not isinstance(connection, sqlite3.Connection):
        raise TypeError("SQLite connection required")

    if not connection.in_transaction:
        raise RuntimeError("Active transaction required")

    if connection.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0] != 1:
        raise RuntimeError("Foreign keys required")

    if connection.execute(
        "PRAGMA recursive_triggers"
    ).fetchone()[0] != 1:
        raise RuntimeError("Recursive triggers required")


def _require_id(value):

    if type(value) is not int or value <= 0:
        raise ValueError("Invalid identifier")

    return value


def _authorize(connection, actor_id, terminal_id, action):

    _require_id(actor_id)
    _require_id(terminal_id)

    authorize = authorization(
        connection,
        actor_id,
    )

    if authorize(
        actor_id,
        terminal_id,
        action,
    ) is not True:

        raise PermissionError(
            "Scanner management permission denied"
        )

    return authorize


def _can(connection, actor_id, terminal_id, action):

    try:

        _authorize(
            connection,
            actor_id,
            terminal_id,
            action,
        )

        return True

    except PermissionError:

        return False


def _bindings(connection, terminal_id):

    rows = connection.execute(
        "SELECT fingerprint_id,user_id,state "
        "FROM wccr_terminal_fingerprint_v1 "
        "WHERE terminal_id=? "
        "ORDER BY fingerprint_id",
        (terminal_id,),
    ).fetchall()

    return [
        {
            "fingerprint_id": row[0],
            "user_id": row[1],
            "state": row[2],
        }
        for row in rows
    ]


def _pending(connection, terminal_id):

    rows = connection.execute(
        "SELECT approval_id,action,state,target_id,"
        "created_at,expires_at,dispatched_at "
        "FROM " + TABLE +
        " WHERE terminal_id=? "
        "AND state IN "
        "('approved','dispatched','recovery_required') "
        "ORDER BY created_at",
        (terminal_id,),
    ).fetchall()

    if len(rows) > 1:
        raise RuntimeError(
            "Multiple unresolved maintenance approvals"
        )

    if not rows:
        return None

    row = rows[0]

    return dict(zip(
        (
            "approval_id",
            "action",
            "state",
            "target_id",
            "created_at",
            "expires_at",
            "dispatched_at",
        ),
        row,
    ))


def _plan_allowed(
    connection,
    terminal_id,
    physical,
    action,
    target_id=None,
):

    try:

        plan_delete(
            connection,
            terminal_id=terminal_id,
            physical_inventory=physical,
            action=action,
            target_id=target_id,
        )

        return True

    except (ValueError, PermissionError):

        return False


def management_state(
    connection,
    *,
    actor_id,
    terminal_id,
):

    _require_transaction(connection)

    _require_id(actor_id)
    _require_id(terminal_id)

    can_delete = _can(
        connection,
        actor_id,
        terminal_id,
        "delete_one",
    )

    can_clear = _can(
        connection,
        actor_id,
        terminal_id,
        "delete_all",
    )

    if not (can_delete or can_clear):

        raise PermissionError(
            "Scanner management permission denied"
        )

    now = int(time.time())

    snapshot = read_snapshot(
        connection,
        terminal_id=terminal_id,
        now=now,
    )

    bindings = _bindings(
        connection,
        terminal_id,
    )

    pending = _pending(
        connection,
        terminal_id,
    )

    active = {
        item["fingerprint_id"]
        for item in bindings
        if item["state"] == "active"
    }

    reserved = {
        item["fingerprint_id"]
        for item in bindings
        if item["state"] == "pending"
    }

    recovery = {
        item["fingerprint_id"]
        for item in bindings
        if item["state"] == "recovery_required"
    }

    state = {
        "terminal_id": terminal_id,
        "snapshot_available": snapshot is not None,
        "snapshot_fresh": False,
        "snapshot_request_id": None,
        "captured_at": None,
        "physical_count": None,
        "physical_inventory": None,
        "active_ids": sorted(active),
        "pending_ids": sorted(reserved),
        "recovery_ids": sorted(recovery),
        "unassigned_ids": None,
        "missing_active_ids": None,
        "recovery_present_ids": None,
        "deletable_ids": [],
        "clear_all_allowed": False,
        "maintenance": pending,
        "bindings": bindings,
    }

    if snapshot is None:
        return state

    physical = list(
        snapshot["physical_inventory"]
    )

    physical_set = set(physical)

    state.update({
        "snapshot_fresh": bool(snapshot["fresh"]),
        "snapshot_request_id": snapshot["request_id"],
        "captured_at": snapshot["captured_at"],
        "physical_count": len(physical),
        "physical_inventory": physical,
        "unassigned_ids": sorted(
            physical_set - active - reserved - recovery
        ),
        "missing_active_ids": sorted(
            active - physical_set
        ),
        "recovery_present_ids": sorted(
            recovery & physical_set
        ),
    })

    unfinished = connection.execute(
        "SELECT COUNT(*) "
        "FROM wccr_terminal_enrollment_intent_v1 "
        "WHERE terminal_id=? "
        "AND state IN ('queued','reserved')",
        (terminal_id,),
    ).fetchone()[0]

    if (
        not state["snapshot_fresh"]
        or pending is not None
        or unfinished
        or reserved
        or state["missing_active_ids"]
    ):

        return state

    if can_delete:

        state["deletable_ids"] = [
            fingerprint_id
            for fingerprint_id in physical
            if fingerprint_id not in active
            and _plan_allowed(
                connection,
                terminal_id,
                physical,
                "delete_one",
                fingerprint_id,
            )
        ]

    if can_clear and physical and not active:

        state["clear_all_allowed"] = (
            _plan_allowed(
                connection,
                terminal_id,
                physical,
                "delete_all",
            )
        )

    return state


def approve_management(
    connection,
    *,
    actor_id,
    terminal_id,
    action,
    target_id,
    snapshot_request_id,
    reason,
):

    _require_transaction(connection)

    if action not in ("delete_one", "delete_all"):
        raise ValueError("Unsupported scanner action")

    if action == "delete_one":
        _require_id(target_id)

    elif target_id is not None:
        raise ValueError("Unexpected fingerprint target")

    if (
        type(reason) is not str
        or not reason.strip()
        or len(reason.strip()) > 256
    ):
        raise ValueError("Valid reason required")

    if (
        type(snapshot_request_id) is not str
        or not snapshot_request_id
    ):
        raise ValueError("Snapshot identity required")

    authorize = _authorize(
        connection,
        actor_id,
        terminal_id,
        action,
    )

    now = int(time.time())

    housekeeping(
        connection,
        terminal_id=terminal_id,
        now=now,
    )

    snapshot = require_fresh_snapshot(
        connection,
        terminal_id=terminal_id,
        now=now,
    )

    if snapshot["request_id"] != snapshot_request_id:

        raise ValueError(
            "Scanner inventory changed; refresh required"
        )

    if _pending(connection, terminal_id) is not None:

        raise ValueError(
            "Unresolved maintenance approval"
        )

    physical = list(
        snapshot["physical_inventory"]
    )

    # Never accept physical inventory supplied by
    # the browser. Use the authenticated server snapshot.

    plan_delete(
        connection,
        terminal_id=terminal_id,
        physical_inventory=physical,
        action=action,
        target_id=target_id,
    )

    result = approve(
        connection,
        actor_id=actor_id,
        terminal_id=terminal_id,
        scanner_uid=snapshot["scanner_uid"],
        key_id=snapshot["key_id"],
        action=action,
        target_id=target_id,
        physical_inventory=physical,
        reason=reason.strip(),
        now=now,
        authorize=authorize,
    )

    approval_id = (
        result
        if type(result) is str
        else result["approval_id"]
    )

    return {
        "approval_id": approval_id,
        "state": "approved",
        "terminal_id": terminal_id,
        "action": action,
        "target_id": target_id,
    }
