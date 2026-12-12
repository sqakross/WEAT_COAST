"""Employee fingerprint deletion dispatch V1.

Staged service. Requires verified signed terminal context.
No HTTP registration or direct scanner communication.
"""

from services.terminal_employee_delete_storage_v1 import (
    TABLE as EMPLOYEE_TABLE,
)

from services.terminal_employee_delete_policy_v1 import (
    plan_employee_delete,
)

from services.terminal_maintenance_policy_v1 import (
    require,
    verify_before,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE as APPROVAL_TABLE,
    transaction,
    load,
    match_context,
    authorize_actor,
    decode,
)


def load_employee_identity(db, approval_id):
    transaction(db)

    cursor = db.execute(
        f"""
        SELECT *
        FROM {EMPLOYEE_TABLE}
        WHERE approval_id=?
        """,
        (approval_id,)
    )

    row = cursor.fetchone()

    require(
        row is not None,
        "Employee deletion identity missing"
    )

    return dict(zip(
        (column[0] for column in cursor.description),
        row
    ))


def require_active_binding(db, approval, employee):
    require(
        approval["approval_id"] == employee["approval_id"]
        and approval["terminal_id"] == employee["terminal_id"]
        and approval["action"] == "delete_one"
        and approval["target_id"] == employee["fingerprint_id"]
        and approval["created_at"] == employee["created_at"],
        "Employee approval identity mismatch"
    )

    rows = db.execute(
        """
        SELECT id,terminal_id,user_id,finger_slot,
               fingerprint_id,state,verified_at
        FROM wccr_terminal_fingerprint_v1
        WHERE id=?
        """,
        (employee["binding_id"],)
    ).fetchall()

    expected = (
        employee["binding_id"],
        employee["terminal_id"],
        employee["user_id"],
        employee["finger_slot"],
        employee["fingerprint_id"],
        "active",
        employee["binding_verified_at"],
    )

    require(
        len(rows) == 1
        and tuple(rows[0]) == expected,
        "Employee fingerprint binding changed"
    )


def dispatch_employee_delete(
    db, *,
    approval_id,
    context,
    physical_inventory,
    authorize,
):
    transaction(db)

    require(
        db.execute(
            "PRAGMA recursive_triggers"
        ).fetchone()[0] == 1,
        "Recursive triggers required"
    )

    approval = load(db, approval_id)

    now = match_context(
        approval,
        context,
        "MAINTENANCE_DISPATCH"
    )

    require(
        approval["state"] == "approved",
        "Approval already used"
    )

    require(
        approval["created_at"] <= now < approval["expires_at"],
        "Approval expired"
    )

    employee = load_employee_identity(
        db, approval_id
    )

    authorize_actor(
        authorize,
        approval["actor_id"],
        approval["terminal_id"],
        approval["action"],
    )

    require_active_binding(
        db, approval, employee
    )

    plan = plan_employee_delete(
        db,
        terminal_id=employee["terminal_id"],
        user_id=employee["user_id"],
        finger_slot=employee["finger_slot"],
        target_id=employee["fingerprint_id"],
        physical_inventory=physical_inventory,
    )

    verify_before(
        {"before": decode(approval["before_json"])},
        physical_inventory,
    )

    require(
        plan["expected_after"]
        == decode(approval["after_json"]),
        "Approved deletion plan changed"
    )

    result = {
        "approval_id": approval_id,
        "terminal_id": approval["terminal_id"],
        "scanner_uid": approval["scanner_uid"],
        "action": "delete_one",
        "target_id": employee["fingerprint_id"],
        "before": plan["before"],
        "expected_after": plan["expected_after"],
        "expires_at": approval["expires_at"],
    }

    updated = db.execute(
        f"""
        UPDATE {APPROVAL_TABLE}
        SET state='dispatched',
            dispatched_at=?
        WHERE approval_id=?
          AND state='approved'
        """,
        (now, approval_id)
    )

    require(
        updated.rowcount == 1,
        "Approval consumption failed"
    )

    return result
