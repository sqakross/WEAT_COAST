"""Employee fingerprint deletion recovery V1.

Reconciles verified physical inventory with an employee-specific
deletion approval. Never issues physical scanner commands.
Caller owns cryptographic admission and the outer transaction.
"""

from services.terminal_employee_delete_dispatch_v1 import (
    load_employee_identity,
    require_active_binding,
)

from services.terminal_employee_delete_confirmation_v1 import (
    require_confirmation_inventory,
    revoke_confirmed_binding,
)

from services.terminal_maintenance_policy_v1 import (
    require,
    identity,
    inventory,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE,
    transaction,
    load,
    decode,
    match_context,
)

from services.terminal_maintenance_recovery_v1 import (
    reconcile as reconcile_maintenance,
)


def require_revoked_binding(db, approval, employee):
    require(
        approval["approval_id"] == employee["approval_id"]
        and approval["terminal_id"] == employee["terminal_id"]
        and approval["action"] == "delete_one"
        and approval["target_id"] == employee["fingerprint_id"]
        and approval["created_at"] == employee["created_at"],
        "Employee recovery identity mismatch"
    )

    rows = db.execute(
        """
        SELECT terminal_id,user_id,finger_slot,
               fingerprint_id,state,verified_at,revoked_at
        FROM wccr_terminal_fingerprint_v1
        WHERE id=?
        """,
        (employee["binding_id"],)
    ).fetchall()

    require(
        len(rows) == 1,
        "Completed employee binding missing"
    )

    row = tuple(rows[0])

    require(
        row[:6] == (
            employee["terminal_id"],
            employee["user_id"],
            employee["finger_slot"],
            employee["fingerprint_id"],
            "revoked",
            employee["binding_verified_at"],
        )
        and row[6] is not None,
        "Completed employee binding not revoked"
    )


def reconcile_employee_delete(
    db, *,
    approval_id,
    context,
    physical_inventory,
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
        "MAINTENANCE_RECONCILE"
    )

    require(
        approval["state"] in (
            "dispatched",
            "recovery_required",
            "completed",
        ),
        "Operation was not dispatched"
    )

    require(
        approval["dispatched_at"] is not None,
        "Missing dispatch timestamp"
    )

    issued_at = identity(
        context.get("issued_at")
    )

    require(
        approval["dispatched_at"] <= issued_at <= now,
        "Stale reconciliation evidence"
    )

    require(
        now-issued_at <= 60,
        "Reconciliation evidence expired"
    )

    employee = load_employee_identity(
        db, approval_id
    )

    actual = inventory(physical_inventory)

    if approval["state"] == "completed":
        require_revoked_binding(
            db, approval, employee
        )

        return reconcile_maintenance(
            db,
            approval_id=approval_id,
            context=context,
            physical_inventory=actual,
        )

    require_active_binding(
        db, approval, employee
    )

    db.execute(
        "SAVEPOINT employee_delete_recovery_v1"
    )

    try:
        verified = require_confirmation_inventory(
            db,
            approval,
            employee,
            actual,
        )

        if not verified:

            if approval["state"] == "dispatched":

                updated = db.execute(
                    f"""
                    UPDATE {TABLE}
                    SET state='recovery_required'
                    WHERE approval_id=?
                      AND state='dispatched'
                    """,
                    (approval_id,)
                )

                require(
                    updated.rowcount == 1,
                    "Recovery transition failed"
                )

            result = {
                "state": "recovery_required",
                "approval_id": approval_id,
                "terminal_id": approval["terminal_id"],
            }

        else:

            revoke_confirmed_binding(
                db,
                approval,
                employee,
                now,
            )

            result = reconcile_maintenance(
                db,
                approval_id=approval_id,
                context=context,
                physical_inventory=actual,
            )

            require(
                result["state"] == "completed",
                "Employee recovery completion failed"
            )

    except BaseException:

        db.execute(
            "ROLLBACK TO employee_delete_recovery_v1"
        )

        db.execute(
            "RELEASE employee_delete_recovery_v1"
        )

        raise

    else:

        db.execute(
            "RELEASE employee_delete_recovery_v1"
        )

        return result
