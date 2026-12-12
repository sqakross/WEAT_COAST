"""Employee fingerprint deletion confirmation V1.

Only verified physical inventory may authorize binding revocation.
Staged until HTTP, recovery and attendance integration.
"""

from datetime import datetime, timezone

from services.terminal_employee_delete_dispatch_v1 import (
    load_employee_identity,
    require_active_binding,
)

from services.terminal_maintenance_policy_v1 import (
    require,
    inventory,
    verify_after,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE as APPROVAL_TABLE,
    transaction,
    load,
    match_context,
    decode,
)


def require_confirmation_inventory(
    db, approval, employee, physical_inventory
):
    actual = inventory(physical_inventory)

    expected = decode(approval["after_json"])
    before = decode(approval["before_json"])
    target = employee["fingerprint_id"]

    require(
        target in before
        and expected == tuple(
            item for item in before if item != target
        ),
        "Invalid employee deletion inventory plan"
    )

    if actual != expected:
        return False

    verify_after(
        {"expected_after": expected},
        actual,
    )

    rows = db.execute(
        """
        SELECT id,fingerprint_id,state,verified_at
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=?
          AND state!='revoked'
        """,
        (employee["terminal_id"],)
    ).fetchall()

    for binding_id, fingerprint_id, state, verified_at in rows:
        if binding_id == employee["binding_id"]:
            continue

        if (
            state != "active"
            or verified_at is None
            or fingerprint_id not in actual
        ):
            return False

    return True


def revoke_confirmed_binding(
    db, approval, employee, now
):
    transaction(db)

    require_active_binding(
        db, approval, employee
    )

    timestamp = datetime.fromtimestamp(
        now, timezone.utc
    ).isoformat()

    updated = db.execute(
        """
        UPDATE wccr_terminal_fingerprint_v1
        SET state='revoked',
            revoked_at=?
        WHERE id=?
          AND terminal_id=?
          AND user_id=?
          AND finger_slot=?
          AND fingerprint_id=?
          AND state='active'
          AND verified_at=?
        """,
        (
            timestamp,
            employee["binding_id"],
            employee["terminal_id"],
            employee["user_id"],
            employee["finger_slot"],
            employee["fingerprint_id"],
            employee["binding_verified_at"],
        )
    )

    require(
        updated.rowcount == 1,
        "Employee binding revocation failed"
    )

    audit_reason = (
        "Physical fingerprint deletion confirmed; "
        "approval=" + approval["approval_id"]
        + "; binding=" + str(employee["binding_id"])
        + "; slot=" + str(employee["finger_slot"])
        + "; fingerprint=" + str(employee["fingerprint_id"])
        + "; reason=" + approval["reason"]
    )

    db.execute(
        """
        INSERT INTO wccr_terminal_audit_v1 (
            terminal_id,
            actor_user_id,
            target_user_id,
            action,
            reason,
            created_at
        )
        VALUES (?,?,?,?,?,?)
        """,
        (
            employee["terminal_id"],
            approval["actor_id"],
            employee["user_id"],
            "employee_fingerprint_deleted",
            audit_reason,
            timestamp,
        )
    )


def complete_employee_delete(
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
        "MAINTENANCE_CONFIRM"
    )

    require(
        approval["state"] == "dispatched",
        "Operation not dispatched"
    )

    require(
        approval["dispatched_at"] is not None
        and now >= approval["dispatched_at"],
        "Invalid confirmation time"
    )

    employee = load_employee_identity(
        db, approval_id
    )

    require_active_binding(
        db, approval, employee
    )

    db.execute("SAVEPOINT employee_delete_confirm_v1")

    try:
        verified = require_confirmation_inventory(
            db,
            approval,
            employee,
            physical_inventory,
        )

        if not verified:
            updated = db.execute(
                f"""
                UPDATE {APPROVAL_TABLE}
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
            }

        else:
            revoke_confirmed_binding(
                db,
                approval,
                employee,
                now,
            )

            updated = db.execute(
                f"""
                UPDATE {APPROVAL_TABLE}
                SET state='completed',
                    completed_at=?
                WHERE approval_id=?
                  AND state='dispatched'
                """,
                (now, approval_id)
            )

            require(
                updated.rowcount == 1,
                "Completion failed"
            )

            result = {
                "state": "completed",
                "approval_id": approval_id,
                "terminal_id": approval["terminal_id"],
            }

    except BaseException:
        db.execute(
            "ROLLBACK TO employee_delete_confirm_v1"
        )
        db.execute(
            "RELEASE employee_delete_confirm_v1"
        )
        raise

    else:
        db.execute(
            "RELEASE employee_delete_confirm_v1"
        )
        return result
