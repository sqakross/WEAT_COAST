"""Atomic employee fingerprint deletion approval storage.

Staged service. Do not expose through HTTP until dispatch,
confirmation, recovery and attendance guards are installed.
"""

from services.terminal_employee_delete_approval_v1 import (
    prepare_employee_delete,
)

from services.terminal_employee_delete_storage_v1 import (
    TABLE as EMPLOYEE_TABLE,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE as APPROVAL_TABLE,
    transaction,
    encode,
)

def store_employee_delete(
    db, *,
    actor_id,
    terminal_id,
    user_id,
    finger_slot,
    target_id,
    snapshot_request_id,
    reason,
    native_intent_id=None,
):
    transaction(db)

    if db.execute(
        "PRAGMA recursive_triggers"
    ).fetchone()[0] != 1:
        raise RuntimeError("Recursive triggers required")

    db.execute("SAVEPOINT employee_delete_store_v1")

    try:
        plan = prepare_employee_delete(
            db,
            actor_id=actor_id,
            terminal_id=terminal_id,
            user_id=user_id,
            finger_slot=finger_slot,
            target_id=target_id,
            snapshot_request_id=snapshot_request_id,
            reason=reason,
            native_intent_id=native_intent_id,
        )

        if (
            plan["operation"] != "employee_delete"
            or plan["state"] != "prepared"
            or plan["action"] != "delete_one"
            or plan["actor_id"] != actor_id
            or plan["terminal_id"] != terminal_id
            or plan["user_id"] != user_id
            or plan["finger_slot"] != finger_slot
            or plan["target_id"] != target_id
        ):
            raise RuntimeError("Prepared approval mismatch")

        db.execute(
            f"""
            INSERT INTO {APPROVAL_TABLE} (
                approval_id,
                terminal_id,
                scanner_uid,
                key_id,
                actor_id,
                action,
                target_id,
                before_json,
                after_json,
                reason,
                created_at,
                expires_at,
                state
            )
            VALUES (
                ?,?,?,?,?,?,?,?,?,?,?,?,'approved'
            )
            """,
            (
                plan["approval_id"],
                plan["terminal_id"],
                plan["scanner_uid"],
                plan["key_id"],
                plan["actor_id"],
                plan["action"],
                plan["target_id"],
                encode(plan["before"]),
                encode(plan["expected_after"]),
                plan["reason"],
                plan["created_at"],
                plan["expires_at"],
            ),
        )

        db.execute(
            f"""
            INSERT INTO {EMPLOYEE_TABLE} (
                approval_id,
                binding_id,
                terminal_id,
                user_id,
                finger_slot,
                fingerprint_id,
                binding_verified_at,
                snapshot_request_id,
                created_at
            )
            VALUES (?,?,?,?,?,?,?,?,?)
            """,
            (
                plan["approval_id"],
                plan["binding_id"],
                plan["terminal_id"],
                plan["user_id"],
                plan["finger_slot"],
                plan["target_id"],
                plan["binding_verified_at"],
                plan["snapshot_request_id"],
                plan["created_at"],
            ),
        )

        result = {
            "approval_id": plan["approval_id"],
            "operation": "employee_delete",
            "state": "approved",
            "terminal_id": plan["terminal_id"],
            "user_id": plan["user_id"],
            "binding_id": plan["binding_id"],
            "finger_slot": plan["finger_slot"],
            "target_id": plan["target_id"],
            "expires_at": plan["expires_at"],
        }

    except BaseException:
        db.execute("ROLLBACK TO employee_delete_store_v1")
        db.execute("RELEASE employee_delete_store_v1")
        raise

    else:
        db.execute("RELEASE employee_delete_store_v1")
        return result
