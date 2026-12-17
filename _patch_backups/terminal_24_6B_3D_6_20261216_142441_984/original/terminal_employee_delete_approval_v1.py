"""Employee-scoped deletion approval preparation.

This module does not enqueue, dispatch or execute scanner
operations. The returned plan must be consumed by a trusted
transactional integration that revalidates all identities.
"""

import secrets
import time

from services.terminal_employee_delete_policy_v1 import (
    plan_employee_delete,
)

from services.terminal_maintenance_policy_v1 import (
    require,
    identity,
    fingerprint_id,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE,
    TTL_SECONDS,
    transaction,
    token,
    authorize_actor,
)

from services.terminal_maintenance_admin_v1 import (
    authorization,
)

from services.terminal_scanner_inventory_runtime_v1 import (
    require_fresh_snapshot,
)



# WCCR_POST_MAINTENANCE_INVENTORY_V1
def require_post_maintenance_inventory(
    db, terminal_id, snapshot_request_id
):
    row = db.execute("""
        SELECT captured_at, accepted_at
        FROM wccr_terminal_scanner_inventory_v1
        WHERE terminal_id=?
          AND request_id=?
    """, (
        terminal_id, snapshot_request_id
    )).fetchone()

    require(
        row is not None,
        "Current scanner inventory required"
    )

    completed = db.execute("""
        SELECT MAX(completed_at)
        FROM wccr_terminal_maintenance_approval_v1
        WHERE terminal_id=?
          AND state='completed'
    """, (terminal_id,)).fetchone()[0]

    if completed is not None:
        require(
            row[0] > completed
            and row[1] > completed,
            "New scanner inventory required after maintenance"
        )

    return True


def prepare_employee_delete(
    db,
    *,
    actor_id,
    terminal_id,
    user_id,
    finger_slot,
    target_id,
    snapshot_request_id,
    reason,
):
    transaction(db)

    identity(actor_id)
    identity(terminal_id)
    identity(user_id)
    fingerprint_id(target_id)

    require(
        db.execute(
            "PRAGMA recursive_triggers"
        ).fetchone()[0] == 1,
        "Recursive triggers required"
    )

    require(
        type(reason) is str
        and 3 <= len(reason.strip()) <= 256,
        "Administrative reason required"
    )

    token(snapshot_request_id)

    authorize = authorization(db, actor_id)

    authorize_actor(
        authorize,
        actor_id,
        terminal_id,
        "delete_one"
    )

    now = int(time.time())

    snapshot = require_fresh_snapshot(
        db,
        terminal_id=terminal_id,
        now=now,
    )

    require(
        snapshot["request_id"] == snapshot_request_id,
        "Scanner inventory changed; refresh required"
    )

    require_post_maintenance_inventory(
        db,
        terminal_id,
        snapshot_request_id,
    )

    token(snapshot["scanner_uid"])
    token(snapshot["key_id"])

    require(
        db.execute(
            f"""
            SELECT 1 FROM {TABLE}
            WHERE terminal_id=?
              AND state IN (
                  'approved',
                  'dispatched',
                  'recovery_required'
              )
            LIMIT 1
            """,
            (terminal_id,)
        ).fetchone() is None,
        "Another maintenance operation is unresolved"
    )

    plan = plan_employee_delete(
        db,
        terminal_id=terminal_id,
        user_id=user_id,
        finger_slot=finger_slot,
        target_id=target_id,
        physical_inventory=snapshot["physical_inventory"],
    )

    rows = db.execute(
        """
        SELECT id, verified_at
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=?
          AND user_id=?
          AND finger_slot=?
          AND fingerprint_id=?
          AND state='active'
        """,
        (
            terminal_id,
            user_id,
            finger_slot,
            target_id,
        )
    ).fetchall()

    require(
        len(rows) == 1,
        "Unique active binding required"
    )

    binding_id, verified_at = rows[0]

    identity(binding_id)

    require(
        verified_at is not None,
        "Verified binding required"
    )

    return {
        "approval_id": secrets.token_hex(32),
        "operation": "employee_delete",
        "state": "prepared",
        "actor_id": actor_id,
        "terminal_id": terminal_id,
        "user_id": user_id,
        "binding_id": binding_id,
        "binding_verified_at": verified_at,
        "finger_slot": finger_slot,
        "target_id": target_id,
        "scanner_uid": snapshot["scanner_uid"],
        "key_id": snapshot["key_id"],
        "snapshot_request_id": snapshot_request_id,
        "action": "delete_one",
        "before": plan["before"],
        "expected_after": plan["expected_after"],
        "reason": reason.strip(),
        "created_at": now,
        "expires_at": now + TTL_SECONDS,
    }
