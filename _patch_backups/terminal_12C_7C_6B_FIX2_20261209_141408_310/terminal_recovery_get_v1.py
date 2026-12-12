"""Recovery handling inside guarded enrollment GET.

Only call after session signature, replay protection
and canonical payload verification have succeeded.
Never call directly from an HTTP route.
"""

from services.terminal_recovery_approval_v1 import (
    resolve_approved,
)

from services.terminal_recovery_admin_v1 import (
    authorization,
)


def process_verified_get(
    connection,
    context,
    physical_inventory,
    *,
    issued_at
):
    if not connection.in_transaction:
        raise RuntimeError("Active transaction required")

    if context.get("action") != "ENROLLMENT_GET":
        raise PermissionError("Wrong signed action")

    terminal_id = context.get("terminal_id")
    now = context.get("accepted_at")

    if (
        type(terminal_id) is not int
        or terminal_id <= 0
        or type(now) is not int
        or type(issued_at) is not int
    ):
        raise PermissionError("Invalid signed context")

    if type(physical_inventory) not in (list, tuple):
        raise ValueError("Invalid inventory")

    inventory = tuple(physical_inventory)

    if (
        len(inventory) > 256
        or any(
            type(v) is not int
            or not 1 <= v <= 65534
            for v in inventory
        )
        or len(set(inventory)) != len(inventory)
    ):
        raise ValueError("Invalid inventory")

    rows = connection.execute("""
        SELECT a.binding_id,
               a.actor_id,
               a.created_at,
               f.fingerprint_id
        FROM wccr_terminal_recovery_approval_v1 a
        JOIN wccr_terminal_enrollment_intent_v1 i
          ON i.binding_id=a.binding_id
         AND i.terminal_id=a.terminal_id
        JOIN wccr_terminal_fingerprint_v1 f
          ON f.id=a.binding_id
         AND f.terminal_id=a.terminal_id
        WHERE a.terminal_id=?
          AND a.consumed_at IS NULL
          AND a.created_at<=?
          AND a.expires_at>?
          AND i.state='recovery_required'
          AND f.state='recovery_required'
    """, (terminal_id,now,now)).fetchall()

    if not rows:
        return False

    if len(rows) != 1:
        raise PermissionError("Ambiguous recovery approval")

    binding_id,actor_id,created_at,fingerprint_id = rows[0]

    # Reject a signed request issued before approval.
    # The existing session guard enforces request freshness.
    if issued_at < created_at:
        return False

    # Never delete or release an occupied physical ID.
    if fingerprint_id in inventory:
        return False

    authorize = authorization(
        connection,actor_id
    )

    def verified_evidence(ctx, binding, supplied):
        return (
            ctx is context
            and binding == binding_id
            and tuple(supplied) == inventory
        )

    resolve_approved(
        connection,
        context=context,
        binding_id=binding_id,
        physical_inventory=inventory,
        authorize=authorize,
        verify_evidence=verified_evidence
    )

    # WCCR_RECOVERY_RECEIPT_V1
    return {
        "state": "resolved",
        "terminal_id": terminal_id,
        "binding_id": binding_id,
        "fingerprint_id": fingerprint_id
    }
