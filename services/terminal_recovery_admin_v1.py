"""ERP administrative recovery approval."""

import time

from services.terminal_enrollment_admin_v1 import (
    require_actor,
    require_id,
)

from services.terminal_recovery_approval_v1 import (
    create,
)

from services.terminal_erp_bridge_v1 import (
    TerminalErpBridge,
)

from services.erp_permission_registry import (
    ERP_PERMISSION_INDEX,
)

from services.terminal_permission_registry_v1 import (
    PERMISSION_CODES,
)


def authorization(connection, authenticated_actor_id):

    require_id(authenticated_actor_id)

    def account_active(uid):
        return connection.execute(
            'SELECT 1 FROM "user" WHERE id=?',
            (uid,)
        ).fetchone() is not None

    bridge = TerminalErpBridge(
        connection,
        authenticated_actor_id=authenticated_actor_id,
        account_active=account_active,
        permission_registered=lambda code: (
            code in PERMISSION_CODES
            and code in ERP_PERMISSION_INDEX
        ),
        runtime_enabled=True,
    )

    def authorize(actor_id, terminal_id, user_id, action):

        if (
            type(actor_id) is not int
            or actor_id != authenticated_actor_id
            or action != "recover"
        ):
            return False

        return bridge(
            actor_id,
            "recover",
            terminal_id,
            user_id
        ) is True

    return authorize


def approve(
    connection,
    *,
    actor,
    terminal_id,
    user_id,
    binding_id
):
    actor_id = require_actor(actor)

    for value in (
        terminal_id,user_id,binding_id
    ):
        require_id(value)

    if not connection.in_transaction:
        raise RuntimeError(
            "Active transaction required"
        )

    row = connection.execute("""
        SELECT user_id
        FROM wccr_terminal_enrollment_intent_v1
        WHERE terminal_id=?
          AND binding_id=?
          AND state='recovery_required'
    """, (
        terminal_id,binding_id
    )).fetchone()

    if row != (user_id,):
        raise PermissionError(
            "Recovery identity mismatch"
        )

    return create(
        connection,
        terminal_id=terminal_id,
        binding_id=binding_id,
        actor_id=actor_id,
        now=int(time.time()),
        authorize=authorization(
            connection,actor_id
        )
    )
