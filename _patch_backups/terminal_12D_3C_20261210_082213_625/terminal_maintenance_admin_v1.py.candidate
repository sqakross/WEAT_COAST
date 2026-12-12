
"""Trusted administrative scanner maintenance authorization.

Initial rollout is restricted to Primary Superadmin.
No employee identity substitution.
No HTTP registration or physical scanner commands.
"""

from services.terminal_erp_bridge_v1 import TerminalErpBridge
from services.primary_superadmin_v1 import is_primary_superadmin
from services.erp_permission_registry import ERP_PERMISSION_INDEX

from services.terminal_permission_registry_v1 import (
    PERMISSION_CODES,
    required_permissions,
)

from services.terminal_enrollment_admin_v1 import (
    require_actor,
    require_id,
)

from services.terminal_maintenance_approval_v1 import (
    transaction,
)

ACTIONS = {
    "delete_one": "maintenance_delete_one",
    "delete_all": "maintenance_delete_all",
}


def authorization(connection, authenticated_actor_id):

    transaction(connection)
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

    def authorize(actor_id, terminal_id, action):

        try:

            transaction(connection)

            require_id(actor_id)
            require_id(terminal_id)

            if actor_id != authenticated_actor_id:
                return False

            if type(action) is not str:
                return False

            permission_action = ACTIONS.get(action)

            if permission_action is None:
                return False

            actor = bridge.load_user(actor_id)

            if actor is None:
                return False

            if actor.is_active is not True:
                return False

            if actor.is_authenticated is not True:
                return False

            if is_primary_superadmin(actor) is not True:
                return False

            if bridge.terminal_scope(
                actor,
                terminal_id,
                permission_action
            ) is not True:
                return False

            rights = required_permissions(
                permission_action
            )

            if not rights:
                return False

            for code in rights:

                if bridge.registered(code) is not True:
                    return False

                if bridge.explicit_effect(
                    actor, code
                ) == "DENY":
                    return False

                if bridge.operational_allowed(
                    actor, code
                ) is not True:
                    return False

            return True

        except Exception:
            return False

    return authorize


def authorize_admin(
    connection,
    *,
    actor,
    terminal_id,
    action,
):

    actor_id = require_actor(actor)

    require_id(terminal_id)

    if is_primary_superadmin(actor) is not True:
        raise PermissionError(
            "Primary Superadmin required"
        )

    authorize = authorization(
        connection,
        actor_id
    )

    if authorize(
        actor_id,
        terminal_id,
        action
    ) is not True:
        raise PermissionError(
            "Scanner maintenance denied"
        )

    return authorize
