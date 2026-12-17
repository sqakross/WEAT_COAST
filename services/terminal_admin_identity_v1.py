"""Internal terminal administration identity service.

Not an HTTP authentication boundary.

Caller must verify the signed terminal request and
fresh scanner verification before invoking this service.

No Flask login, attendance mutation or permission grants.
"""

import sqlite3

from services.terminal_storage_v1 import (
    resolve_fingerprint,
)

from services.terminal_erp_bridge_v1 import (
    TerminalErpBridge,
)

from services.terminal_permission_registry_v1 import (
    PERMISSION_CODES,
)

from services.erp_permission_registry import (
    ERP_PERMISSION_INDEX,
)


ADMIN_ACTION = "terminal_admin_access"


class AdminIdentityRejected(PermissionError):
    pass


def require(condition):

    if condition is not True:
        raise AdminIdentityRejected(
            "Terminal administration access denied"
        )


def resolve_admin_identity(
    connection,
    *,
    terminal_uid,
    fingerprint_id,
    account_active,
):

    require(isinstance(connection, sqlite3.Connection))
    require(connection.in_transaction)

    require(
        connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] == 1
    )

    require(
        type(terminal_uid) is str
        and bool(terminal_uid.strip())
    )

    require(
        type(fingerprint_id) is int
        and 1 <= fingerprint_id <= 65534
    )

    require(callable(account_active))

    user_id = resolve_fingerprint(
        connection,
        terminal_uid,
        fingerprint_id,
    )

    require(
        type(user_id) is int and user_id > 0
    )

    require(account_active(user_id) is True)

    bridge = TerminalErpBridge(
        connection,
        authenticated_actor_id=user_id,
        account_active=account_active,
        permission_registered=lambda code: (
            code in PERMISSION_CODES
            and code in ERP_PERMISSION_INDEX
        ),
        runtime_enabled=True,
    )

    require(
        bridge(
            user_id,
            ADMIN_ACTION,
            None,
            None,
        ) is True
    )

    actor = bridge.load_user(user_id)

    require(actor is not None)
    require(actor.is_active is True)

    return {
        "user_id": user_id,
        "terminal_uid": terminal_uid,
        "fingerprint_id": fingerprint_id,
    }