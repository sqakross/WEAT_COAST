"""WCCR activation-specific ERP authorization.

Only for existing server-issued pending activation records.
Never authenticates an Android user as an ERP administrator.
No permission assignment or session creation.
"""

import inspect
import sqlite3

from flask_login import UserMixin

from services import primary_superadmin_v1
from services import erp_permission_registry
from services.terminal_erp_bridge_v1 import TerminalErpBridge

PERMISSION = "erp.attendance.terminal.manage"


def valid_id(value):
    return (
        type(value) is int
        and 0 < value <= 9223372036854775807
    )


def account_contract_valid():
    from models import User

    return (
        issubclass(User, UserMixin)
        and inspect.getattr_static(User, "is_active")
        is inspect.getattr_static(UserMixin, "is_active")
        and inspect.getattr_static(User, "is_authenticated")
        is inspect.getattr_static(UserMixin, "is_authenticated")
    )


class TerminalActivationAuthorization:

    def __init__(self, connection):

        if not isinstance(connection, sqlite3.Connection):
            raise TypeError("SQLite connection required")

        self.connection = connection

    def __call__(
        self,
        actor_id,
        action,
        terminal_id,
        user_id
    ):
        try:
            return self._evaluate(
                actor_id,
                action,
                terminal_id,
                user_id
            ) is True

        except Exception:
            return False

    def _evaluate(
        self,
        actor_id,
        action,
        terminal_id,
        user_id
    ):
        if (
            action != "terminal_manage"
            or user_id is not None
            or not valid_id(actor_id)
            or not valid_id(terminal_id)
        ):
            return False

        connection = self.connection

        if not connection.in_transaction:
            return False

        if connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] != 1:
            return False

        if connection.execute(
            "PRAGMA recursive_triggers"
        ).fetchone()[0] != 1:
            return False

        if not account_contract_valid():
            return False

        if (
            PERMISSION not in
            erp_permission_registry.ERP_PERMISSION_INDEX
            or PERMISSION not in
            erp_permission_registry.ERP_PERMISSION_CODES
        ):
            return False

        # Resolve the current owner every time.
        # Never cache ownership across attestation.

        owner_id = primary_superadmin_v1.read_owner_id()

        if actor_id != owner_id:
            return False

        # The caller must already have validated the code.
        # Require a matching pending server-issued record.

        pending = connection.execute(
            """
            SELECT actor_user_id
            FROM wccr_terminal_activation_v1
            WHERE terminal_id=?
              AND state='pending'
            """,
            (terminal_id,)
        ).fetchall()

        if (
            len(pending) != 1
            or pending[0][0] != actor_id
        ):
            return False

        def account_active(candidate_id):

            if candidate_id != actor_id:
                return False

            row = connection.execute(
                """
                SELECT id, role,
                       length(password_hash)
                FROM "user"
                WHERE id=?
                """,
                (candidate_id,)
            ).fetchone()

            return (
                row is not None
                and row[0] == actor_id
                and row[1] == "superadmin"
                and type(row[2]) is int
                and row[2] > 0
            )

        def permission_registered(code):
            return (
                code == PERMISSION
                and code in
                    erp_permission_registry.ERP_PERMISSION_INDEX
                and code in
                    erp_permission_registry.ERP_PERMISSION_CODES
            )

        bridge = TerminalErpBridge(
            connection,
            authenticated_actor_id=actor_id,
            account_active=account_active,
            permission_registered=permission_registered,
            runtime_enabled=True
        )

        actor = bridge.load_user(actor_id)

        if (
            actor is None
            or primary_superadmin_v1.is_primary_superadmin(
                actor
            ) is not True
        ):
            return False

        if bridge(
            actor_id,
            action,
            terminal_id,
            None
        ) is not True:
            return False

        # Recheck ownership after the bridge decision.
        return (
            primary_superadmin_v1.read_owner_id()
            == actor_id
        )
