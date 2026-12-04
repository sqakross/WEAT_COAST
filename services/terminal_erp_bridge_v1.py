"""WCCR Terminal ERP SQLite Bridge V1.

Staged module. No application registration.

Uses the existing ERP override table and Primary owner
resolver. Authorization reads share the terminal transaction.

The authenticated actor identity and account-status resolver
must be supplied by the trusted server runtime.

Permission assignment is not implemented here.
"""

import sqlite3
from types import SimpleNamespace

from services.terminal_authorization_v1 import (
    TerminalAuthorization,
    valid_id,
)

from services.terminal_permission_registry_v1 import (
    PERMISSION_CODES,
)

from services.primary_superadmin_v1 import (
    is_primary_superadmin,
)


class TerminalErpBridge:

    def __init__(
        self,
        connection,
        *,
        authenticated_actor_id,
        account_active,
        permission_registered,
        runtime_enabled=False,
    ):

        if not isinstance(
            connection, sqlite3.Connection
        ):
            raise TypeError("SQLite connection required")

        if not valid_id(authenticated_actor_id):
            raise ValueError("Invalid actor identity")

        if not callable(account_active):
            raise TypeError("Account resolver required")

        if not callable(permission_registered):
            raise TypeError("Registry resolver required")

        if type(runtime_enabled) is not bool:
            raise TypeError("Invalid runtime state")

        self.connection = connection
        self.actor_id = authenticated_actor_id
        self.account_active = account_active
        self.permission_registered = permission_registered
        self.runtime_enabled = runtime_enabled

        self.authorization = TerminalAuthorization(
            authenticated_actor_id=self.actor_id,
            load_user=self.load_user,
            permission_registered=self.registered,
            erp_allowed=self.operational_allowed,
            explicit_effect=self.explicit_effect,
            is_primary=is_primary_superadmin,
            delegation_allowed=self.operational_grant,
            employee_scope_allowed=self.employee_scope,
            terminal_scope_allowed=self.terminal_scope,
            employee_eligible=self.employee_eligible,
        )

    def require_transaction(self):

        if not self.connection.in_transaction:
            raise RuntimeError(
                "Authorization requires active transaction"
            )

        if self.connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] != 1:
            raise RuntimeError(
                "Foreign keys must be enabled"
            )

    def registered(self, code):

        return (
            code in PERMISSION_CODES
            and self.permission_registered(code) is True
        )

    def load_user(self, user_id):

        self.require_transaction()

        if not valid_id(user_id):
            return None

        row = self.connection.execute(
            """
            SELECT id, role,
                   employee_time_tracking_enabled
            FROM "user"
            WHERE id = ?
            """,
            (user_id,),
        ).fetchone()

        if row is None:
            return None

        return SimpleNamespace(
            id=int(row[0]),
            role=str(row[1] or ""),
            employee_time_tracking_enabled=(
                row[2] == 1
            ),
            is_active=(
                self.account_active(user_id) is True
            ),
            is_authenticated=(
                user_id == self.actor_id
            ),
        )

    def explicit_effect(self, actor, code):

        self.require_transaction()

        if not self.registered(code):
            return "DENY"

        rows = self.connection.execute(
            """
            SELECT effect
            FROM erp_access_override
            WHERE user_id = ?
              AND permission_code = ?
            """,
            (actor.id, code),
        ).fetchall()

        if not rows:
            return None

        if len(rows) != 1:
            return "DENY"

        effect = rows[0][0]

        if effect in ("ALLOW", "DENY"):
            return effect

        return "DENY"

    def operational_grant(self, actor, code):

        # Operational permission only.
        # This never authorizes granting rights to others.

        return (
            self.explicit_effect(actor, code)
            == "ALLOW"
        )

    def operational_allowed(self, actor, code):

        if not self.registered(code):
            return False

        if is_primary_superadmin(actor):
            return True

        return self.operational_grant(actor, code)

    def employee_scope(self, actor, employee, action):

        if is_primary_superadmin(actor):
            return True

        if employee.id == actor.id:
            return False

        if employee.role.strip().lower() == "superadmin":
            return False

        return True

    def terminal_scope(self, actor, terminal_id, action):

        self.require_transaction()

        row = self.connection.execute(
            """
            SELECT enabled
            FROM wccr_terminals_v1
            WHERE id = ?
            """,
            (terminal_id,),
        ).fetchone()

        if row is None:
            return False

        # Disabled terminals must remain manageable.
        if action in (
            "terminal_manage",
            "revoke",
        ):
            return True

        return row[0] == 1

    @staticmethod
    def employee_eligible(employee):

        return (
            employee.is_active is True
            and employee.employee_time_tracking_enabled
                is True
            and employee.role.strip().lower()
                != "technician"
        )

    def __call__(
        self,
        actor_id,
        action,
        terminal_id,
        user_id,
    ):

        if not self.runtime_enabled:
            return False

        try:

            self.require_transaction()

            return self.authorization(
                actor_id,
                action,
                terminal_id,
                user_id,
            ) is True

        except Exception:
            return False
