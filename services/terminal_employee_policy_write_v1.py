
import sqlite3

from services.terminal_admin_v1 import (
    TerminalAdminService
)

from services.terminal_erp_bridge_v1 import (
    TerminalErpBridge
)

from services.terminal_permission_registry_v1 import (
    PERMISSION_CODES
)


def parse_policy_form(form):

    required = {
        "terminal_csrf",
        "enabled",
        "enrollment_allowed",
        "replacement_allowed",
        "expected_policy"
    }

    if set(form.keys()) != required:
        raise ValueError("Unexpected form fields")

    values = {}

    for name in required:

        items = form.getlist(name)

        if len(items) != 1:
            raise ValueError("Duplicate or missing field")

        values[name] = items[0]

    for name in (
        "enabled",
        "enrollment_allowed",
        "replacement_allowed"
    ):

        if values[name] not in ("0", "1"):
            raise ValueError("Invalid policy flag")

    expected = values["expected_policy"]

    if (
        len(expected) != 3
        or any(c not in "01" for c in expected)
    ):
        raise ValueError("Invalid previous policy")

    if not values["terminal_csrf"]:
        raise ValueError("Missing CSRF token")

    enabled = values["enabled"] == "1"

    enrollment = (
        values["enrollment_allowed"] == "1"
    )

    replacement = (
        values["replacement_allowed"] == "1"
    )

    if not enabled and (enrollment or replacement):
        raise ValueError(
            "Enable Terminal Access first"
        )

    if replacement and not enrollment:
        raise ValueError(
            "Replacement requires enrollment permission"
        )

    return {
        "csrf": values["terminal_csrf"],
        "enabled": enabled,
        "enrollment_allowed": enrollment,
        "replacement_allowed": replacement,
        "expected_policy": expected
    }


def policy_signature(policy):

    return "".join(
        "1" if policy[name] else "0"
        for name in (
            "enabled",
            "enrollment_allowed",
            "replacement_allowed"
        )
    )


class StaleTerminalPolicy(ValueError):
    pass


class CheckedTerminalAdminService(TerminalAdminService):

    def __init__(
        self,
        connection,
        authorize,
        *,
        target_id,
        expected_policy
    ):

        super().__init__(
            connection,
            authorize
        )

        self.target_id = target_id
        self.expected_policy = expected_policy

    def require_permission(
        self,
        actor,
        action,
        terminal_id,
        user_id
    ):

        super().require_permission(
            actor,
            action,
            terminal_id,
            user_id
        )

        if action != "terminal_employee_manage":
            raise PermissionError(
                "Unsupported policy operation"
            )

        if user_id != self.target_id:
            raise PermissionError(
                "Employee identity mismatch"
            )

        row = self.db.execute(
            'SELECT role FROM "user" WHERE id=?',
            (user_id,)
        ).fetchone()

        if (
            row is None
            or not str(row[0] or "").strip()
            or str(row[0]).strip().lower()
                == "technician"
        ):
            raise PermissionError(
                "Employee not eligible"
            )

        # This check runs inside BEGIN IMMEDIATE.
        # It prevents an old form from overwriting
        # another administrator's current settings.

        current = self.get_policy(user_id)

        if (
            policy_signature(current)
            != self.expected_policy
        ):
            raise StaleTerminalPolicy(
                "Settings changed. Refresh and try again."
            )


def save_employee_policy(
    connection,
    *,
    actor_id,
    user_id,
    values,
    account_active,
    permission_registered
):

    if not isinstance(
        connection,
        sqlite3.Connection
    ):
        raise TypeError("SQLite connection required")

    if connection.in_transaction:
        raise RuntimeError(
            "Policy service requires transaction ownership"
        )

    if type(actor_id) is not int or actor_id <= 0:
        raise PermissionError("Invalid actor")

    if type(user_id) is not int or user_id <= 0:
        raise PermissionError("Invalid employee")

    if connection.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0] != 1:
        raise RuntimeError("Foreign keys required")

    if connection.execute(
        "PRAGMA recursive_triggers"
    ).fetchone()[0] != 1:
        raise RuntimeError("Recursive triggers required")

    bridge = TerminalErpBridge(
        connection,
        authenticated_actor_id=actor_id,
        account_active=account_active,
        permission_registered=permission_registered,
        runtime_enabled=True
    )

    service = CheckedTerminalAdminService(
        connection,
        bridge,
        target_id=user_id,
        expected_policy=values["expected_policy"]
    )

    return service.set_employee_policy(
        actor_id,
        user_id,
        values["enabled"],
        values["enrollment_allowed"],
        values["replacement_allowed"],
        "Employee Settings"
    )
