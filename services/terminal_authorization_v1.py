"""WCCR Terminal Authorization Adapter V1.

Staged authorization boundary.

No production activation.
No independent user accounts.
No permission writes.
No automatic Superadmin bypass.

All dependencies must be trusted server-side adapters.
The future runtime must use current ERP authorization data
and the same transaction snapshot for permission decisions.
"""

from services.terminal_permission_registry_v1 import (
    required_permissions,
)


TARGET_ACTIONS = frozenset({
    "terminal_employee_manage",
    "terminal_employee_view",
    "enroll",
    "replace",
    "recover",
    "revoke",
    "manage_photos",
})

TERMINAL_ACTIONS = frozenset({
    "terminal_manage",
    "terminal_enrollment_list",
    "enroll",
    "replace",
    "recover",
    "revoke",
})

MUTATING_TARGET_ACTIONS = frozenset({
    "terminal_employee_manage",
    "enroll",
    "replace",
    "recover",
    "revoke",
    "manage_photos",
})


def valid_id(value):
    return type(value) is int and value > 0


class TerminalAuthorization:

    def __init__(
        self,
        *,
        authenticated_actor_id,
        load_user,
        permission_registered,
        erp_allowed,
        explicit_effect,
        is_primary,
        delegation_allowed,
        employee_scope_allowed,
        terminal_scope_allowed,
        employee_eligible,
    ):

        if not valid_id(authenticated_actor_id):
            raise ValueError("Invalid authenticated actor")

        dependencies = (
            load_user,
            permission_registered,
            erp_allowed,
            explicit_effect,
            is_primary,
            delegation_allowed,
            employee_scope_allowed,
            terminal_scope_allowed,
            employee_eligible,
        )

        if not all(callable(item) for item in dependencies):
            raise TypeError(
                "All authorization adapters are required"
            )

        self.actor_id = authenticated_actor_id
        self.load_user = load_user
        self.permission_registered = permission_registered
        self.erp_allowed = erp_allowed
        self.explicit_effect = explicit_effect
        self.is_primary = is_primary
        self.delegation_allowed = delegation_allowed
        self.employee_scope_allowed = employee_scope_allowed
        self.terminal_scope_allowed = terminal_scope_allowed
        self.employee_eligible = employee_eligible

    @staticmethod
    def active_user(user, expected_id):

        return (
            user is not None
            and valid_id(getattr(user, "id", None))
            and user.id == expected_id
            and getattr(user, "is_active", False) is True
        )

    @staticmethod
    def role(user):

        return str(
            getattr(user, "role", "") or ""
        ).strip().lower()

    def __call__(
        self,
        actor_id,
        action,
        terminal_id,
        user_id,
    ):

        try:

            return self.evaluate(
                actor_id,
                action,
                terminal_id,
                user_id,
            ) is True

        except Exception:

            # Fail closed. Production error logging belongs
            # to the trusted runtime adapter.
            return False

    def evaluate(
        self,
        actor_id,
        action,
        terminal_id,
        user_id,
    ):

        if not valid_id(actor_id):
            return False

        if actor_id != self.actor_id:
            return False

        required = required_permissions(action)

        if not required:
            return False

        if action in TARGET_ACTIONS:

            if not valid_id(user_id):
                return False

        elif user_id is not None:
            return False

        if action in TERMINAL_ACTIONS:

            if not valid_id(terminal_id):
                return False

        elif terminal_id is not None:
            return False

        actor = self.load_user(actor_id)

        if not self.active_user(actor, actor_id):
            return False

        actor_role = self.role(actor)

        if not actor_role:
            return False

        primary = (
            actor_role == "superadmin"
            and self.is_primary(actor) is True
        )

        if terminal_id is not None:

            if self.terminal_scope_allowed(
                actor, terminal_id, action
            ) is not True:
                return False

        if user_id is not None:

            employee = self.load_user(user_id)

            if not self.active_user(
                employee, user_id
            ):
                return False

            if self.employee_scope_allowed(
                actor, employee, action
            ) is not True:
                return False

            if action in (
                "enroll", "replace", "recover"
            ):

                if self.employee_eligible(
                    employee
                ) is not True:
                    return False

            if action in MUTATING_TARGET_ACTIONS:

                if actor_id == user_id and not primary:
                    return False

                if (
                    self.role(employee) == "superadmin"
                    and not primary
                ):
                    return False

        for code in required:

            if self.permission_registered(code) is not True:
                return False

            if primary:

                if self.erp_allowed(actor, code) is not True:
                    return False

                continue

            # Do not trust ErpAccessService's automatic
            # Superadmin ALLOW as an explicit grant.

            if self.explicit_effect(
                actor, code
            ) != "ALLOW":
                return False

            if self.delegation_allowed(
                actor, code
            ) is not True:
                return False

            if self.erp_allowed(
                actor, code
            ) is not True:
                return False

        return True
