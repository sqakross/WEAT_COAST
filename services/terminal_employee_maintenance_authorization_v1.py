"""Employee-scoped scanner maintenance authorization.

Never authorizes technical deletion or scanner clear-all.

The caller must supply employee identity from a trusted
server-side operation, not from an unverified client payload.

No physical scanner commands.
No database writes.
No commits.
"""

from services.erp_permission_registry import ERP_PERMISSION_INDEX

from services.terminal_permission_registry_v1 import (
    PERMISSION_CODES,
)

from services.terminal_erp_bridge_v1 import (
    TerminalErpBridge,
)

from services.terminal_maintenance_approval_v1 import (
    transaction,
)


# WCCR_EMPLOYEE_MAINTENANCE_AUTHORIZATION_V1


def valid_id(value):

    return type(value) is int and value > 0


def authorization(
    connection,
    *,
    authenticated_actor_id,
    terminal_id,
    user_id,
    account_active,
    replacement=False,
):

    transaction(connection)

    if not all(
        valid_id(value)
        for value in (
            authenticated_actor_id,
            terminal_id,
            user_id,
        )
    ):

        raise PermissionError(
            "Invalid employee maintenance identity"
        )

    if (
        not callable(account_active)
        or type(replacement) is not bool
    ):

        raise PermissionError(
            "Invalid employee maintenance policy"
        )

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

    def authorize(actor_id, requested_terminal_id, action):

        try:

            transaction(connection)

            if not valid_id(actor_id):
                return False

            if not valid_id(requested_terminal_id):
                return False

            if actor_id != authenticated_actor_id:
                return False

            if requested_terminal_id != terminal_id:
                return False

            if type(action) is not str:
                return False

            # Employee deletion only.
            # Never authorize arbitrary scanner operations.

            if action != "delete_one":
                return False

            if account_active(actor_id) is not True:
                return False

            if account_active(user_id) is not True:
                return False


            # WCCR_EMPLOYEE_TARGET_ELIGIBILITY_V1
            #
            # The revoke permission does not itself enforce
            # employee time-tracking eligibility.
            #
            # Preserve the native employee catalog scope.

            employee = connection.execute(
                '''
                SELECT role,
                       employee_time_tracking_enabled
                FROM "user"
                WHERE id=?
                ''',
                (user_id,),
            ).fetchone()

            if employee is None:
                return False

            role, tracking_enabled = employee

            if type(role) is not str:
                return False

            if not role.strip():
                return False

            if role.strip().lower() == "technician":
                return False

            if tracking_enabled != 1:
                return False

            terminal = connection.execute(
                """
                SELECT enabled
                FROM wccr_terminals_v1
                WHERE id=?
                """,
                (terminal_id,),
            ).fetchone()

            if terminal is None or terminal[0] != 1:
                return False

            if bridge(
                actor_id,
                "terminal_admin_access",
                None,
                None,
            ) is not True:

                return False

            if bridge(
                actor_id,
                "revoke",
                terminal_id,
                user_id,
            ) is not True:

                return False

            if replacement:

                for permission in ("enroll", "replace"):

                    if bridge(
                        actor_id,
                        permission,
                        terminal_id,
                        user_id,
                    ) is not True:

                        return False

                policy = connection.execute(
                    """
                    SELECT enabled,
                           enrollment_allowed,
                           replacement_allowed
                    FROM wccr_terminal_employee_policy_v1
                    WHERE user_id=?
                    """,
                    (user_id,),
                ).fetchone()

                if (
                    policy is None
                    or tuple(policy) != (1, 1, 1)
                ):

                    return False

            return True

        except Exception:

            return False

    return authorize