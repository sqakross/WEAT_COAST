"""Read-only employee catalog for native terminal administration.

The caller must provide a verified signed terminal context
and an authenticated administration session token.

No fingerprint templates are returned.
No enrollment or deletion is performed by this service.
"""

import sqlite3

from services.erp_permission_registry import (
    ERP_PERMISSION_INDEX,
)

from services.terminal_permission_registry_v1 import (
    PERMISSION_CODES,
)

from services.terminal_erp_bridge_v1 import (
    TerminalErpBridge,
)

from services.terminal_enrollment_admin_v1 import (
    employee_fingerprint_slots,
)

from services.terminal_admin_session_binding_v1 import (
    bound_admin_sessions,
)

from services.terminal_admin_identity_v1 import (
    AdminIdentityRejected,
)


# WCCR_ADMIN_EMPLOYEE_CATALOG_V1


def require(condition):

    if condition is not True:

        raise AdminIdentityRejected(
            "Employee administration unavailable"
        )


def valid_id(value):

    return type(value) is int and value > 0


def employee_catalog(
    connection,
    *,
    context,
    session_token,
    account_active,
    sessions=bound_admin_sessions,
):

    require(isinstance(connection, sqlite3.Connection))

    require(connection.in_transaction)

    require(
        connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] == 1
    )

    require(callable(account_active))

    identity = sessions.authorize(
        connection,
        context=context,
        session_token=session_token,
        account_active=account_active,
        activity=False,
    )

    actor_id = identity["user_id"]
    terminal_id = identity["terminal_id"]

    require(valid_id(actor_id))
    require(valid_id(terminal_id))

    require(
        terminal_id == context["terminal_id"]
    )

    bridge = TerminalErpBridge(
        connection,
        authenticated_actor_id=actor_id,
        account_active=account_active,
        permission_registered=lambda code: (
            code in PERMISSION_CODES
            and code in ERP_PERMISSION_INDEX
        ),
        runtime_enabled=True,
    )

    require(
        bridge(
            actor_id,
            "terminal_admin_access",
            None,
            None,
        ) is True
    )

    terminal = connection.execute(
        """
        SELECT enabled
        FROM wccr_terminals_v1
        WHERE id=?
        """,
        (terminal_id,),
    ).fetchone()

    require(
        terminal is not None
        and terminal[0] == 1
    )

    expire_native_waiting(connection, terminal_id)
    busy = terminal_busy(connection, terminal_id)

    rows = connection.execute(
        """
        SELECT
            u.id,
            u.username,
            COALESCE(p.enabled, 0),
            COALESCE(p.enrollment_allowed, 0),
            COALESCE(p.replacement_allowed, 0)
        FROM "user" AS u
        LEFT JOIN wccr_terminal_employee_policy_v1 AS p
            ON p.user_id = u.id
        WHERE u.employee_time_tracking_enabled=1
          AND LOWER(TRIM(u.role)) != 'technician'
        ORDER BY u.username COLLATE NOCASE, u.id
        """
    ).fetchall()

    employees = []

    for (
        user_id,
        username,
        enabled,
        enrollment_allowed,
        replacement_allowed,
    ) in rows:

        require(valid_id(user_id))

        if account_active(user_id) is not True:
            continue

        can_view = bridge(
            actor_id,
            "terminal_employee_view",
            None,
            user_id,
        ) is True

        can_enroll = bridge(
            actor_id,
            "enroll",
            terminal_id,
            user_id,
        ) is True

        can_replace = bridge(
            actor_id,
            "replace",
            terminal_id,
            user_id,
        ) is True

        can_revoke = bridge(
            actor_id,
            "revoke",
            terminal_id,
            user_id,
        ) is True

        if not any((
            can_view,
            can_enroll,
            can_replace,
            can_revoke,
        )):
            continue

        slots = employee_fingerprint_slots(
            connection,
            terminal_id,
            user_id,
        )

        require(
            [item["slot"] for item in slots] == [1, 2]
        )

        blocked = any(
            item["state"] in (
                "pending",
                "recovery_required",
                "unverified",
            )
            for item in slots
        )

        available = [
            item["slot"]
            for item in slots
            if item["state"] == "not_registered"
        ]

        next_slot = available[0] if available else None

        result_slots = []

        for item in slots:

            state = item["state"]

            occupied, historical = slot_facts(
                connection, user_id, item["slot"]
            )

            foreign_occupied = foreign_slot_occupied(
                connection,
                terminal_id,
                user_id,
                item["slot"],
            )

            register_allowed = (
                not occupied
                and (
                    not historical
                    or (
                        replacement_allowed == 1
                        and can_replace
                    )
                )
            )

            delete_allowed = native_employee_authorization(
                connection,
                authenticated_actor_id=actor_id,
                terminal_id=terminal_id,
                user_id=user_id,
                account_active=account_active,
                replacement=False,
            )(actor_id, terminal_id, "delete_one") is True

            replacement_authorized = native_employee_authorization(
                connection,
                authenticated_actor_id=actor_id,
                terminal_id=terminal_id,
                user_id=user_id,
                account_active=account_active,
                replacement=True,
            )(actor_id, terminal_id, "delete_one") is True


            require(
                state in (
                    "not_registered",
                    "active",
                    "pending",
                    "recovery_required",
                    "unverified",
                )
            )

            result_slots.append({
                "slot": item["slot"],
                "state": state,
                "can_register": bool((bool(not busy and (not blocked) and (enabled == 1) and (enrollment_allowed == 1) and can_enroll and (state == 'not_registered') and (item['slot'] == next_slot))) and (register_allowed)),
                "can_reregister": bool((bool(not busy and (not blocked) and (enabled == 1) and (enrollment_allowed == 1) and (replacement_allowed == 1) and can_replace and (state == 'active'))) and (can_enroll and can_revoke and replacement_authorized and not foreign_occupied)),
                "can_delete": bool((bool(not busy and (not blocked) and can_revoke and (state == 'active'))) and (delete_allowed)),
            })

        employees.append({
            "user_id": user_id,
            "employee_name": str(username or ""),
            "registered_count": sum(
                item["state"] == "active"
                for item in result_slots
            ),
            "slots": result_slots,
        })

    return {
        "terminal_id": terminal_id,
        "terminal_busy": busy,
        "employees": employees,
    }

# WCCR_NATIVE_SCANNER_SAFETY_V1
from services.terminal_admin_scanner_safety_v1 import (
    terminal_busy,
    slot_facts,
    foreign_slot_occupied,
)
from services.terminal_employee_maintenance_authorization_v1 import (
    authorization as native_employee_authorization,
)


# WCCR_NATIVE_HOUSEKEEPING_INTEGRATION_V1
from services.terminal_admin_scanner_safety_v1 import (
    expire_native_waiting,
)
