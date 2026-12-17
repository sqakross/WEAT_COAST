"""Native terminal administration operations.

All operations require a verified signed terminal context
and a currently authorized administration session.

The outer signed request guard owns the transaction.
This module must not commit or perform physical scanner I/O.
"""

import sqlite3

from services.erp_permission_registry import ERP_PERMISSION_INDEX

from services.terminal_permission_registry_v1 import (
    PERMISSION_CODES,
)

from services.terminal_erp_bridge_v1 import (
    TerminalErpBridge,
)

from services.terminal_enrollment_intent_v1 import (
    EnrollmentIntentService,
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


# WCCR_NATIVE_ADMIN_EMPLOYEE_OPERATIONS_V1


def require(condition):

    if condition is not True:

        raise AdminIdentityRejected(
            "Fingerprint operation denied"
        )


def valid_id(value):

    return type(value) is int and value > 0


def require_transaction(connection):

    require(isinstance(connection, sqlite3.Connection))
    require(connection.in_transaction)

    require(
        connection.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] == 1
    )


def operation_context(
    connection,
    *,
    context,
    session_token,
    user_id,
    finger_slot,
    account_active,
    sessions,
):

    require_transaction(connection)

    require(valid_id(user_id))

    require(
        type(finger_slot) is int
        and finger_slot in (1, 2)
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

    require(account_active(user_id) is True)

    employee = connection.execute(
        """
        SELECT employee_time_tracking_enabled, role
        FROM "user"
        WHERE id=?
        """,
        (user_id,),
    ).fetchone()

    require(employee is not None)

    require(
        employee[0] == 1
        and str(employee[1]).strip().lower()
        != "technician"
    )

    expire_native_waiting(connection, terminal_id)
    require(not terminal_busy(connection, terminal_id))

    return actor_id, terminal_id, bridge


def register_fingerprint(
    connection,
    *,
    context,
    session_token,
    user_id,
    finger_slot,
    account_active,
    sessions=bound_admin_sessions,
):

    actor_id, terminal_id, bridge = operation_context(
        connection,
        context=context,
        session_token=session_token,
        user_id=user_id,
        finger_slot=finger_slot,
        account_active=account_active,
        sessions=sessions,
    )

    require(
        bridge(
            actor_id,
            "enroll",
            terminal_id,
            user_id,
        ) is True
    )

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

    require(policy is not None)

    require(
        policy[0] == 1
        and policy[1] == 1
    )

    slots = employee_fingerprint_slots(
        connection,
        terminal_id,
        user_id,
    )

    require(
        [item["slot"] for item in slots] == [1, 2]
    )

    require(
        all(
            item["state"] in (
                "active",
                "not_registered",
            )
            for item in slots
        )
    )

    available = [
        item["slot"]
        for item in slots
        if item["state"] == "not_registered"
    ]

    require(bool(available))

    require(
        finger_slot == available[0]
    )

    # The existing runtime checks occupied slots globally.
    # Apply the same restriction before creating an intent.

    occupied = connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_fingerprint_v1
        WHERE user_id=?
          AND finger_slot=?
          AND state != 'revoked'
        LIMIT 1
        """,
        (user_id, finger_slot),
    ).fetchone()

    require(occupied is None)

    historical = connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_fingerprint_v1
        WHERE user_id=?
          AND finger_slot=?
          AND state='revoked'
          AND verified_at IS NOT NULL
        LIMIT 1
        """,
        (user_id, finger_slot),
    ).fetchone()

    if historical is not None:

        require(policy[2] == 1)

        require(
            bridge(
                actor_id,
                "replace",
                terminal_id,
                user_id,
            ) is True
        )

    busy = connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_enrollment_intent_v1
        WHERE terminal_id=?
          AND state IN (
              'queued',
              'reserved',
              'recovery_required'
          )
        LIMIT 1
        """,
        (terminal_id,),
    ).fetchone()

    require(busy is None)

    unfinished = connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=?
          AND state IN (
              'pending',
              'recovery_required'
          )
        LIMIT 1
        """,
        (terminal_id,),
    ).fetchone()

    require(unfinished is None)

    result = EnrollmentIntentService(
        connection,
        bridge,
    ).create(
        actor_id,
        terminal_id,
        user_id,
        finger_slot,
        "Fingerprint registration requested from terminal administration",
    )

    require(connection.in_transaction)

    require(type(result) is dict)

    require(
        result.get("state") == "queued"
        and result.get("actor_id") == actor_id
        and result.get("terminal_id") == terminal_id
        and result.get("user_id") == user_id
        and result.get("finger_slot") == finger_slot
        and valid_id(result.get("intent_id"))
    )

    return {
        "intent_id": result["intent_id"],
        "terminal_id": terminal_id,
        "user_id": user_id,
        "finger_slot": finger_slot,
        "state": "queued",
    }


# WCCR_NATIVE_ADMIN_DELETE_V1

from services.terminal_employee_delete_intent_v1 import queue_native_delete
from services.terminal_employee_maintenance_authorization_v1 import authorization as native_employee_authorization


def delete_fingerprint(
    connection,
    *,
    context,
    session_token,
    user_id,
    finger_slot,
    account_active,
    sessions=bound_admin_sessions,
):

    actor_id, terminal_id, bridge = operation_context(
        connection,
        context=context,
        session_token=session_token,
        user_id=user_id,
        finger_slot=finger_slot,
        account_active=account_active,
        sessions=sessions,
    )

    require(
        bridge(
            actor_id,
            "revoke",
            terminal_id,
            user_id,
        ) is True
    )

    # Preserve the existing maintenance authorization.
    # Do not bypass the downstream delete_one policy.

    require(native_employee_authorization(connection, authenticated_actor_id=actor_id, terminal_id=terminal_id, user_id=user_id, account_active=account_active, replacement=False)(actor_id, terminal_id, 'delete_one') is True)

    require(
        connection.execute(
            "PRAGMA recursive_triggers"
        ).fetchone()[0] == 1
    )

    slots = employee_fingerprint_slots(
        connection,
        terminal_id,
        user_id,
    )

    require(
        [item["slot"] for item in slots] == [1, 2]
    )

    require(
        all(
            item["state"] in (
                "active",
                "not_registered",
            )
            for item in slots
        )
    )

    selected = slots[finger_slot - 1]

    require(selected["state"] == "active")

    target_id = selected["fingerprint_id"]

    require(
        type(target_id) is int
        and 1 <= target_id <= 65534
    )

    rows = connection.execute(
        """
        SELECT id, verified_at
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=?
          AND user_id=?
          AND finger_slot=?
          AND fingerprint_id=?
          AND state='active'
        """,
        (
            terminal_id,
            user_id,
            finger_slot,
            target_id,
        ),
    ).fetchall()

    require(len(rows) == 1)
    require(rows[0][1] is not None)

    binding_id = rows[0][0]

    require(valid_id(binding_id))

    connection.execute(
        "SAVEPOINT wccr_native_admin_delete_v1"
    )

    try:

        result = queue_native_delete(connection, actor_id=actor_id, terminal_id=terminal_id, user_id=user_id, finger_slot=finger_slot, target_id=target_id, binding_id=binding_id, operation='delete', account_active=account_active)

        require(connection.in_transaction)
        require(type(result) is dict)

        require(
            result.get("state") == "waiting_inventory"
            and result.get("actor_id") == actor_id
            and result.get("terminal_id") == terminal_id
            and result.get("user_id") == user_id
            and result.get("finger_slot") == finger_slot
            and result.get("target_id") == target_id
            and result.get("binding_id") == binding_id
        )

        require(
            type(result.get("intent_id")) is str
            and bool(result["intent_id"])
        )

        response = {
            "intent_id": result["intent_id"],
            "terminal_id": terminal_id,
            "user_id": user_id,
            "finger_slot": finger_slot,
            "state": "waiting_inventory",
        }

    except BaseException:

        connection.execute(
            "ROLLBACK TO wccr_native_admin_delete_v1"
        )

        connection.execute(
            "RELEASE wccr_native_admin_delete_v1"
        )

        raise

    connection.execute(
        "RELEASE wccr_native_admin_delete_v1"
    )

    return response


# WCCR_NATIVE_ADMIN_REPLACE_V1

from services.terminal_employee_delete_intent_v1 import (
    get_intent as get_delete_intent,
)


REPLACEMENT_REASON = (
    "Fingerprint replacement requested "
    "from terminal administration"
)


def reregister_fingerprint(
    connection,
    *,
    context,
    session_token,
    user_id,
    finger_slot,
    account_active,
    sessions=bound_admin_sessions,
):

    actor_id, terminal_id, bridge = operation_context(
        connection,
        context=context,
        session_token=session_token,
        user_id=user_id,
        finger_slot=finger_slot,
        account_active=account_active,
        sessions=sessions,
    )

    for action in ("enroll", "replace", "revoke"):

        require(
            bridge(
                actor_id,
                action,
                terminal_id,
                user_id,
            ) is True
        )

    require(native_employee_authorization(connection, authenticated_actor_id=actor_id, terminal_id=terminal_id, user_id=user_id, account_active=account_active, replacement=True)(actor_id, terminal_id, 'delete_one') is True)

    require(
        connection.execute(
            "PRAGMA recursive_triggers"
        ).fetchone()[0] == 1
    )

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

    require(policy is not None)
    require(tuple(policy) == (1, 1, 1))

    slots = employee_fingerprint_slots(
        connection,
        terminal_id,
        user_id,
    )

    require(
        [item["slot"] for item in slots] == [1, 2]
    )

    require(
        all(
            item["state"] in (
                "active",
                "not_registered",
            )
            for item in slots
        )
    )

    selected = slots[finger_slot - 1]

    require(selected["state"] == "active")

    target_id = selected["fingerprint_id"]

    require(
        type(target_id) is int
        and 1 <= target_id <= 65534
    )

    rows = connection.execute(
        """
        SELECT id, verified_at
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=?
          AND user_id=?
          AND finger_slot=?
          AND fingerprint_id=?
          AND state='active'
        """,
        (
            terminal_id,
            user_id,
            finger_slot,
            target_id,
        ),
    ).fetchall()

    require(len(rows) == 1)
    require(rows[0][1] is not None)

    binding_id = rows[0][0]

    require(valid_id(binding_id))

    foreign_slot = connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_fingerprint_v1
        WHERE user_id=?
          AND finger_slot=?
          AND terminal_id!=?
          AND state!='revoked'
        LIMIT 1
        """,
        (user_id, finger_slot, terminal_id),
    ).fetchone()

    require(foreign_slot is None)

    unfinished = connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=?
          AND state IN (
              'pending',
              'recovery_required'
          )
        LIMIT 1
        """,
        (terminal_id,),
    ).fetchone()

    require(unfinished is None)

    connection.execute(
        "SAVEPOINT wccr_native_replace_v1"
    )

    try:

        result = queue_native_delete(connection, actor_id=actor_id, terminal_id=terminal_id, user_id=user_id, finger_slot=finger_slot, target_id=target_id, binding_id=binding_id, operation='reregister', account_active=account_active)

        require(connection.in_transaction)
        require(type(result) is dict)

        intent_id = result.get("intent_id")

        require(
            type(intent_id) is str
            and bool(intent_id)
        )

        persisted = get_delete_intent(
            connection,
            intent_id,
        )

        require(type(persisted) is dict)

        expected = {
            "actor_id": actor_id,
            "terminal_id": terminal_id,
            "user_id": user_id,
            "finger_slot": finger_slot,
            "binding_id": binding_id,
            "target_id": target_id,
            "state": "waiting_inventory",
        }

        require(
            all(
                result.get(key) == value
                and persisted.get(key) == value
                for key, value in expected.items()
            )
        )

        require(
            persisted.get("reason")
            == REPLACEMENT_REASON
        )

        response = {
            "intent_id": intent_id,
            "terminal_id": terminal_id,
            "user_id": user_id,
            "finger_slot": finger_slot,
            "operation": "reregister",
            "state": "waiting_inventory",
        }

    except BaseException:

        connection.execute(
            "ROLLBACK TO wccr_native_replace_v1"
        )

        connection.execute(
            "RELEASE wccr_native_replace_v1"
        )

        raise

    connection.execute(
        "RELEASE wccr_native_replace_v1"
    )

    return response


# WCCR_NATIVE_SCANNER_SAFETY_V1
from services.terminal_admin_scanner_safety_v1 import terminal_busy


# WCCR_NATIVE_HOUSEKEEPING_INTEGRATION_V1
from services.terminal_admin_scanner_safety_v1 import (
    expire_native_waiting,
)
