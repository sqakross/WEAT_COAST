"""Durable employee fingerprint replacement continuation.

Caller owns the authenticated SQLite write transaction.

No physical scanner commands.
No direct fingerprint revocation.
No attendance changes.
No transaction commits.

Schema installation must be performed separately
through a controlled production migration.
"""

import time
import sqlite3

from services.erp_permission_registry import ERP_PERMISSION_INDEX

from services.terminal_permission_registry_v1 import (
    PERMISSION_CODES,
)

from services.terminal_erp_bridge_v1 import (
    TerminalErpBridge,
)

from services.terminal_admin_employee_operations_v1 import (
    REPLACEMENT_REASON,
    require,
    valid_id,
    require_transaction,
)

from services.terminal_employee_delete_intent_v1 import (
    TABLE as DELETE_TABLE,
    get_intent,
    require_authorized as require_delete_authorized,
)

from services.terminal_employee_delete_dispatch_v1 import (
    load_employee_identity,
)

from services.terminal_employee_delete_recovery_v1 import (
    require_revoked_binding,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE as APPROVAL_TABLE,
    load as load_approval,
    match_context,
)

from services.terminal_enrollment_admin_v1 import (
    employee_fingerprint_slots,
)

from services.terminal_enrollment_intent_v1 import (
    EnrollmentIntentService,
)


# WCCR_NATIVE_REPLACEMENT_CONTINUATION_V1

TABLE = "wccr_terminal_admin_replacement_continuation_v1"

MAX_CONTINUATION_AGE = 300

SCHEMA = """
CREATE TABLE IF NOT EXISTS
wccr_terminal_admin_replacement_continuation_v1 (
    delete_intent_id TEXT PRIMARY KEY,
    approval_id TEXT NOT NULL UNIQUE,
    enrollment_intent_id INTEGER NOT NULL UNIQUE,
    terminal_id INTEGER NOT NULL,
    actor_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    finger_slot INTEGER NOT NULL CHECK(finger_slot IN (1,2)),
    binding_id INTEGER NOT NULL UNIQUE,
    created_at INTEGER NOT NULL
)
"""


def install_schema(connection):

    require_transaction(connection)

    connection.execute(SCHEMA)


def existing_continuation(connection, delete_intent_id):

    cursor = connection.execute(
        f"""
        SELECT *
        FROM {TABLE}
        WHERE delete_intent_id=?
        """,
        (delete_intent_id,),
    )

    row = cursor.fetchone()

    if row is None:
        return None

    return dict(
        zip(
            [item[0] for item in cursor.description],
            row,
        )
    )


def replacement_intent(connection, approval_id):

    from services.terminal_employee_delete_scope_v1 import (
        TABLE as SCOPE_TABLE,
        load_scope,
        require_matching_intent,
    )

    exists = connection.execute(
        """
        SELECT 1 FROM sqlite_master
        WHERE type='table' AND name=?
        """,
        (SCOPE_TABLE,),
    ).fetchone()

    if exists is None:
        return None

    rows = connection.execute(
        f"""
        SELECT intent_id
        FROM {DELETE_TABLE}
        WHERE approval_id=?
        """,
        (approval_id,),
    ).fetchall()

    require(len(rows) <= 1)

    if not rows:
        return None

    scope = load_scope(
        connection,
        rows[0][0],
    )

    if scope is None:
        return None

    intent = require_matching_intent(
        connection,
        scope,
    )

    require(
        intent["state"] == "approved"
        and intent["approval_id"] == approval_id
    )

    if scope["operation"] != "reregister":
        return None

    return intent


def continue_replacement(
    connection,
    *,
    context,
    approval_id,
    account_active,
    now=None,
):

    require_transaction(connection)

    require(
        connection.execute(
            "PRAGMA recursive_triggers"
        ).fetchone()[0] == 1
    )

    require(type(context) is dict)
    require(callable(account_active))

    require(
        type(approval_id) is str
        and bool(approval_id)
    )

    now = int(time.time()) if now is None else now

    require(valid_id(now))

    intent = replacement_intent(
        connection,
        approval_id,
    )

    if intent is None:

        return {
            "state": "not_replacement",
        }

    actor_id = intent["actor_id"]
    terminal_id = intent["terminal_id"]
    user_id = intent["user_id"]
    finger_slot = intent["finger_slot"]
    binding_id = intent["binding_id"]

    require(valid_id(actor_id))
    require(valid_id(terminal_id))
    require(valid_id(user_id))
    require(valid_id(binding_id))

    require(
        type(finger_slot) is int
        and finger_slot in (1, 2)
    )

    require(
        context.get("terminal_id") == terminal_id
    )

    approval = load_approval(
        connection,
        approval_id,
    )

    require(type(approval) is dict)

    # Existing signed maintenance context validation.
    # WCCR_REPLACEMENT_CONTEXT_FIX_V1
    # WCCR_REPLACEMENT_SIGNED_ACTION_FIX_V1
    signed_action = context.get("action")

    require(
        signed_action in (
            "MAINTENANCE_CONFIRM",
            "MAINTENANCE_RECONCILE",
        )
    )

    accepted_at = match_context(
        approval,
        context,
        signed_action,
    )

    require(valid_id(accepted_at))
    require(accepted_at <= now + 5)
    require(now - accepted_at <= 30)

    require(
        approval["approval_id"] == approval_id
        and approval["terminal_id"] == terminal_id
        and approval["actor_id"] == actor_id
        and approval["action"] == "delete_one"
        and approval["target_id"] == intent["target_id"]
    )

    if approval["state"] != "completed":

        return {
            "state": "waiting_for_deletion",
        }

    employee = load_employee_identity(
        connection,
        approval_id,
    )

    require(
        employee["binding_id"] == binding_id
        and employee["terminal_id"] == terminal_id
        and employee["user_id"] == user_id
        and employee["finger_slot"] == finger_slot
        and employee["fingerprint_id"] == intent["target_id"]
        and employee["binding_verified_at"]
            == intent["binding_verified_at"]
    )

    # Reuse the existing recovery service's exact
    # revoked-binding identity verification.
    require_revoked_binding(
        connection,
        approval,
        employee,
    )

    previous = existing_continuation(
        connection,
        intent["intent_id"],
    )

    if previous is not None:

        require(
            previous["approval_id"] == approval_id
            and previous["terminal_id"] == terminal_id
            and previous["actor_id"] == actor_id
            and previous["user_id"] == user_id
            and previous["finger_slot"] == finger_slot
            and previous["binding_id"] == binding_id
        )

        return {
            "state": "already_continued",
            "enrollment_intent_id":
                previous["enrollment_intent_id"],
        }

    completed_at = approval["completed_at"]

    require(valid_id(completed_at))

    require(
        0 <= now - completed_at
        <= MAX_CONTINUATION_AGE
    )

    require(account_active(actor_id) is True)
    require(account_active(user_id) is True)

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

    for action in ("enroll", "replace", "revoke"):

        require(
            bridge(
                actor_id,
                action,
                terminal_id,
                user_id,
            ) is True
        )


    # WCCR_NATIVE_REPLACEMENT_COMPLETION_V1

    from services.terminal_employee_maintenance_authorization_v1 import (
        authorization as employee_authorization,
    )

    authorize = employee_authorization(
        connection,
        authenticated_actor_id=actor_id,
        terminal_id=terminal_id,
        user_id=user_id,
        account_active=account_active,
        replacement=True,
    )

    require(
        authorize(
            actor_id,
            terminal_id,
            "delete_one",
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

    require(
        policy is not None
        and tuple(policy) == (1, 1, 1)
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

    require(
        slots[finger_slot - 1]["state"]
        == "not_registered"
    )

    occupied = connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_fingerprint_v1
        WHERE user_id=?
          AND finger_slot=?
          AND state!='revoked'
        LIMIT 1
        """,
        (user_id, finger_slot),
    ).fetchone()

    require(occupied is None)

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

    maintenance = connection.execute(
        f"""
        SELECT 1
        FROM {APPROVAL_TABLE}
        WHERE terminal_id=?
          AND state IN (
              'approved',
              'dispatched',
              'recovery_required'
          )
        LIMIT 1
        """,
        (terminal_id,),
    ).fetchone()

    require(maintenance is None)

    connection.execute(
        "SAVEPOINT wccr_replacement_continue_v1"
    )

    try:

        result = EnrollmentIntentService(
            connection,
            bridge,
        ).create(
            actor_id,
            terminal_id,
            user_id,
            finger_slot,
            "Fingerprint replacement after verified deletion",
        )

        require(connection.in_transaction)
        require(type(result) is dict)

        require(
            result.get("actor_id") == actor_id
            and result.get("terminal_id") == terminal_id
            and result.get("user_id") == user_id
            and result.get("finger_slot") == finger_slot
            and result.get("state") == "queued"
            and valid_id(result.get("intent_id"))
        )

        enrollment_id = result["intent_id"]

        connection.execute(
            f"""
            INSERT INTO {TABLE} (
                delete_intent_id,
                approval_id,
                enrollment_intent_id,
                terminal_id,
                actor_id,
                user_id,
                finger_slot,
                binding_id,
                created_at
            )
            VALUES (?,?,?,?,?,?,?,?,?)
            """,
            (
                intent["intent_id"],
                approval_id,
                enrollment_id,
                terminal_id,
                actor_id,
                user_id,
                finger_slot,
                binding_id,
                now,
            ),
        )

    except BaseException:

        connection.execute(
            "ROLLBACK TO wccr_replacement_continue_v1"
        )

        connection.execute(
            "RELEASE wccr_replacement_continue_v1"
        )

        raise

    connection.execute(
        "RELEASE wccr_replacement_continue_v1"
    )

    return {
        "state": "queued",
        "enrollment_intent_id": enrollment_id,
        "user_id": user_id,
        "finger_slot": finger_slot,
    }