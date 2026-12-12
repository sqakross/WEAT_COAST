
"""Trusted ERP administrative enrollment service."""

import sqlite3
from contextlib import closing

from services.erp_permission_registry import ERP_PERMISSION_INDEX
from services.terminal_permission_registry_v1 import PERMISSION_CODES
from services.terminal_erp_bridge_v1 import TerminalErpBridge
from services.terminal_enrollment_intent_v1 import EnrollmentIntentService
from services.terminal_employee_policy_http_v1 import terminal_database_path


def require_id(value):

    if type(value) is not int or value <= 0:
        raise ValueError("Invalid identity")

    return value


def require_actor(actor):

    if actor is None:
        raise PermissionError("Authentication required")

    if actor.is_authenticated is not True:
        raise PermissionError("Authentication required")

    if actor.is_active is not True:
        raise PermissionError("Inactive account")

    return require_id(actor.id)


def create_enrollment_intent(
    connection,
    *,
    actor,
    terminal_id,
    user_id,
):

    actor_id = require_actor(actor)

    require_id(terminal_id)
    require_id(user_id)

    if not isinstance(connection,sqlite3.Connection):
        raise TypeError("SQLite connection required")

    if not connection.in_transaction:
        raise RuntimeError("Active transaction required")

    if connection.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0] != 1:
        raise RuntimeError("Foreign keys required")

    def account_active(uid):

        return connection.execute(
            'SELECT 1 FROM "user" WHERE id=?',
            (uid,)
        ).fetchone() is not None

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

    if bridge(
        actor_id,"enroll",terminal_id,user_id
    ) is not True:
        raise PermissionError("Enrollment not permitted")

    policy = connection.execute(
        """
        SELECT enabled,enrollment_allowed
        FROM wccr_terminal_employee_policy_v1
        WHERE user_id=?
        """,
        (user_id,)
    ).fetchone()

    if policy != (1,1):
        raise PermissionError(
            "Fingerprint enrollment is disabled for this employee"
        )

    # WCCR_EMPLOYEE_TWO_FINGERPRINTS_V1

    slots = employee_fingerprint_slots(
        connection, terminal_id, user_id
    )

    if any(
        item["state"] in (
            "pending", "recovery_required", "unverified"
        )
        for item in slots
    ):
        raise ValueError(
            "Unfinished or unverified fingerprint registration"
        )

    available = [
        item["slot"]
        for item in slots
        if item["state"] == "not_registered"
    ]

    if not available:
        raise ValueError(
            "Both fingerprint slots are already registered"
        )

    slot = available[0]

    busy = connection.execute(
        """
        SELECT 1
        FROM wccr_terminal_enrollment_intent_v1
        WHERE terminal_id=?
          AND state IN (
              'queued','reserved','recovery_required'
          )
        LIMIT 1
        """,
        (terminal_id,)
    ).fetchone()

    if busy is not None:
        raise ValueError("Terminal busy")

    return EnrollmentIntentService(
        connection,bridge
    ).create(
        actor_id,
        terminal_id,
        user_id,
        slot,
        "Fingerprint registration requested by ERP administrator"
    )

def employee_fingerprint_slots(
    connection, terminal_id, user_id
):
    """Read-only employee fingerprint projection."""

    slots = {
        number: {
            "slot": number,
            "state": "not_registered",
            "fingerprint_id": None
        }
        for number in (1, 2)
    }

    rows = connection.execute(
        """
        SELECT finger_slot, fingerprint_id,
               state, verified_at
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=?
          AND user_id=?
          AND state IN (
              'active','pending','recovery_required'
          )
        ORDER BY finger_slot
        """,
        (terminal_id, user_id)
    ).fetchall()

    seen = set()

    for slot, fingerprint_id, state, verified_at in rows:

        if slot not in slots or slot in seen:
            raise ValueError("Invalid live fingerprint slots")

        seen.add(slot)

        if state == "active" and verified_at is None:
            state = "unverified"

        slots[slot] = {
            "slot": slot,
            "state": state,
            "fingerprint_id": fingerprint_id
        }

    return [slots[1], slots[2]]



def create_enrollment_from_erp(
    *,
    actor,
    terminal_id,
    user_id,
    orm_session,
):

    require_actor(actor)

    database = terminal_database_path(orm_session)

    with closing(
        sqlite3.connect(
            database.as_uri() + "?mode=rw",
            uri=True,
            timeout=3.0,
        )
    ) as connection:

        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA recursive_triggers=ON")
        connection.execute("BEGIN IMMEDIATE")

        try:

            result = create_enrollment_intent(
                connection,
                actor=actor,
                terminal_id=terminal_id,
                user_id=user_id,
            )

            connection.commit()

            return result

        except BaseException:

            connection.rollback()
            raise
