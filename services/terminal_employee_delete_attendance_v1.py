"""Employee fingerprint deletion attendance guard.

Must run inside the same database transaction as attendance
admission, before creating or modifying an attendance session.

No attendance records are modified by this module.
"""

from services.terminal_employee_delete_storage_v1 import (
    TABLE as EMPLOYEE_TABLE,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE as APPROVAL_TABLE,
    transaction,
)

from services.terminal_maintenance_policy_v1 import (
    require,
    identity,
)


BLOCKING_STATES = (
    "approved",
    "dispatched",
    "recovery_required",
)


class EmployeeFingerprintMaintenanceRequired(ValueError):
    """Employee biometric attendance temporarily unavailable."""


def employee_delete_block(db, *, user_id):
    transaction(db)

    user_id = identity(user_id)

    require(
        db.execute(
            "PRAGMA recursive_triggers"
        ).fetchone()[0] == 1,
        "Recursive triggers required"
    )

    row = db.execute(
        f"""
        SELECT
            a.approval_id,
            a.state,
            e.terminal_id,
            e.finger_slot,
            e.fingerprint_id
        FROM {EMPLOYEE_TABLE} e
        JOIN {APPROVAL_TABLE} a
          ON a.approval_id=e.approval_id
        WHERE e.user_id=?
          AND a.state IN (
              'approved',
              'dispatched',
              'recovery_required'
          )
        ORDER BY
            CASE a.state
                WHEN 'recovery_required' THEN 0
                WHEN 'dispatched' THEN 1
                ELSE 2
            END,
            a.created_at,
            a.approval_id
        LIMIT 1
        """,
        (user_id,)
    ).fetchone()

    if row is None:
        return None

    return {
        "approval_id": row[0],
        "state": row[1],
        "terminal_id": row[2],
        "finger_slot": row[3],
        "fingerprint_id": row[4],
    }


def require_employee_attendance_allowed(db, *, user_id):
    blocked = employee_delete_block(
        db,
        user_id=user_id,
    )

    if blocked is not None:
        raise EmployeeFingerprintMaintenanceRequired(
            "Fingerprint maintenance in progress. "
            "Please contact your administrator."
        )

    return True
