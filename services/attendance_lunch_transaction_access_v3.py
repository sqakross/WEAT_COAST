
"""Transaction-local authorization using existing ERP access."""

from extensions import db
from models import User

from services.attendance_lunch_access_v3 import (
    MANAGE_POLICY,
    RECALCULATE,
    MANAGE_PERIODS,
    PERMISSIONS,
    has_permission,
)


# WCCR_PERMISSION_LIGHTWEIGHT_LOAD_V1
from sqlalchemy.orm import lazyload as _wccr_lunch_lazyload

def has_transaction_permission(
    conn, actor_id, permission
):
    if not conn.in_transaction:
        raise RuntimeError(
            "Authorization requires active transaction"
        )

    if type(actor_id) is not int or actor_id <= 0:
        return False

    if permission not in PERMISSIONS:
        return False

    if (
        db.session.connection()
        .connection.driver_connection
        is not conn
    ):
        raise RuntimeError(
            "Authorization connection mismatch"
        )

    if (
        db.session.new
        or db.session.dirty
        or db.session.deleted
    ):
        raise RuntimeError(
            "Pending ORM mutations before authorization"
        )

    with db.session.no_autoflush:
        db.session.expire_all()

        actor = db.session.get(User, actor_id, populate_existing=True, options=[_wccr_lunch_lazyload('*')])

        allowed = has_permission(
            actor, permission
        )

    if (
        not conn.in_transaction
        or db.session.connection()
        .connection.driver_connection
        is not conn
    ):
        raise RuntimeError(
            "Authorization transaction changed"
        )

    return bool(allowed)


def require_permission(conn, actor_id, permission):
    if not has_transaction_permission(
        conn, actor_id, permission
    ):
        raise PermissionError(
            "Auto Lunch permission denied"
        )

    return True


def require_apply(
    conn, actor_id, *, policy_changed
):
    if type(policy_changed) is not bool:
        raise ValueError(
            "Invalid policy change flag"
        )

    require_permission(
        conn, actor_id, RECALCULATE
    )

    if policy_changed:
        require_permission(
            conn, actor_id, MANAGE_POLICY
        )

    return True
