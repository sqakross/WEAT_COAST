
# WCCR_USER_ROLE_TRANSACTION_V1

from sqlalchemy import select, text
from extensions import db
from models import User

from services.user_role_policy_v1 import (
    validate_role_change,
    normalized_role,
    can_manage_roles,
)


def lock_role_transaction():
    session = db.session

    if session.new or session.dirty or session.deleted:
        raise RuntimeError(
            "Unexpected pending changes before role transaction"
        )

    session.rollback()

    if session.get_bind().dialect.name != "sqlite":
        raise RuntimeError(
            "Unsupported role transaction database"
        )

    # WCCR_ROLE_TRANSACTION_LOCK_FIX
    try:
        connection = session.connection()
        raw = connection.connection.driver_connection

        if raw.in_transaction:
            connection.exec_driver_sql(
                "UPDATE user SET role = role WHERE 0"
            )
        else:
            connection.exec_driver_sql("BEGIN IMMEDIATE")

        if not raw.in_transaction:
            raise RuntimeError(
                "Unable to acquire role transaction"
            )

    except Exception:
        session.rollback()
        raise


def stage_role_change(
    *,
    actor_id,
    target_id,
    new_role,
    expected_role,
):
    session = db.session

    connection = session.connection()

    if connection.dialect.name != "sqlite":
        raise RuntimeError("Unsupported database")

    raw = connection.connection.driver_connection

    if not raw.in_transaction:
        raise RuntimeError(
            "Role change requires a locked transaction"
        )

    actor = session.get(
        User,
        actor_id,
        populate_existing=True,
    )

    if not can_manage_roles(actor):
        raise PermissionError(
            "Change User Roles permission is required"
        )

    target = session.get(
        User,
        target_id,
        populate_existing=True,
    )

    if target is None:
        raise LookupError("Employee not found")

    has_open_shift = bool(
        session.execute(
            text(
                "SELECT EXISTS ("
                "SELECT 1 FROM employee_time_shifts "
                "WHERE user_id=:uid "
                "AND (ended_at IS NULL OR status='open')"
                ")"
            ),
            {"uid": target_id},
        ).scalar_one()
    )

    superadmin_count = session.execute(
        text(
            "SELECT COUNT(*) FROM user "
            "WHERE lower(role)='superadmin'"
        )
    ).scalar_one()

    changed = validate_role_change(
        actor,
        target,
        new_role,
        expected_role=expected_role,
        has_open_shift=has_open_shift,
        superadmin_count=superadmin_count,
    )

    if changed:
        target.role = new_role
        session.flush()

    return changed
