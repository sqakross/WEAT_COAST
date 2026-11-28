"""Atomic employee creation with transactional audit."""

# WCCR_ATOMIC_USER_CREATION_V1

from sqlalchemy import func
from extensions import db
from models import User

from services.primary_account_guard_v1 import (
    creation_allowed,
)

from services.user_role_transaction_v1 import (
    lock_role_transaction,
)

from services.user_access_profile_v1 import (
    read_access_profile,
)

from services.user_role_assignment_audit_v1 import (
    append_role_assignment,
)

from services.user_role_policy_v1 import VALID_ROLES

ADMIN_CREATION_ENABLED = False


def create_user(*, actor_id, username, password, role):
    if type(actor_id) is not int or actor_id <= 0:
        raise ValueError("Invalid actor ID")

    if not isinstance(username, str):
        raise ValueError("Invalid username")

    username = username.strip()

    if not username or len(username) > 64:
        raise ValueError("Invalid username")

    if not isinstance(password, str) or not password:
        raise ValueError("Password is required")

    if not isinstance(role, str):
        raise ValueError("Invalid role")

    role = role.strip().lower()

    if role not in VALID_ROLES:
        raise ValueError("Invalid role")

    session = db.session

    if session.new or session.dirty or session.deleted:
        raise RuntimeError(
            "Unexpected pending database changes"
        )

    try:
        lock_role_transaction()

        actor = session.get(
            User,
            actor_id,
            populate_existing=True,
        )

        if actor is None:
            raise PermissionError("Actor not found")

        if not creation_allowed(actor, role):
            raise PermissionError(
                "User creation is not authorized"
            )

        # WCCR_FINAL_TRANSACTION_ACTIVATION_GUARD
        from services.user_transaction_activation_guard_v1 import (
            restricted_delegation_enabled,
        )
        delegation_enabled = restricted_delegation_enabled()

        # WCCR_FINAL_ATOMIC_PRIMARY_GUARD
        from services.primary_superadmin_v1 import (
            is_primary_superadmin,
        )
        actor_is_primary = is_primary_superadmin(actor)
        if not actor_is_primary and not delegation_enabled:
            raise PermissionError(
                "Admin creation is not activated"
            )

        duplicate = session.query(User.id).filter(
            func.lower(User.username)
            == username.lower()
        ).first()

        if duplicate is not None:
            raise ValueError("Username already exists")

        target = User(
            username=username,
            role=role,
        )

        target.set_password(password)

        session.add(target)
        session.flush()

        target_id = int(target.id)

        after = read_access_profile(
            session,
            target_id,
        )

        if after.role != role:
            raise RuntimeError(
                "Created role differs from requested role"
            )

        if (
            after.erp_overrides
            or after.appliance_permissions
            or after.warehouse_access
        ):
            raise RuntimeError(
                "Unexpected inherited access profile"
            )


        delegation_policy = None

        if not actor_is_primary:
            if actor.role not in ("admin", "superadmin"):
                raise PermissionError("Unauthorized delegator")

            if role == "superadmin":
                raise PermissionError("Protected role")

            from services.user_delegation_policy_store_v1 import (
                validate_policy,
            )

            delegation_policy = validate_policy({
                "version": 1,
                "certified_operations": [],
                "scope_version": 1,
                "allowed_erp_permissions": [],
                "allowed_appliance_permissions": [],
                "allowed_warehouses": [],
                "default_warehouse_id": None,
            })

        audit_id = append_role_assignment(
            session,
            actor_id=actor_id,
            actor_username=actor.username,
            actor_role=actor.role,
            target_id=target_id,
            target_username=target.username,
            before_profile=None,
            after_profile=after,
            source="create_user",
            restrictions=(
                {} if actor_is_primary else {
                    "delegation_policy": delegation_policy,
                    "policy_mode": "deny_uncertified",
                }
            ),
        )

        if type(audit_id) is not int or audit_id <= 0:
            raise RuntimeError("Creation audit failed")

        # WCCR_FINAL_ATOMIC_POLICY_LIFECYCLE_V1
        from services.user_atomic_policy_lifecycle_v1 import (
            stage_primary_policy_cleanup,
        )

        if actor_is_primary:
            stage_primary_policy_cleanup(
                session,
                actor=actor,
                target_id=target_id,
                audit_id=audit_id,
                source="create_user",
            )
        else:
            from services.user_restricted_policy_writer_v1 import (
                stage_restricted_policy,
            )

            session.flush()

            connection = session.connection()

            if connection.dialect.name != "sqlite":
                raise RuntimeError("SQLite transaction required")

            raw_connection = (
                connection.connection.driver_connection
            )

            stage_restricted_policy(
                raw_connection,
                actor=actor,
                target_id=target_id,
                assigned_role=role,
                audit_id=audit_id,
                policy=delegation_policy,
            )

        session.commit()

        return {
            "user_id": target_id,
            "audit_id": audit_id,
        }

    except Exception:
        session.rollback()
        raise
