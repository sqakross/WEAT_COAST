"""Atomic role assignment with mandatory persistent audit."""

# WCCR_ATOMIC_ROLE_ASSIGNMENT_V1

from extensions import db
from models import User

from services.user_role_transaction_v1 import (
    lock_role_transaction,
    stage_role_change,
)

from services.user_access_profile_v1 import (
    read_access_profile,
)

from services.user_role_assignment_audit_v1 import (
    append_role_assignment,
)

ADMIN_DELEGATION_ENABLED = False

VALID_SOURCES = frozenset({
    "manage_users",
    "employee_settings",
})

def assign_role(
    *,
    actor_id,
    target_id,
    new_role,
    expected_role,
    source,
):
    if (
        type(actor_id) is not int
        or actor_id < 1
        or type(target_id) is not int
        or target_id < 1
    ):
        raise ValueError("Invalid employee ID")

    if actor_id == target_id:
        raise PermissionError(
            "Cannot change your own role"
        )

    if source not in VALID_SOURCES:
        raise ValueError(
            "Invalid assignment source"
        )

    session = db.session

    lock_role_transaction()

    try:
        actor = session.get(
            User,
            actor_id,
            populate_existing=True,
        )

        if (
            actor is None
            or not actor.is_active
            or not actor.is_authenticated
        ):
            raise PermissionError(
                "Unauthorized actor"
            )

        # WCCR_FINAL_TRANSACTION_ACTIVATION_GUARD
        from services.user_transaction_activation_guard_v1 import (
            restricted_delegation_enabled,
        )
        restricted_delegation_enabled()

        # WCCR_FINAL_ATOMIC_PRIMARY_GUARD
        from services.primary_superadmin_v1 import (
            is_primary_superadmin,
        )
        if not is_primary_superadmin(actor):
            raise PermissionError(
                "Restricted Admin delegation "
                "is not activated"
            )

        target = session.get(
            User,
            target_id,
            populate_existing=True,
        )

        if target is None:
            raise LookupError(
                "Employee not found"
            )

        before = read_access_profile(
            session,
            target_id,
        )

        # WCCR_PRIMARY_ASSIGNMENT_BOUNDARY_V1
        from services.primary_superadmin_v1 import (
            can_assign_role_boundary,
        )
        if not can_assign_role_boundary(
            actor, target, new_role
        ):
            raise PermissionError(
                "Protected Superadmin role assignment denied"
            )

        changed = stage_role_change(
            actor_id=actor_id,
            target_id=target_id,
            new_role=new_role,
            expected_role=expected_role,
        )

        if not changed:
            session.rollback()

            return {
                "changed": False,
                "audit_id": None,
            }

        after = read_access_profile(
            session,
            target_id,
        )

        if after.role != new_role:
            raise RuntimeError(
                "Role assignment verification failed"
            )

        if (
            before.erp_overrides
            != after.erp_overrides
            or before.appliance_permissions
            != after.appliance_permissions
            or before.warehouse_access
            != after.warehouse_access
        ):
            raise RuntimeError(
                "Unexpected access profile mutation"
            )

        audit_id = append_role_assignment(
            session,
            actor_id=actor_id,
            actor_username=actor.username,
            actor_role=actor.role,
            target_id=target_id,
            target_username=target.username,
            before_profile=before,
            after_profile=after,
            source=source,
            restrictions={},
        )

        if type(audit_id) is not int or audit_id < 1:
            raise RuntimeError(
                "Role audit insertion failed"
            )

        # WCCR_FINAL_ATOMIC_POLICY_LIFECYCLE_V1
        from services.user_atomic_policy_lifecycle_v1 import (
            stage_primary_policy_cleanup,
        )

        stage_primary_policy_cleanup(
            session,
            actor=actor,
            target_id=target_id,
            audit_id=audit_id,
            source=source,
        )

        session.commit()

        return {
            "changed": True,
            "audit_id": audit_id,
        }

    except Exception:
        session.rollback()
        raise
