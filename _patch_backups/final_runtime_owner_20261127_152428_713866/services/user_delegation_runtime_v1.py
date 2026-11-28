# WCCR_FINAL_DELEGATION_RUNTIME_V1

import logging

from services.user_delegation_integrity_v1 import (
    read_verified_policy,
)

RUNTIME_ENABLED = False

EMPTY_SCOPE = {
    "allowed_erp_permissions": (),
    "allowed_appliance_permissions": (),
    "allowed_warehouses": (),
    "default_warehouse_id": None,
}


def denied_scope():
    return dict(EMPTY_SCOPE)


def resolve_scope(connection, user_id, current_role, owner_id):
    try:
        stored = read_verified_policy(
            connection,
            user_id,
        )

        latest = connection.execute(
            """
            SELECT actor_user_id, actor_role
            FROM user_role_assignment_audit_v1
            WHERE target_user_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (user_id,),
        ).fetchone()

        if stored is None:
            if latest is not None:
                actor_id, actor_role = latest

                if actor_role == "admin":
                    return denied_scope()

                if (
                    actor_role == "superadmin"
                    and actor_id != owner_id
                ):
                    return denied_scope()

            return None

        if stored["assigned_role"] != current_role:
            return denied_scope()

        policy = stored["policy"]

        if policy.get("scope_version") != 1:
            return denied_scope()

        return {
            "allowed_erp_permissions":
                tuple(policy["allowed_erp_permissions"]),
            "allowed_appliance_permissions":
                tuple(policy["allowed_appliance_permissions"]),
            "allowed_warehouses":
                tuple(policy["allowed_warehouses"]),
            "default_warehouse_id":
                policy["default_warehouse_id"],
        }

    except Exception:
        logging.getLogger(__name__).exception(
            "Delegation scope verification failed"
        )
        return denied_scope()


def current_scope(user):
    if not RUNTIME_ENABLED:
        return None

    if user is None:
        return denied_scope()

    try:
        from extensions import db

        from services.primary_superadmin_v1 import (
            is_primary_superadmin,
        )

        if not user.is_active:
            return denied_scope()

        if is_primary_superadmin(user):
            return None

        connection = db.session.connection()

        if connection.dialect.name != "sqlite":
            return denied_scope()

        raw = connection.connection.driver_connection

        # The verified owner identity must be supplied
        # by the activation integration.
        # Until then no unverified owner bypass is allowed.
        owner_id = None

        return resolve_scope(
            raw,
            user.id,
            user.role,
            owner_id,
        )

    except Exception:
        logging.getLogger(__name__).exception(
            "Delegation runtime lookup failed"
        )
        return denied_scope()


def erp_allowed(scope, code):
    return (
        scope is None
        or code in scope["allowed_erp_permissions"]
    )


def appliance_allowed(scope, permission_id):
    return (
        scope is None
        or permission_id in
        scope["allowed_appliance_permissions"]
    )


def warehouse_allowed(scope, warehouse_id):
    return (
        scope is None
        or warehouse_id in scope["allowed_warehouses"]
    )
