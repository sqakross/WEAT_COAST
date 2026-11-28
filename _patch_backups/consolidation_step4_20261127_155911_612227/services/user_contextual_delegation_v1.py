# WCCR_FINAL_CONTEXTUAL_PRIMARY_BOUNDARY
# WCCR_CONTEXTUAL_DELEGATION_RESOLVER_V1

from services.erp_permission_registry import (
    ERP_PERMISSION_CODES,
)

from services.user_restricted_delegation_v1 import (
    is_protected_permission,
)

EFFECTS = frozenset({
    None,
    "ALLOW",
    "DENY",
})

VALID_ROLES = frozenset({
    "superadmin",
    "admin",
    "manager",
    "accounting",
    "technician",
    "delivery",
    "user",
    "viewer",
})


def resolve_existing_permission(
    *,
    permission_code,
    role,
    override,
    default_allowed,
    primary_superadmin=False,
):
    if permission_code not in ERP_PERMISSION_CODES:
        raise ValueError("Unknown ERP permission")

    if role not in VALID_ROLES:
        raise ValueError("Unknown role")

    if override not in EFFECTS:
        raise ValueError("Invalid override")

    if type(default_allowed) is not bool:
        raise ValueError("Invalid default")

    if type(primary_superadmin) is not bool:
        raise ValueError("Invalid Primary status")

    if primary_superadmin:
        if role != "superadmin":
            raise ValueError("Invalid Primary role")
        return True

    if override == "DENY":
        return False

    if override == "ALLOW":
        return True

    if permission_code.startswith((
        "erp.attendance.",
        "erp.payroll.",
        "erp.employee_time.",
        "erp.time_tracking.",
    )):
        return False

    return default_allowed


def resolve_delegated_permission(
    *,
    permission_code,
    actor_role,
    target_role,
    actor_override,
    actor_default,
    target_default,
    actor_route_allowed,
    target_route_allowed,
    context_certified,
    actor_is_primary=False,
):
    if actor_role not in {"admin", "superadmin"}:
        raise PermissionError("Invalid assigning role")

    if target_role not in VALID_ROLES:
        raise ValueError("Invalid target role")

    if type(actor_is_primary) is not bool:
        raise ValueError("Invalid Primary status")

    if actor_is_primary and actor_role != "superadmin":
        raise PermissionError("Invalid Primary role")

    if (
        not actor_is_primary
        and target_role == "superadmin"
    ):
        raise PermissionError(
            "Only Primary can assign Superadmin"
        )

    for value in (
        actor_default,
        target_default,
        actor_route_allowed,
        target_route_allowed,
        context_certified,
    ):
        if type(value) is not bool:
            raise ValueError("Invalid authorization context")

    actor_allowed = resolve_existing_permission(
        permission_code=permission_code,
        role=actor_role,
        override=actor_override,
        default_allowed=actor_default,
        primary_superadmin=actor_is_primary,
    )

    target_standard = resolve_existing_permission(
        permission_code=permission_code,
        role=target_role,
        override=None,
        default_allowed=target_default,
    )

    reasons = []

    if not context_certified:
        reasons.append("UNCERTIFIED_CONTEXT")

    if not target_standard:
        reasons.append("NOT_ROLE_DEFAULT")

    if not target_route_allowed:
        reasons.append("TARGET_ROUTE_DENIED")

    if not actor_is_primary:

        if is_protected_permission(permission_code):
            reasons.append("NON_DELEGABLE")

        if not actor_allowed:
            reasons.append("ACTOR_CEILING")

        if not actor_route_allowed:
            reasons.append("ACTOR_ROUTE_DENIED")

    return {
        "allowed": not reasons,
        "reasons": tuple(reasons),
        "actor_allowed": actor_allowed,
        "target_standard": target_standard,
        "context_certified": context_certified,
    }


def resolve_direct_operation(
    *,
    actor_role,
    target_role,
    actor_route_allowed,
    target_route_allowed,
    protected_operation,
    context_certified,
    actor_is_primary=False,
):
    if actor_role not in {"admin", "superadmin"}:
        raise PermissionError("Invalid assigning role")

    if target_role not in VALID_ROLES:
        raise ValueError("Invalid target role")

    if type(actor_is_primary) is not bool:
        raise ValueError("Invalid Primary status")

    if actor_is_primary and actor_role != "superadmin":
        raise PermissionError("Invalid Primary role")

    if (
        not actor_is_primary
        and target_role == "superadmin"
    ):
        raise PermissionError(
            "Only Primary can assign Superadmin"
        )

    for value in (
        actor_route_allowed,
        target_route_allowed,
        protected_operation,
        context_certified,
    ):
        if type(value) is not bool:
            raise ValueError("Invalid operation context")

    if not context_certified:
        return False

    if not target_route_allowed:
        return False

    if actor_is_primary:
        return True

    return (
        actor_route_allowed
        and not protected_operation
    )
