"""Restricted delegation with explicit denial of all excluded rights."""

# WCCR_RESTRICTED_DELEGATION_V2

from services.user_restricted_delegation_v1 import (
    build_delegation_plan as build_v1,
    validate_permission_map,
    is_protected_permission,
)

def build_delegation_plan(
    *,
    actor_role,
    target_role,
    actor_permissions,
    role_defaults,
):
    validate_permission_map(actor_permissions)
    validate_permission_map(role_defaults)

    previous = build_v1(
        actor_role=actor_role,
        target_role=target_role,
        actor_permissions=actor_permissions,
        role_defaults=role_defaults,
    )

    effective = {}
    overrides = {}
    restrictions = {}

    for code in sorted(role_defaults):
        standard = role_defaults[code]
        actor_allowed = actor_permissions[code]

        if actor_role == "superadmin":
            effective[code] = standard
            continue

        reasons = []

        if is_protected_permission(code):
            reasons.append("NON_DELEGABLE")

        if not actor_allowed:
            reasons.append("ACTOR_CEILING")

        if not standard:
            reasons.append("NOT_ROLE_DEFAULT")

        allowed = not reasons
        effective[code] = allowed

        if not allowed:
            overrides[code] = "DENY"
            restrictions[code] = reasons

    result = dict(previous)

    result.update({
        "effective_permissions": effective,
        "required_overrides": overrides,
        "restrictions": restrictions,
        "runtime_certified": False,
        "activation_allowed": False,
    })

    return result
