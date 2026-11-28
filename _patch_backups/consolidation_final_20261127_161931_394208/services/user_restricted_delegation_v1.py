"""Restricted delegation policy.

Pure permission calculation.
No database writes, ORM changes or HTTP integration.
"""

# WCCR_RESTRICTED_DELEGATION_V1

from services.erp_permission_registry import ERP_PERMISSION_CODES

ROLES = frozenset({
    "superadmin",
    "admin",
    "manager",
    "accounting",
    "technician",
    "delivery",
    "user",
    "viewer",
})

PROTECTED_PREFIXES = (
    "erp.attendance.",
    "erp.payroll.",
    "erp.time_tracking.",
    "erp.employee_time.",
)

PROTECTED_CODES = frozenset({
    "erp.users.create",
    "erp.users.edit",
    "erp.users.delete",
    "erp.users.change_role",
    "erp.users.manage_access",
    "erp.accounting.manage",
    "erp.tools.manage",
})

def is_protected_permission(code):
    if code not in ERP_PERMISSION_CODES:
        raise ValueError("Unknown permission: " + str(code))

    return (
        code in PROTECTED_CODES
        or code.startswith(PROTECTED_PREFIXES)
    )

def validate_permission_map(values):
    if not isinstance(values, dict):
        raise ValueError("Permission map required")

    if set(values) != set(ERP_PERMISSION_CODES):
        raise ValueError("Incomplete or unknown permissions")

    if any(type(value) is not bool for value in values.values()):
        raise ValueError("Permission values must be boolean")

def resolve_permission(
    actor_allowed,
    role_default,
    protected,
):
    if any(
        type(value) is not bool
        for value in (
            actor_allowed,
            role_default,
            protected,
        )
    ):
        raise ValueError("Boolean permission values required")

    return (
        actor_allowed
        and role_default
        and not protected
    )

def build_delegation_plan(
    *,
    actor_role,
    target_role,
    actor_permissions,
    role_defaults,
):
    if actor_role not in {"admin", "superadmin"}:
        raise PermissionError("Role delegation not permitted")

    if target_role not in ROLES:
        raise ValueError("Invalid target role")

    if actor_role == "admin" and target_role == "superadmin":
        raise PermissionError("Cannot assign Superadmin")

    validate_permission_map(actor_permissions)
    validate_permission_map(role_defaults)

    effective = {}
    overrides = {}
    restricted = {}

    for code in sorted(ERP_PERMISSION_CODES):
        default = role_defaults[code]

        if actor_role == "superadmin":
            allowed = default

        else:
            protected = is_protected_permission(code)

            allowed = resolve_permission(
                actor_permissions[code],
                default,
                protected,
            )

            reasons = []

            if protected:
                reasons.append("NON_DELEGABLE")

            if default and not actor_permissions[code]:
                reasons.append("ACTOR_CEILING")

            if actor_permissions[code] and not default:
                reasons.append("NOT_ROLE_DEFAULT")

            if reasons:
                restricted[code] = tuple(reasons)

            # Explicit DENY is required for protected rights
            # and rights outside the assigning Admin ceiling.
            if protected or not actor_permissions[code]:
                overrides[code] = "DENY"

            # Never generate an additional ALLOW grant.

        effective[code] = allowed

    return {
        "actor_role": actor_role,
        "target_role": target_role,
        "effective_permissions": effective,
        "required_overrides": overrides,
        "restrictions": restricted,
        "runtime_certified": False,
        "activation_allowed": False,
    }
