"""Conservative snapshot delegation scope."""

# Only independently verified role defaults belong here.
# Missing entries intentionally grant nothing.
CERTIFIED_ROLE_DEFAULTS = {
    "admin": frozenset((
        "erp.inventory.access",
    )),
    "superadmin": frozenset((
        "erp.inventory.access",
    )),
    "manager": frozenset(),
    "accounting": frozenset(),
    "technician": frozenset(),
    "delivery": frozenset(),
    "user": frozenset(),
    "viewer": frozenset(),
}

# Candidates require route-level certification.
CERTIFICATION_CANDIDATES = ('erp.alerts.access', 'erp.inventory.access', 'erp.inventory.import_parts', 'erp.inventory.model_research', 'erp.receiving.access', 'erp.reports.access', 'erp.reports.export', 'erp.reports.view_costs', 'erp.tools.access', 'erp.users.access', 'erp.work_orders.access')

PROTECTED_PREFIXES = (
    "erp.attendance.",
    "erp.payroll.",
    "erp.time_tracking.",
    "erp.employee_time.",
)

PROTECTED_CODES = frozenset((
    "erp.users.create",
    "erp.users.edit",
    "erp.users.delete",
    "erp.users.change_role",
    "erp.users.manage_access",
    "erp.accounting.manage",
    "erp.tools.manage",
))

ORDINARY_ROLES = frozenset((
    "admin",
    "manager",
    "accounting",
    "technician",
    "delivery",
    "user",
    "viewer",
))


def protected(code):
    return (
        code in PROTECTED_CODES
        or code.startswith(PROTECTED_PREFIXES)
    )


def calculate_scope(
    *,
    actor_role,
    target_role,
    actor_overrides,
    certified_defaults,
    known_codes,
):
    if actor_role not in ("admin", "superadmin"):
        raise PermissionError("Invalid delegating role")

    if target_role not in ORDINARY_ROLES:
        raise PermissionError("Protected target role")

    known = frozenset(known_codes)

    actor_defaults = frozenset(
        certified_defaults.get(actor_role, ())
    )

    target_defaults = frozenset(
        certified_defaults.get(target_role, ())
    )

    allowed = []

    for code in sorted(target_defaults & known):
        if protected(code):
            continue

        effect = actor_overrides.get(code)

        if effect == "DENY":
            continue

        if effect == "ALLOW":
            allowed.append(code)
            continue

        if effect is not None:
            continue

        if code in actor_defaults:
            allowed.append(code)

    return {
        "version": 1,
        "certified_operations": [],
        "scope_version": 1,
        "allowed_erp_permissions": allowed,
        "allowed_appliance_permissions": [],
        "allowed_warehouses": [],
        "default_warehouse_id": None,
    }


def build_policy(session, *, actor, target_role):
    from services.user_access_profile_v1 import (
        read_access_profile,
    )
    from services.user_delegation_policy_store_v1 import (
        validate_policy,
    )
    from services.erp_permission_registry import (
        ERP_PERMISSION_CODES,
    )
    from services.user_delegation_runtime_v1 import (
        current_scope,
    )

    profile = read_access_profile(session, actor.id)

    result = calculate_scope(
        actor_role=actor.role,
        target_role=target_role,
        actor_overrides=dict(profile.erp_overrides),
        certified_defaults=CERTIFIED_ROLE_DEFAULTS,
        known_codes=ERP_PERMISSION_CODES,
    )

    # A previously delegated actor cannot grant permissions
    # outside the actor's own saved ceiling.
    ceiling = current_scope(actor)

    if ceiling is not None:
        allowed = frozenset(
            ceiling["allowed_erp_permissions"]
        )

        result["allowed_erp_permissions"] = [
            code
            for code in result["allowed_erp_permissions"]
            if code in allowed
        ]

    return validate_policy(result)
