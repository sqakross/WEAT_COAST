"""Resource access intersection for restricted role assignments."""

# WCCR_RESOURCE_DELEGATION_CEILING_V1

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

def validate_ids(values):
    if not isinstance(
        values, (set, frozenset, tuple, list)
    ):
        raise ValueError("Invalid resource collection")

    for value in values:
        if type(value) is not int or value < 1:
            raise ValueError("Invalid resource ID")

    return frozenset(values)

def resolve_scope(
    *,
    actor_scope,
    role_scope,
    active_scope,
    protected_scope=(),
    unrestricted=False,
):
    if type(unrestricted) is not bool:
        raise ValueError("Invalid unrestricted flag")

    actor = validate_ids(actor_scope)
    standard = validate_ids(role_scope)
    active = validate_ids(active_scope)
    protected = validate_ids(protected_scope)

    if not actor <= active:
        raise ValueError("Actor scope contains inactive resources")

    if not standard <= active:
        raise ValueError("Role scope contains inactive resources")

    if not protected <= active:
        raise ValueError("Unknown protected resource")

    if unrestricted:
        allowed = standard
    else:
        allowed = (
            standard & actor
        ) - protected

    denied = active - allowed

    restrictions = {}

    if not unrestricted:
        for resource_id in sorted(denied):
            reasons = []

            if resource_id not in standard:
                reasons.append("NOT_ROLE_DEFAULT")

            if resource_id not in actor:
                reasons.append("ACTOR_CEILING")

            if resource_id in protected:
                reasons.append("NON_DELEGABLE")

            restrictions[resource_id] = tuple(reasons)

    return {
        "allowed_ids": tuple(sorted(allowed)),
        "denied_ids": tuple(sorted(denied)),
        "restrictions": restrictions,
    }

def build_resource_plan(
    *,
    actor_role,
    target_role,
    actor_warehouses,
    role_warehouses,
    active_warehouses,
    actor_appliance_permissions,
    role_appliance_permissions,
    active_appliance_permissions,
    protected_appliance_permissions,
    role_default_warehouse=None,
    actor_is_primary=False,
):
    # WCCR_FINAL_EXPLICIT_PRIMARY_DELEGATION
    if type(actor_is_primary) is not bool:
        raise ValueError('Invalid Primary flag')

    if actor_is_primary and actor_role != 'superadmin':
        raise PermissionError('Invalid Primary actor')

    if actor_role not in {"admin", "superadmin"}:
        raise PermissionError(
            "Unauthorized assigning role"
        )

    if target_role not in ROLES:
        raise ValueError("Invalid target role")

    if (
        not actor_is_primary
        and target_role == "superadmin"
    ):
        raise PermissionError(
            "Cannot assign Superadmin"
        )

    unrestricted = actor_is_primary

    warehouses = resolve_scope(
        actor_scope=actor_warehouses,
        role_scope=role_warehouses,
        active_scope=active_warehouses,
        unrestricted=unrestricted,
    )

    appliance = resolve_scope(
        actor_scope=actor_appliance_permissions,
        role_scope=role_appliance_permissions,
        active_scope=active_appliance_permissions,
        protected_scope=protected_appliance_permissions,
        unrestricted=unrestricted,
    )

    allowed = warehouses["allowed_ids"]

    if role_default_warehouse is not None:
        if (
            type(role_default_warehouse) is not int
            or role_default_warehouse < 1
        ):
            raise ValueError("Invalid default warehouse")

        if role_default_warehouse not in validate_ids(
            role_warehouses
        ):
            raise ValueError(
                "Default warehouse outside role scope"
            )

    default_warehouse = (
        role_default_warehouse
        if role_default_warehouse in allowed
        else None
    )

    return {
        "warehouses": warehouses,
        "appliance_permissions": appliance,
        "default_warehouse_id": default_warehouse,
        "runtime_certified": False,
        "activation_allowed": False,
    }
