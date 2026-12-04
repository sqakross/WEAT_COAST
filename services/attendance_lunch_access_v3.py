
"""Central authorization for Auto Lunch V3."""

from services.erp_access_service import ErpAccessService

MANAGE_POLICY = (
    "erp.time_tracking.manage_auto_lunch_policy"
)

RECALCULATE = (
    "erp.time_tracking.recalculate_auto_lunch"
)

MANAGE_PERIODS = (
    "erp.time_tracking.manage_payroll_periods"
)

PERMISSIONS = frozenset({
    MANAGE_POLICY,
    RECALCULATE,
    MANAGE_PERIODS,
})


def active_actor(actor):
    return bool(
        actor is not None
        and getattr(actor, "is_authenticated", False)
        and getattr(actor, "is_active", False)
        and type(getattr(actor, "id", None)) is int
        and actor.id > 0
    )


def has_permission(actor, permission):
    if permission not in PERMISSIONS:
        return False

    if not active_actor(actor):
        return False

    role = str(
        getattr(actor, "role", "") or ""
    ).strip().lower()

    # Preserve existing ERP Superadmin operational access.
    if role == "superadmin":
        return True

    return (
        ErpAccessService.get_override(
            actor, permission
        ) == ErpAccessService.EFFECT_ALLOW
    )


def can_manage_policy(actor):
    return has_permission(actor, MANAGE_POLICY)


def can_recalculate(actor):
    return has_permission(actor, RECALCULATE)


def can_manage_periods(actor):
    return has_permission(actor, MANAGE_PERIODS)


def can_view_settings(actor):
    return (
        can_manage_policy(actor)
        or can_recalculate(actor)
    )


def can_apply(actor, *, policy_changed):
    if type(policy_changed) is not bool:
        return False

    return (
        can_recalculate(actor)
        and (
            not policy_changed
            or can_manage_policy(actor)
        )
    )


def can_delegate(actor, permission):
    if permission not in PERMISSIONS:
        return False

    if not active_actor(actor):
        return False

    from services.primary_superadmin_v1 import is_primary_superadmin

    return bool(is_primary_superadmin(actor))
