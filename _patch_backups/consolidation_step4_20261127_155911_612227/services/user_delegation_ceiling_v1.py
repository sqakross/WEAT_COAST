
"""Conservative WCCR delegation ceiling.

Internal validation only.
Does not replace actor authorization, transaction
locking, target protection or role assignment audit.
"""

# WCCR_USER_DELEGATION_CEILING_V1

from services.user_access_profile_v1 import AccessProfile
from services.user_role_policy_v1 import VALID_ROLES
from services.erp_permission_registry import ERP_PERMISSION_CODES
from services.erp_access_service import ErpAccessService


class DelegationCeilingError(PermissionError):
    pass


def validate_profile(profile):
    if not isinstance(profile, AccessProfile):
        raise TypeError("Invalid access profile")

    if profile.role not in VALID_ROLES:
        raise DelegationCeilingError("Unknown role")

    seen = set()

    for code, effect in profile.erp_overrides:

        if code not in ERP_PERMISSION_CODES:
            raise DelegationCeilingError(
                "Unknown ERP permission: " + code
            )

        if code in seen:
            raise DelegationCeilingError(
                "Duplicate ERP permission"
            )

        if effect not in {"ALLOW", "DENY"}:
            raise DelegationCeilingError(
                "Invalid ERP permission effect"
            )

        seen.add(code)

    permissions = profile.appliance_permissions

    if len(permissions) != len(set(permissions)):
        raise DelegationCeilingError(
            "Duplicate appliance permission"
        )

    if any(
        type(pid) is not int or pid < 1
        for pid in permissions
    ):
        raise DelegationCeilingError(
            "Invalid appliance permission ID"
        )

    warehouses = set()
    active_defaults = 0

    for wid, default, active in profile.warehouse_access:

        if type(wid) is not int or wid < 1:
            raise DelegationCeilingError(
                "Invalid warehouse ID"
            )

        if wid in warehouses:
            raise DelegationCeilingError(
                "Duplicate warehouse access"
            )

        if type(default) is not bool:
            raise DelegationCeilingError(
                "Invalid default warehouse flag"
            )

        if type(active) is not bool:
            raise DelegationCeilingError(
                "Invalid active warehouse flag"
            )

        if default and active:
            active_defaults += 1

        warehouses.add(wid)

    if active_defaults > 1:
        raise DelegationCeilingError(
            "Multiple active default warehouses"
        )

    return True


def resolve_erp_permission(
    profile,
    code,
    *,
    default_allowed,
):
    if code not in ERP_PERMISSION_CODES:
        raise DelegationCeilingError(
            "Unknown ERP permission"
        )

    if type(default_allowed) is not bool:
        raise TypeError(
            "Explicit boolean default required"
        )

    if profile.role == "superadmin":
        return True

    effect = dict(profile.erp_overrides).get(code)

    if ErpAccessService.is_time_payroll_right(code):
        return effect == "ALLOW"

    if effect == "DENY":
        return False

    if effect == "ALLOW":
        return True

    if effect is not None:
        raise DelegationCeilingError(
            "Invalid permission effect"
        )

    return default_allowed


def erp_permission_excess(actor, candidate):
    """Conservative ERP-only comparison.

    Compare both possible legacy defaults.
    This does not prove cross-role equivalence
    or authorize an assignment.
    """

    validate_profile(actor)
    validate_profile(candidate)

    excess = []

    for code in sorted(ERP_PERMISSION_CODES):

        for actor_default, target_default in (
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ):

            if (
                actor.role == candidate.role
                and actor_default != target_default
            ):
                continue

            actor_allowed = resolve_erp_permission(
                actor,
                code,
                default_allowed=actor_default,
            )

            target_allowed = resolve_erp_permission(
                candidate,
                code,
                default_allowed=target_default,
            )

            if target_allowed and not actor_allowed:

                excess.append((
                    code,
                    actor_default,
                    target_default,
                ))

    return tuple(excess)


def validate_delegated_profile(
    *,
    actor,
    target_before,
    target_after,
):
    validate_profile(actor)
    validate_profile(target_before)
    validate_profile(target_after)

    if actor.role == "superadmin":
        return True

    if actor.role != "admin":
        raise DelegationCeilingError(
            "Admin delegation required"
        )

    if (
        target_before.role == "superadmin"
        or target_after.role == "superadmin"
    ):
        raise DelegationCeilingError(
            "Superadmin assignment prohibited"
        )

    if target_before.role == target_after.role:

        if target_before != target_after:
            raise DelegationCeilingError(
                "Same-role access changes prohibited"
            )

        return True

    if target_after.role == "admin":

        if target_after != actor:
            raise DelegationCeilingError(
                "New Admin must inherit the exact "
                "assigning Admin profile"
            )

        if erp_permission_excess(actor, target_after):
            raise DelegationCeilingError(
                "ERP permission ceiling exceeded"
            )

        return True

    if (
        target_after.erp_overrides
        or target_after.appliance_permissions
        or target_after.warehouse_access
    ):
        raise DelegationCeilingError(
            "Previous individual access remains"
        )

    raise DelegationCeilingError(
        "Cross-role default authorization "
        "has not been certified"
    )
