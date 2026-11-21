"""WCCR mobile enrollment authorization policy.

This module only evaluates authorization. It does not authenticate
sessions, verify CSRF, attest devices or perform database writes.
"""


class EnrollmentAccessDenied(PermissionError):
    pass


ALLOWED_ACTIONS = frozenset({
    "register",
    "revoke",
    "replace",
})


def require_enrollment_admin(actor, action):
    """Require superadmin or explicit ERP enrollment ALLOW."""
    if not isinstance(action, str) or action not in ALLOWED_ACTIONS:
        raise EnrollmentAccessDenied("Unsupported enrollment action")

    if actor is None:
        raise EnrollmentAccessDenied("Authentication required")

    try:
        authenticated = getattr(actor, "is_authenticated", False)
        role = getattr(actor, "role", None)
        actor_id = getattr(actor, "id", None)
    except Exception:
        raise EnrollmentAccessDenied("Invalid actor") from None

    if authenticated is not True:
        raise EnrollmentAccessDenied("Authentication required")

    if type(actor_id) is not int or actor_id <= 0:
        raise EnrollmentAccessDenied("Invalid actor ID")

    if not isinstance(role, str) or not role.strip():
        raise EnrollmentAccessDenied("Invalid actor role")

    if role.strip().lower() == "superadmin":
        return actor_id

    # WCCR MOBILE V34.6.14:
    # ERP Access is the sole authorization source for delegated
    # mobile device enrollment. Legacy Appliance grants do not apply.
    # DEFAULT and DENY must both fail closed.
    try:
        from services.erp_access_service import ErpAccessService

        allowed = ErpAccessService.get_override(
            actor,
            "erp.time_tracking.manage_device_enrollment",
        ) == ErpAccessService.EFFECT_ALLOW
    except Exception:
        raise EnrollmentAccessDenied(
            "Enrollment ERP permission check failed"
        ) from None

    if allowed is not True:
        raise EnrollmentAccessDenied(
            "Explicit ERP enrollment ALLOW required"
        )

    return actor_id


def require_distinct_target(actor_id, target_user_id):
    """Disallow implicit self-enrollment through admin operations."""
    if type(actor_id) is not int or actor_id <= 0:
        raise EnrollmentAccessDenied("Invalid actor ID")

    if type(target_user_id) is not int or target_user_id <= 0:
        raise EnrollmentAccessDenied("Invalid target employee")

    if actor_id == target_user_id:
        raise EnrollmentAccessDenied(
            "Self-enrollment requires separate approval workflow"
        )

    return target_user_id