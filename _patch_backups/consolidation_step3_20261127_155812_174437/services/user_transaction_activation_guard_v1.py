"""WCCR transaction activation consistency guard."""

ATOMIC_INTEGRATION_CERTIFIED = False


def validate_activation_state(
    *,
    runtime_enabled,
    writer_enabled,
    integration_certified,
):
    values = (
        runtime_enabled,
        writer_enabled,
        integration_certified,
    )

    if any(type(value) is not bool for value in values):
        raise RuntimeError("Invalid delegation activation state")

    if not runtime_enabled and not writer_enabled:
        return False

    if not (
        runtime_enabled
        and writer_enabled
        and integration_certified
    ):
        raise RuntimeError(
            "Inconsistent WCCR delegation activation"
        )

    return True


def restricted_delegation_enabled():
    from services.user_delegation_runtime_v1 import (
        RUNTIME_ENABLED,
    )
    from services.user_restricted_policy_writer_v1 import (
        ACTIVATION_ENABLED,
    )

    return validate_activation_state(
        runtime_enabled=RUNTIME_ENABLED,
        writer_enabled=ACTIVATION_ENABLED,
        integration_certified=ATOMIC_INTEGRATION_CERTIFIED,
    )
