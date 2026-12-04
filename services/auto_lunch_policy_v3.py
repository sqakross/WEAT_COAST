from dataclasses import dataclass

POLICY_VERSION = "WCCR_CONFIGURABLE_AUTO_LUNCH_V3"

@dataclass(frozen=True)
class AutoLunchPolicy:
    first_after_minutes: int = 300
    first_lunch_minutes: int = 30
    second_after_minutes: int = 630
    total_second_lunch_minutes: int = 60

    def __post_init__(self):
        limits = {
            "first_after_minutes": (1, 1439),
            "first_lunch_minutes": (1, 120),
            "second_after_minutes": (2, 1440),
            "total_second_lunch_minutes": (1, 240),
        }

        for name, bounds in limits.items():
            value = getattr(self, name)
            if type(value) is not int:
                raise ValueError("Invalid integer: " + name)
            if not bounds[0] <= value <= bounds[1]:
                raise ValueError("Invalid range: " + name)

        if self.second_after_minutes <= self.first_after_minutes:
            raise ValueError("Second threshold must exceed first")

        if self.total_second_lunch_minutes < self.first_lunch_minutes:
            raise ValueError("Second total cannot be smaller")

        if self.first_lunch_minutes > self.first_after_minutes:
            raise ValueError("First lunch exceeds threshold")

        if self.total_second_lunch_minutes > self.second_after_minutes:
            raise ValueError("Second lunch exceeds threshold")


DEFAULT_POLICY = AutoLunchPolicy()


def calculate_lunch_estimate(
    *,
    worked_seconds,
    recorded_lunch_seconds=0,
    enabled=True,
    policy=DEFAULT_POLICY,
):
    if not isinstance(policy, AutoLunchPolicy):
        raise ValueError("Invalid policy")

    if type(enabled) is not bool:
        raise ValueError("Invalid enabled flag")

    for name, value in (
        ("worked_seconds", worked_seconds),
        ("recorded_lunch_seconds", recorded_lunch_seconds),
    ):
        if type(value) is not int or value < 0:
            raise ValueError("Invalid " + name)

    gross = worked_seconds + recorded_lunch_seconds
    target = 0

    if enabled:
        if gross > policy.second_after_minutes * 60:
            target = policy.total_second_lunch_minutes * 60
        elif gross > policy.first_after_minutes * 60:
            target = policy.first_lunch_minutes * 60

    missing = min(
        worked_seconds,
        max(0, target - recorded_lunch_seconds),
    )

    return {
        "policy_version": POLICY_VERSION,
        "gross_seconds": gross,
        "recorded_worked_seconds": worked_seconds,
        "recorded_lunch_seconds": recorded_lunch_seconds,
        "target_lunch_seconds": target,
        "proposed_lunch_seconds": missing,
        "estimated_total_lunch_seconds":
            recorded_lunch_seconds + missing,
        "estimated_worked_seconds":
            worked_seconds - missing,
        "verified_meal": False,
        "calculation_only": True,
        "payroll_approved": False,
    }
