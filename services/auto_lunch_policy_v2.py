"""California meal allocation estimate in seconds."""

POLICY_VERSION = "WCCR_CA_AUTO_LUNCH_V2"

MEAL = 30 * 60
FIVE_HOURS = 5 * 3600
SIX_HOURS = 6 * 3600
TEN_HOURS = 10 * 3600
TWELVE_HOURS = 12 * 3600


def calculate_missing_lunch_seconds(
    worked_seconds,
    *,
    recorded_lunch_seconds=0,
    enabled=False,
    first_meal_waived=False,
    second_meal_waived=False,
):
    """Estimate missing meal allocation.

    worked_seconds excludes recorded unpaid meals.
    Waiver flags must be independently validated.
    This function does not verify actual meal usage.
    """

    for name, value in (
        ("worked_seconds", worked_seconds),
        ("recorded_lunch_seconds", recorded_lunch_seconds),
    ):
        if type(value) is not int or value < 0:
            raise ValueError("Invalid " + name)

    for name, value in (
        ("enabled", enabled),
        ("first_meal_waived", first_meal_waived),
        ("second_meal_waived", second_meal_waived),
    ):
        if type(value) is not bool:
            raise ValueError("Invalid " + name)

    if not enabled:
        return 0

    worked = worked_seconds
    recorded = recorded_lunch_seconds

    first_waiver_valid = (
        first_meal_waived
        and worked <= SIX_HOURS
        and recorded == 0
    )

    first_required = (
        MEAL
        if worked > FIVE_HOURS
        and not first_waiver_valid
        else 0
    )

    missing_first = max(
        0, first_required - recorded
    )

    after_first = max(
        0, worked - missing_first
    )

    second_required = (
        after_first > TEN_HOURS
    )

    second_waiver_valid = (
        second_meal_waived
        and after_first <= TWELVE_HOURS
        and not first_waiver_valid
        and first_required == MEAL
    )

    required = first_required

    if second_required and not second_waiver_valid:
        required += MEAL

    missing = max(0, required - recorded)

    return min(worked, missing)
