from datetime import date
import re

from services.auto_lunch_policy_v3 import AutoLunchPolicy

MAX_PERIOD_DAYS = 93

POLICY_FIELDS = (
    "first_after_minutes",
    "first_lunch_minutes",
    "second_after_minutes",
    "total_second_lunch_minutes",
)


def single(form, name):
    values = form.getlist(name)

    if len(values) != 1:
        raise ValueError("Invalid field: " + name)

    value = values[0]

    if not isinstance(value, str):
        raise ValueError("Invalid field type: " + name)

    return value


def integer(value, name):
    if (
        not isinstance(value, str)
        or len(value) > 18
        or re.fullmatch(r"[0-9]+", value) is None
    ):
        raise ValueError("Invalid integer: " + name)

    result = int(value)

    if result <= 0:
        raise ValueError("Invalid positive integer: " + name)

    return result


def parse_date(value):
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is None:
        raise ValueError("Invalid date format")

    return date.fromisoformat(value)


def parse_policy_request(
    form,
    *,
    today,
    eligible_employee_ids,
    verified_authorized,
    verified_csrf,
):
    if verified_authorized is not True:
        raise PermissionError("Policy management denied")

    if verified_csrf is not True:
        raise PermissionError("Invalid CSRF token")

    if type(today) is not date:
        raise ValueError("Invalid server date")

    eligible = set(eligible_employee_ids)

    if any(type(item) is not int or item <= 0 for item in eligible):
        raise ValueError("Invalid eligible employee registry")

    allowed_fields = set(POLICY_FIELDS) | {
        "csrf_token",
        "expected_version_id",
        "apply_mode",
        "first",
        "last",
        "employee_scope",
        "employee_ids",
        "reason",
    }

    if set(form.keys()) - allowed_fields:
        raise ValueError("Unexpected form fields")

    single(form, "csrf_token")

    version = integer(
        single(form, "expected_version_id"),
        "expected_version_id"
    )

    policy = AutoLunchPolicy(**{
        name: integer(single(form, name), name)
        for name in POLICY_FIELDS
    })

    reason = single(form, "reason").strip()

    if not reason or len(reason) > 1000:
        raise ValueError("Invalid change reason")

    mode = single(form, "apply_mode")

    result = {
        "expected_version_id": version,
        "policy": policy,
        "reason": reason,
        "apply_mode": mode,
        "first": None,
        "last": None,
        "employee_scope": None,
        "employee_ids": (),
        "calculation_only": True,
        "payroll_approved": False,
    }

    if mode == "future":
        if any(
            form.getlist(name)
            for name in (
                "first",
                "last",
                "employee_scope",
                "employee_ids",
            )
        ):
            raise ValueError("Unexpected historical parameters")

        return result

    if mode != "period":
        raise ValueError("Invalid application mode")

    first = parse_date(single(form, "first"))
    last = parse_date(single(form, "last"))

    if first > last:
        raise ValueError("Invalid period order")

    if last >= today:
        raise ValueError("Only completed historical days allowed")

    if (last - first).days + 1 > MAX_PERIOD_DAYS:
        raise ValueError("Historical period too long")

    scope = single(form, "employee_scope")
    raw_ids = form.getlist("employee_ids")

    if scope == "all":
        if raw_ids:
            raise ValueError("Unexpected selected employees")

        selected = eligible

    elif scope == "selected":
        if not raw_ids:
            raise ValueError("Select at least one employee")

        ids = [
            integer(value, "employee_id")
            for value in raw_ids
        ]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate employee selection")

        selected = set(ids)

        if not selected.issubset(eligible):
            raise PermissionError("Ineligible employee selected")

    else:
        raise ValueError("Invalid employee scope")

    if not selected:
        raise ValueError("No eligible employees")

    result.update({
        "first": first,
        "last": last,
        "employee_scope": scope,
        "employee_ids": tuple(sorted(selected)),
    })

    return result
