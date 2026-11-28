"""Read-only presentation service for role assignment history."""

# WCCR_ROLE_ASSIGNMENT_AUDIT_PRESENTATION_V1

import json
from datetime import datetime
from zoneinfo import ZoneInfo

from services.user_role_assignment_audit_v1 import (
    read_role_assignments,
)

PAGE_SIZE = 50

SOURCE_LABELS = {
    "manage_users": "Manage Users",
    "employee_settings": "Employee Settings",
    "create_user": "Create User",
}

REASON_LABELS = {
    "NON_DELEGABLE":
        "Protected administrative permission",

    "ACTOR_CEILING":
        "Outside assigning administrator's permissions",

    "NOT_ROLE_DEFAULT":
        "Not included in standard role permissions",
}

def parse_filters(scope=None, before_id=None):
    if scope is None:
        scope = "delegated"

    if scope not in {"delegated", "all"}:
        raise ValueError("Invalid audit scope")

    cursor = None

    if before_id is not None:
        if (
            not isinstance(before_id, str)
            or not before_id.isascii()
            or not before_id.isdecimal()
            or len(before_id) > 19
        ):
            raise ValueError("Invalid audit cursor")

        cursor = int(before_id)

        if not 1 <= cursor <= 9223372036854775807:
            raise ValueError("Invalid audit cursor")

    return scope, cursor

def format_pacific(value):
    if not isinstance(value, str):
        raise ValueError("Invalid audit timestamp")

    stamp = datetime.fromisoformat(value)

    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("Audit timestamp has no timezone")

    return stamp.astimezone(
        ZoneInfo("America/Los_Angeles")
    ).strftime("%m/%d/%Y %I:%M:%S %p %Z")

def format_permission(code):
    if not isinstance(code, str) or not code:
        raise ValueError("Invalid permission code")

    parts = code.split(".")

    if parts[0] == "erp":
        parts = parts[1:]

    return " / ".join(
        part.replace("_", " ").title()
        for part in parts
    )

def format_profile(value):
    if value is None:
        return "New employee - no previous access profile"

    data = json.loads(value)

    if not isinstance(data, dict):
        raise ValueError("Invalid audit access profile")

    required = {
        "role",
        "erp_overrides",
        "appliance_permissions",
        "warehouse_access",
    }

    if set(data) != required:
        raise ValueError("Invalid audit profile fields")

    if not isinstance(data["role"], str):
        raise ValueError("Invalid profile role")

    output = [
        "Role: " + data["role"].title(),
        "",
        "Individual ERP permissions:",
    ]

    overrides = data["erp_overrides"]

    if not isinstance(overrides, list):
        raise ValueError("Invalid ERP permissions")

    if not overrides:
        output.append("  None")

    for item in overrides:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or item[1] not in {"ALLOW", "DENY"}
        ):
            raise ValueError("Invalid ERP override")

        code, effect = item

        output.append(
            "  " + format_permission(code)
            + ": " + effect
        )

    output.extend([
        "",
        "Individual appliance permissions:",
    ])

    permissions = data["appliance_permissions"]

    if not isinstance(permissions, list):
        raise ValueError("Invalid appliance permissions")

    if not permissions:
        output.append("  None")

    for permission_id in permissions:
        if type(permission_id) is not int or permission_id < 1:
            raise ValueError("Invalid appliance permission ID")

        output.append(
            "  Permission ID: " + str(permission_id)
        )

    output.extend([
        "",
        "Individual warehouse access:",
    ])

    warehouses = data["warehouse_access"]

    if not isinstance(warehouses, list):
        raise ValueError("Invalid warehouse access")

    if not warehouses:
        output.append("  None")

    for item in warehouses:
        if not isinstance(item, list) or len(item) != 3:
            raise ValueError("Invalid warehouse entry")

        warehouse_id, is_default, is_active = item

        if (
            type(warehouse_id) is not int
            or warehouse_id < 1
            or type(is_default) is not bool
            or type(is_active) is not bool
        ):
            raise ValueError("Invalid warehouse access values")

        output.append(
            "  Warehouse ID: " + str(warehouse_id)
            + " | Default: "
            + ("Yes" if is_default else "No")
            + " | Active: "
            + ("Yes" if is_active else "No")
        )

    return "\n".join(output)

def format_restrictions(value):
    data = json.loads(value)

    if not isinstance(data, dict):
        raise ValueError("Invalid audit restrictions")

    output = []

    for code, reasons in sorted(data.items()):
        if not isinstance(reasons, (list, tuple)):
            raise ValueError("Invalid restriction reasons")

        labels = []

        for reason in reasons:
            if not isinstance(reason, str):
                raise ValueError("Invalid restriction reason")

            labels.append(
                REASON_LABELS.get(reason, reason)
            )

        output.append({
            "permission": format_permission(code),
            "reason": "; ".join(labels),
        })

    return output

def present_assignment(row):
    return {
        "id": row["id"],
        "created_at_display":
            format_pacific(row["created_at_utc"]),

        "actor_username": row["actor_username"],
        "actor_role": row["actor_role"],
        "target_username": row["target_username"],
        "old_role": row["old_role"],
        "new_role": row["new_role"],

        "source_display":
            SOURCE_LABELS.get(
                row["source"], row["source"]
            ),

        "restrictions":
            format_restrictions(
                row["restrictions_json"]
            ),

        "before_profile_display":
            format_profile(
                row["before_profile_json"]
            ),

        "after_profile_display":
            format_profile(
                row["after_profile_json"]
            ),
    }

def load_audit_page(
    session,
    *,
    actor,
    scope=None,
    before_id=None,
):
    scope, cursor = parse_filters(
        scope, before_id
    )

    # The underlying audit service verifies both
    # the authenticated actor and current DB role.
    records = read_role_assignments(
        session,
        actor=actor,
        delegated_only=(scope == "delegated"),
        limit=PAGE_SIZE + 1,
        before_id=cursor,
    )

    has_more = len(records) > PAGE_SIZE
    visible = records[:PAGE_SIZE]

    return {
        "rows": tuple(
            present_assignment(row)
            for row in visible
        ),

        "delegated_only": scope == "delegated",
        "scope": scope,

        "next_before_id":
            visible[-1]["id"]
            if has_more and visible
            else None,
    }
