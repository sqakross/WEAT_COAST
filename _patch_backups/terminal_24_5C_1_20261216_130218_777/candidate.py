"""WCCR Terminal Permission Registry V1.

Staged definitions only.
Does not modify the active ERP permission registry.
Does not grant access or activate routes.
"""

PREFIX = "erp.attendance.terminal."

PERMISSION_GROUP = {
    "key": "fingerprint_terminal",
    "label": "Fingerprint Terminal",
    "description": (
        "Shared employee fingerprint attendance terminal."
    ),
    "permissions": [
        {
            "code": PREFIX + "manage",
            "name": "Manage Terminals",
            "description": (
                "Register, enable and disable attendance terminals."
            ),
        },
        {
            "code": PREFIX + "manage_employees",
            "name": "Manage Employee Terminal Access",
            "description": (
                "Configure employee terminal access and "
                "enrollment eligibility."
            ),
        },
        {
            "code": PREFIX + "enroll",
            "name": "Enroll Fingerprints",
            "description": (
                "Register fingerprints for authorized ERP employees."
            ),
        },
        {
            "code": PREFIX + "replace",
            "name": "Replace Fingerprints",
            "description": (
                "Authorize replacement of revoked fingerprints."
            ),
        },
        {
            "code": PREFIX + "recover",
            "name": "Recover Enrollment",
            "description": (
                "Recover interrupted fingerprint enrollment."
            ),
        },
        {
            "code": PREFIX + "revoke",
            "name": "Revoke Fingerprints",
            "description": (
                "Revoke existing fingerprint bindings."
            ),
        },
        {
            "code": PREFIX + "manage_photos",
            "name": "Manage Employee Photos",
            "description": (
                "Upload, replace and remove employee profile photos."
            ),
        },
    ],
}

PERMISSION_CODES = frozenset(
    item["code"]
    for item in PERMISSION_GROUP["permissions"]
)

ACTION_REQUIREMENTS = {
    "terminal_register": (PREFIX + "manage",),
    "terminal_manage": (PREFIX + "manage",),

    "terminal_employee_manage": (
        PREFIX + "manage_employees",
    ),

    "terminal_employee_view": (
        PREFIX + "manage_employees",
    ),

    "terminal_enrollment_list": (
        PREFIX + "enroll",
    ),

    "enroll": (
        PREFIX + "enroll",
    ),

    "replace": (
        PREFIX + "enroll",
        PREFIX + "replace",
    ),

    "recover": (
        PREFIX + "enroll",
        PREFIX + "recover",
    ),

    "revoke": (
        PREFIX + "revoke",
    ),

    "manage_photos": (
        PREFIX + "manage_photos",
    ),
}


def required_permissions(action):
    if not isinstance(action, str):
        return None

    return ACTION_REQUIREMENTS.get(action)


# WCCR_SCANNER_MAINTENANCE_PERMISSIONS_V1

PERMISSION_GROUP["permissions"].extend([
    {
        "code": PREFIX + "delete_fingerprint",
        "name": "Delete Stored Fingerprint",
        "description": (
            "Authorize removal of a stored fingerprint "
            "without an active employee binding."
        ),
    },
    {
        "code": PREFIX + "clear_scanner",
        "name": "Clear Scanner Memory",
        "description": (
            "Authorize full scanner cleanup when "
            "no active employee fingerprints exist."
        ),
    },
])

PERMISSION_CODES = frozenset(
    item["code"]
    for item in PERMISSION_GROUP["permissions"]
)

ACTION_REQUIREMENTS.update({
    "maintenance_delete_one": (
        PREFIX + "delete_fingerprint",
    ),
    "maintenance_delete_all": (
        PREFIX + "clear_scanner",
    ),
})


# WCCR_TERMINAL_ADMIN_PERMISSION_V1

TERMINAL_ADMIN_ACCESS = PREFIX + "admin_access"

PERMISSION_GROUP["permissions"].append({
    "code": TERMINAL_ADMIN_ACCESS,
    "name": "Access Terminal Administration",
    "description": (
        "Allow authenticated employee access to the "
        "fingerprint terminal administration menu. "
        "Individual fingerprint operations require "
        "their existing ERP permissions."
    ),
})

PERMISSION_CODES = frozenset(
    item["code"]
    for item in PERMISSION_GROUP["permissions"]
)

# Menu access does not grant enrollment,
# replacement, deletion or scanner maintenance.

# END WCCR_TERMINAL_ADMIN_PERMISSION_V1


# WCCR_TERMINAL_ADMIN_ACTION_V1

ACTION_REQUIREMENTS["terminal_admin_access"] = (
    TERMINAL_ADMIN_ACCESS,
)

# END WCCR_TERMINAL_ADMIN_ACTION_V1
