from __future__ import annotations


"""
ERP permission registry.

This registry belongs to the EXISTING WCCR ERP.

It is intentionally separate from Appliance Inventory permissions.

Important:
    Defining a permission here DOES NOT enforce it automatically.

    Existing ERP role logic remains unchanged until a route is
    deliberately connected to ErpAccessService.
"""


ERP_PERMISSION_GROUPS = [

    # ========================================================
    # INVENTORY
    # ========================================================
    {
        "key": "inventory",
        "label": "Inventory",
        "description": "Parts inventory and stock operations.",
        "permissions": [
            {
                "code": "erp.inventory.access",
                "name": "Access Inventory",
                "description": "Open and use the Inventory module.",
            },
            # MODEL RESEARCH ACCESS V1 - REGISTRY START
            {
                "code": "erp.inventory.model_research",
                "name": "Access Model Research",
                "description": (
                    "Open and use Model Research. DENY hides the "
                    "navbar link and blocks direct route access."
                ),
            },
            # MODEL RESEARCH ACCESS V1 - REGISTRY END
            {
                "code": "erp.inventory.part_create",
                "name": "Create Parts",
                "description": "Create new inventory parts.",
            },
            {
                "code": "erp.inventory.part_edit",
                "name": "Edit Parts",
                "description": "Edit existing inventory parts.",
            },
            {
                "code": "erp.inventory.part_delete",
                "name": "Delete Parts",
                "description": "Delete parts where ERP rules permit.",
            },
            {
                "code": "erp.inventory.issue",
                "name": "Issue Parts",
                "description": "Issue parts from inventory.",
            },
            {
                # ERP ACCESS IMPORT PARTS STEP 1 - REGISTRY
                "code": "erp.inventory.import_parts",
                "name": "Import Parts",
                "description": (
                    "Open and use Import Parts. DENY hides the menu "
                    "and blocks direct access to the import route."
                ),
            },
        ],
    },

    # ========================================================
    # WORK ORDERS
    # ========================================================
    {
        "key": "work_orders",
        "label": "Work Orders",
        "description": "Work order operations.",
        "permissions": [
            {
                "code": "erp.work_orders.access",
                "name": "Access Work Orders",
                "description": "Open and use Work Orders.",
            },
            {
                "code": "erp.work_orders.create",
                "name": "Create Work Orders",
                "description": "Create new work orders.",
            },
            {
                "code": "erp.work_orders.edit",
                "name": "Edit Work Orders",
                "description": "Edit work orders.",
            },

            # WCCR_WO_NOTES_V1
            {
                "code": "erp.work_orders.edit_notes",
                "name": "Edit Work Order Notes",
                "description": "Edit notes directly on a Work Order.",
            },
            {
                "code": "erp.work_orders.cancel",
                "name": "Cancel Work Orders",
                "description": "Cancel jobs where ERP rules permit.",
            },
            {
                "code": "erp.work_orders.issue_parts",
                "name": "Issue Parts",
                "description": "Issue parts directly from a work order.",
            },
        ],
    },

    # ========================================================
    # RECEIVING
    # ========================================================
    {
        "key": "receiving",
        "label": "Receiving",
        "description": "Receiving and posted receiving administration.",
        "permissions": [
            {
                "code": "erp.receiving.access",
                "name": "Access Receiving",
                "description": "Open the Receiving module.",
            },
            {
                "code": "erp.receiving.create",
                "name": "Create Receiving",
                "description": "Create receiving batches.",
            },
            {
                "code": "erp.receiving.post",
                "name": "Post Receiving",
                "description": "Post receiving into inventory.",
            },
            {
                "code": "erp.receiving.unpost",
                "name": "Unpost Receiving",
                "description": "Unpost receiving where ERP rules permit.",
            },
            {
                "code": "erp.receiving.edit_posted",
                "name": "Edit Posted Receiving",
                "description": "Edit posted receiving where ERP rules permit.",
            },
        ],
    },

    # ========================================================
    # RETURNS
    # ========================================================
    {
        "key": "returns",
        "label": "Returns",
        "description": "Supplier return operations.",
        "permissions": [
            {
                "code": "erp.returns.access",
                "name": "Access Returns",
                "description": "Open the Returns module.",
            },
            {
                "code": "erp.returns.create",
                "name": "Create Returns",
                "description": "Create supplier returns.",
            },
            # ERP RETURNS STEP 1B-v4 - PERMISSIONS
            {
                "code": "erp.returns.edit",
                "name": "Edit Returns",
                "description": "Edit supplier return headers and item rows.",
            },
            {
                "code": "erp.returns.post",
                "name": "Post Returns",
                "description": "Post supplier returns and decrement inventory.",
            },
            {
                "code": "erp.returns.unpost",
                "name": "Unpost Returns",
                "description": "Unpost supplier returns and restore inventory.",
            },
            {
                "code": "erp.returns.delete",
                "name": "Delete Returns",
                "description": "Delete draft supplier return documents.",
            },
        ],
    },

    # ========================================================
    # REPORTS
    # ========================================================
    {
        "key": "reports",
        "label": "Reports",
        "description": "ERP reporting and exports.",
        "permissions": [
            {
                "code": "erp.reports.access",
                "name": "Access Reports",
                "description": "Open ERP reports.",
            },
            {
                "code": "erp.reports.export",
                "name": "Export Reports",
                "description": "Export ERP reports.",
            },
            {
                "code": "erp.reports.view_costs",
                "name": "View Costs",
                "description": "View cost information in reports.",
            },
        ],
    },

    # ========================================================
    # TOOLS / ASSETS
    # ========================================================
    {
        "key": "tools",
        "label": "Tools / Assets",
        "description": "Tools and asset management.",
        "permissions": [
            {
                "code": "erp.tools.access",
                "name": "Access Tools / Assets",
                "description": "Open Tools / Assets.",
            },
            {
                "code": "erp.tools.assign",
                "name": "Assign Tools",
                "description": "Assign tools and assets.",
            },
            {
                "code": "erp.tools.transfer",
                "name": "Transfer Tools",
                "description": "Transfer tools between holders.",
            },
            {
                "code": "erp.tools.manage",
                "name": "Manage Tools / Assets",
                "description": "Administrative tool operations.",
            },
        ],
    },

    # ========================================================
    # ALERTS
    # ========================================================
    {
        "key": "alerts",
        "label": "Alerts",
        "description": "Operational alerts.",
        "permissions": [
            {
                "code": "erp.alerts.access",
                "name": "Access Alerts",
                "description": "Open and use Alerts.",
            },
        ],
    },

    # ========================================================
    # ACCOUNTING
    # ========================================================
    {
        "key": "accounting",
        "label": "Accounting",
        "description": "Accounting module.",
        "permissions": [
            {
                "code": "erp.accounting.access",
                "name": "Access Accounting",
                "description": "Open Accounting.",
            },
            {
                "code": "erp.accounting.manage",
                "name": "Manage Accounting",
                "description": "Perform accounting administration.",
            },
        ],
    },

    # ========================================================
    # USERS / SECURITY
    # ========================================================
    {
        "key": "users",
        "label": "Users / Security",
        "description": "User and access administration.",
        "permissions": [
            {
                "code": "erp.users.access",
                "name": "Access Manage Users",
                "description": "Open Manage Users.",
            },
            {
                "code": "erp.users.create",
                "name": "Create Users",
                "description": "Create users where role rules permit.",
            },
            {
                "code": "erp.users.edit",
                "name": "Edit Users",
                "description": "Edit users where role rules permit.",
            },
            {
                "code": "erp.users.change_role",
                "name": "Change User Roles",
                # ERP ACCESS USERS STEP 2 FIX02V2 - ROLE HELP
                "description": (
                    "ALLOW: Admin can create and assign the ADMIN role. "
                    "Technician, User, Viewer, Accounting, and Manager "
                    "do not require this elevated permission. "
                    "SUPERADMIN can only be assigned or modified by a Superadmin."
                ),
            },
            # ERP ACCESS USERS STEP 1 FINAL FIX02 - DELETE PERMISSION
            {
                "code": "erp.users.delete",
                "name": "Delete Users",
                "description": "Delete users where ERP rules permit.",
            },
            {
                "code": "erp.users.manage_access",
                "name": "Manage ERP Access",
                "description": "Configure ERP access overrides.",
            },
        ],
    },

    # ========================================================
    # ISSUED INVOICES
    # ========================================================
    {
        "key": "invoices",
        "label": "Issued Parts / Invoices",
        "description": "Issued-parts invoice administration.",
        "permissions": [
            {
                "code": "erp.invoices.access",
                "name": "Access Issued Invoices",
                "description": "Open issued-parts invoice views.",
            },
            {
                "code": "erp.invoices.delete",
                "name": "Delete Invoice",
                "description": "Delete an invoice where ERP rules permit.",
            },
        ],
    },

]


# WCCR_TIME_TRACKING_ERP_3D
ERP_PERMISSION_GROUPS.append({
    "key": "time_tracking",
    "label": "Time Tracking",
    "description": "Employee time tracking settings access.",
    "permissions": [
        {
            "code": "erp.time_tracking.view_settings",
            "name": "View Settings",
            "description": "View time tracking policy settings.",
        },
        {
            "code": "erp.time_tracking.manage_settings",
            "name": "Manage Settings",
            "description": "Change time tracking policy settings.",
        },
        # WCCR MOBILE V34.6.14
        {
            "code": "erp.time_tracking.manage_device_enrollment",
            "name": "Manage Device Enrollment",
            "description": (
                "Register, replace and revoke employee mobile devices. "
                "Only explicit ALLOW grants access; DEFAULT and DENY block."
            ),
        },
        {
            "code": "erp.time_tracking.manage_geofence",
            "name": "Manage Geofence",
            "description": "Configure the fixed work location and geofence validation policy.",
        },
    ],
})

# WCCR V2.8D.4 FIX02 - STAGING
ERP_PERMISSION_GROUPS.append({
    "key": "attendance",
    "label": "Attendance",
    "description": "Employee attendance and payroll permissions.",
    "permissions": [
        {
            "code": "erp.attendance.view_all",
            "name": "View All Attendance",
            "description": "View All Attendance.",
        },
        {
            "code": "erp.attendance.review_shifts",
            "name": "Review Shifts",
            "description": "Review Shifts.",
        },
        # WCCR_ATTENDANCE_REVIEW_PERMISSIONS_V2
        {
            "code": "erp.attendance.edit_shifts",
            "name": "Edit Shifts",
            "description": "Correct employee shift and break times with mandatory reason.",
        },
        {
            "code": "erp.attendance.approve_shifts",
            "name": "Approve Shifts",
            "description": "Approve employee shifts separately from Payroll approval.",
        },
        {
            "code": "erp.attendance.view_audit",
            "name": "View Time Audit",
            "description": "View employee shift corrections and approval history.",
        },
        {
            "code": "erp.attendance.manage_users",
            "name": "Manage Attendance Users",
            "description": "Manage Attendance Users.",
        },
        # WCCR_ADMIN_SHIFT_PERMISSIONS_V1
        {
            "code": "erp.attendance.add_shift",
            "name": "Add Employee Shift",
            "description": "Create a missing employee shift with mandatory reason and audit.",
        },
        {
            "code": "erp.attendance.clock_in",
            "name": "Employee Clock In",
            "description": "Start a shift on behalf of an employee with mandatory reason and audit.",
        },
        {
            "code": "erp.attendance.clock_out",
            "name": "Employee Clock Out",
            "description": "End a shift on behalf of an employee with mandatory reason and audit.",
        },
    ],
})

ERP_PERMISSION_GROUPS.append({
    "key": "payroll",
    "label": "Payroll",
    "description": "Employee attendance and payroll permissions.",
    "permissions": [
        {
            "code": "erp.payroll.view",
            "name": "View Payroll",
            "description": "View Payroll.",
        },
        {
            "code": "erp.payroll.manage_rates",
            "name": "Manage Pay Rates",
            "description": "Manage Pay Rates.",
        },
        {
            "code": "erp.payroll.approve",
            "name": "Approve Payroll",
            "description": "Approve Payroll.",
        },
    ],
})


# WCCR_AUTO_LUNCH_ACCESS_V3_BEGIN
_auto_lunch_group = [
    group for group in ERP_PERMISSION_GROUPS
    if group["key"] == "time_tracking"
]

if len(_auto_lunch_group) != 1:
    raise RuntimeError("Invalid Time Tracking permission group")

_auto_lunch_group[0]["permissions"].extend(
    [{'code': 'erp.time_tracking.manage_auto_lunch_policy', 'name': 'Manage Auto Lunch Policy', 'description': 'Change company Auto Lunch settings.'}, {'code': 'erp.time_tracking.recalculate_auto_lunch', 'name': 'Recalculate Auto Lunch', 'description': 'Preview, apply and undo historical lunch estimates.'}, {'code': 'erp.time_tracking.manage_payroll_periods', 'name': 'Manage Payroll Periods', 'description': 'Open and lock historical recalculation periods.'}]
)

del _auto_lunch_group
# WCCR_AUTO_LUNCH_ACCESS_V3_END


ERP_PERMISSION_GROUPS.append({'key': 'fingerprint_terminal', 'label': 'Fingerprint Terminal', 'description': 'Shared employee fingerprint attendance terminal.', 'permissions': [{'code': 'erp.attendance.terminal.manage', 'name': 'Manage Terminals', 'description': 'Register, enable and disable attendance terminals.'}, {'code': 'erp.attendance.terminal.manage_employees', 'name': 'Manage Employee Terminal Access', 'description': 'Configure employee terminal access and enrollment eligibility.'}, {'code': 'erp.attendance.terminal.enroll', 'name': 'Enroll Fingerprints', 'description': 'Register fingerprints for authorized ERP employees.'}, {'code': 'erp.attendance.terminal.replace', 'name': 'Replace Fingerprints', 'description': 'Authorize replacement of revoked fingerprints.'}, {'code': 'erp.attendance.terminal.recover', 'name': 'Recover Enrollment', 'description': 'Recover interrupted fingerprint enrollment.'}, {'code': 'erp.attendance.terminal.revoke', 'name': 'Revoke Fingerprints', 'description': 'Revoke existing fingerprint bindings.'}, {'code': 'erp.attendance.terminal.manage_photos', 'name': 'Manage Employee Photos', 'description': 'Upload, replace and remove employee profile photos.'}]})


# WCCR_SCANNER_MAINTENANCE_PERMISSIONS_V1

from services.terminal_permission_registry_v1 import (
    PERMISSION_GROUP as _wccr_maintenance_group,
)

_wccr_erp_terminal_groups = [
    group
    for group in ERP_PERMISSION_GROUPS
    if group.get("key") == "fingerprint_terminal"
]

if len(_wccr_erp_terminal_groups) != 1:
    raise RuntimeError(
        "Invalid fingerprint terminal permission group"
    )

_wccr_erp_terminal_permissions = (
    _wccr_erp_terminal_groups[0]["permissions"]
)

_wccr_existing_terminal_codes = {
    item["code"]
    for item in _wccr_erp_terminal_permissions
}

for _wccr_permission in _wccr_maintenance_group["permissions"]:

    if _wccr_permission["code"] not in (
        _wccr_existing_terminal_codes
    ):

        _wccr_erp_terminal_permissions.append(
            dict(_wccr_permission)
        )

        _wccr_existing_terminal_codes.add(
            _wccr_permission["code"]
        )


ERP_PERMISSION_INDEX = {
    permission["code"]: {
        **permission,
        "module_key": group["key"],
        "module_label": group["label"],
    }
    for group in ERP_PERMISSION_GROUPS
    for permission in group["permissions"]
}


ERP_PERMISSION_CODES = frozenset(ERP_PERMISSION_INDEX.keys())


def get_erp_permission(code: str) -> dict | None:
    return ERP_PERMISSION_INDEX.get(
        (code or "").strip()
    )


def is_erp_permission(code: str) -> bool:
    return (
        (code or "").strip()
        in ERP_PERMISSION_CODES
    )
