
"""WCCR V2.7 enrollment HTTP routes. Staged until registered."""
import base64
import binascii
import sqlite3
from contextlib import closing

from flask import Blueprint, jsonify, request
from flask_login import current_user

from mobile_api.employee_http_v25 import _token_user, _connection
from mobile_api.pending_enrollment_v21 import (
    decide, EnrollmentV21Error,
)
from mobile_api.activation_v22 import (
    issue_challenge, activate, ActivationError,
)
from mobile_api.enrollment_api_v1 import _guard as _admin_guard
from mobile_api.enrollment_policy import EnrollmentAccessDenied
from mobile_api.enrollment_token_v28 import revoke_user

mobile_enrollment_v27_bp = Blueprint(
    "mobile_enrollment_v27", __name__
)
mobile_enrollment_admin_v27_bp = Blueprint(
    "mobile_enrollment_admin_v27", __name__
)


def _error(message, status):
    response = jsonify({"error": message})
    response.status_code = status
    response.headers["Cache-Control"] = "no-store"
    return response


def _json():
    if not request.is_json:
        return None
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def _owned(conn, request_id, user_id):
    # WCCR_V4378_COMPLETED_REQUEST
    row = conn.execute(
        """
        SELECT
            CASE WHEN EXISTS (
                SELECT 1
                FROM mobile_activation_completed_v22 AS c
                WHERE c.request_id = p.request_id
            )
            THEN 'completed'
            ELSE p.status
            END,
            p.expires_at
        FROM mobile_pending_enrollment_v21 AS p
        WHERE p.request_id=? AND p.user_id=?
        """,
        (request_id, user_id),
    ).fetchone()
    return row


def _valid_id(value):
    import uuid
    if not isinstance(value, str):
        return False
    try:
        return str(uuid.UUID(value, version=4)) == value.lower()
    except (ValueError, AttributeError, TypeError):
        return False


@mobile_enrollment_v27_bp.get(
    "/api/mobile/v2/enrollment/status/<request_id>"
)
def status(request_id):
    user = _token_user()
    if user is None:
        return _error("Unauthorized", 401)
    if not _valid_id(request_id):
        return _error("Request unavailable", 404)

    try:
        with closing(_connection()) as conn:
            row = _owned(conn, request_id, user.id)
            if row is None:
                return _error("Request unavailable", 404)
            response = jsonify({
                "request_id": request_id,
                "status": row[0],
                "expires_at": row[1],
            })
            response.headers["Cache-Control"] = "no-store"
            return response
    except sqlite3.Error:
        return _error("Service unavailable", 503)


@mobile_enrollment_v27_bp.post(
    "/api/mobile/v2/enrollment/challenge"
)
def challenge():
    user = _token_user()
    if user is None:
        return _error("Unauthorized", 401)

    data = _json()
    if data is None or not _valid_id(data.get("request_id")):
        return _error("Invalid request", 400)

    request_id = data["request_id"]
    try:
        with closing(_connection()) as conn:
            if _owned(conn, request_id, user.id) is None:
                return _error("Request unavailable", 404)
            result = issue_challenge(conn, request_id)
            response = jsonify({
                "challenge_id": result["challenge_id"],
                "nonce": base64.b64encode(
                    result["nonce"]
                ).decode("ascii"),
                "expires_at": result["expires_at"],
            })
            response.headers["Cache-Control"] = "no-store"
            return response
    except ActivationError:
        return _error("Challenge unavailable", 409)
    except sqlite3.Error:
        return _error("Service unavailable", 503)


@mobile_enrollment_v27_bp.post(
    "/api/mobile/v2/enrollment/activate"
)
def activation():
    user = _token_user()
    if user is None:
        return _error("Unauthorized", 401)

    data = _json()
    if (
        data is None
        or not _valid_id(data.get("request_id"))
        or not _valid_id(data.get("challenge_id"))
        or not isinstance(data.get("signature_der"), str)
        or len(data["signature_der"]) > 512
    ):
        return _error("Invalid request", 400)

    try:
        signature = base64.b64decode(
            data["signature_der"], validate=True
        )
    except (ValueError, binascii.Error):
        return _error("Invalid signature", 400)

    try:
        with closing(_connection()) as conn:
            if _owned(conn, data["request_id"], user.id) is None:
                return _error("Request unavailable", 404)
            result = activate(
                conn,
                data["request_id"],
                data["challenge_id"],
                signature,
            )
            response = jsonify(result)
            response.headers["Cache-Control"] = "no-store"
            return response
    except ActivationError:
        return _error("Activation rejected", 409)
    except sqlite3.IntegrityError:
        return _error("Device conflict", 409)
    except sqlite3.Error:
        return _error("Service unavailable", 503)


@mobile_enrollment_admin_v27_bp.before_request
def admin_guard():
    # Reuse existing WCCR admin permission, rate and CSRF guard.
    return _admin_guard()


@mobile_enrollment_admin_v27_bp.post(
    "/api/mobile/admin/v2/enrollment/decision"
)
def admin_decision():
    data = _json()
    if (
        data is None
        or not _valid_id(data.get("request_id"))
        or type(data.get("approve")) is not bool
    ):
        return _error("Invalid request", 400)

    try:
        with closing(_connection()) as conn:
            result = decide(
                conn,
                data["request_id"],
                current_user._get_current_object(),
                data["approve"],
            )
            response = jsonify({
                "request_id": data["request_id"],
                "status": result,
            })
            response.headers["Cache-Control"] = "no-store"
            return response
    except EnrollmentAccessDenied:
        return _error("Forbidden", 403)
    except EnrollmentV21Error:
        return _error("Request unavailable", 409)
    except sqlite3.Error:
        return _error("Service unavailable", 503)


@mobile_enrollment_admin_v27_bp.post(
    "/api/mobile/admin/v2/enrollment/revoke-tokens"
)
def admin_revoke_tokens():
    data=_json()
    if data is None or type(data.get("user_id")) is not int or data["user_id"]<=0:
        return _error("Invalid request",400)
    from mobile_api.enrollment_policy import require_distinct_target
    from mobile_api.employee_http_v25 import _rate_limit_db_path
    try:
        require_distinct_target(current_user.id,data["user_id"])
        count=revoke_user(_rate_limit_db_path(),data["user_id"])
        response=jsonify({"revoked":count})
        response.headers["Cache-Control"]="no-store"
        return response
    except EnrollmentAccessDenied:
        return _error("Forbidden",403)
    except (sqlite3.Error,RuntimeError,ValueError):
        return _error("Service unavailable",503)


# WCCR_MOBILE_DEVICES_ADMIN_V1
@mobile_enrollment_admin_v27_bp.get(
    "/api/mobile/admin/v2/enrollment/devices"
)
def mobile_devices_admin_page_v1():
    from datetime import datetime, timezone
    from flask import render_template_string, make_response
    from mobile_api.enrollment_policy import (
        require_enrollment_admin,
        EnrollmentAccessDenied,
    )

    try:
        require_enrollment_admin(
            current_user._get_current_object(), "register"
        )
    except EnrollmentAccessDenied:
        return _error("Forbidden", 403)

    try:
        with closing(_connection()) as conn:
            rows = conn.execute("""
                SELECT request_id, user_id, device_id, status,
                       created_at, expires_at
                FROM mobile_pending_enrollment_v21
                WHERE status = 'pending'
                ORDER BY created_at DESC
                LIMIT 100
            """).fetchall()
    except sqlite3.Error:
        return _error("Service unavailable", 503)

    # WCCR_MOBILE_DEVICES_UI_V2
    with closing(_connection()) as devices_conn:
        registered_devices = devices_conn.execute("""
            SELECT user_id, device_id, status, registered_at
            FROM mobile_registered_devices
            ORDER BY registered_at DESC
            LIMIT 100
        """).fetchall()
    # WCCR_PHONE_MANAGEMENT_STEP2_V3
    from models import User
    employee_ids = {int(r[1]) for r in rows}
    employee_ids.update(int(d[0]) for d in registered_devices)
    employee_names = {}
    if employee_ids:
        employees = User.query.filter(User.id.in_(employee_ids)).all()
        employee_names = {u.id: u.username for u in employees}

    from mobile_api.replacement_policy_v4379 import initialize
    with closing(_connection()) as policy_conn:
        initialize(policy_conn)
        replacement_states = dict(policy_conn.execute(
            "SELECT user_id, state FROM mobile_replacement_policy_v4379"
        ).fetchall())
        active_employee_ids = {
            r[0] for r in policy_conn.execute(
                "SELECT user_id FROM mobile_registered_devices "
                "WHERE status='active'"
            )
        }
    # WCCR_UNIFIED_DEVICE_UI_V1
    from services.primary_superadmin_v1 import (
        is_primary_superadmin
    )

    terminal_management_allowed = (
        is_primary_superadmin(
            current_user._get_current_object()
        ) is True
    )

    terminals = []
    terminal_load_failed = False

    if terminal_management_allowed:
        try:
            with closing(_connection()) as terminal_conn:
                terminal_conn.execute("PRAGMA query_only=ON")
                terminals = terminal_conn.execute("""
                    SELECT
                        t.id,
                        t.terminal_uid,
                        t.display_name,
                        t.scanner_uid,
                        t.enabled,
                        COUNT(DISTINCT CASE
                            WHEN f.state='active'
                            AND f.verified_at IS NOT NULL
                            THEN f.user_id END),
                        COUNT(CASE
                            WHEN f.state='active'
                            AND f.verified_at IS NOT NULL
                            THEN 1 END),
                        t.created_at
                    FROM wccr_terminals_v1 AS t
                    LEFT JOIN wccr_terminal_fingerprint_v1 AS f
                        ON f.terminal_id=t.id
                    GROUP BY t.id
                    ORDER BY t.display_name, t.id
                """).fetchall()
        except sqlite3.Error:
            from flask import current_app
            current_app.logger.exception(
                "Terminal management read failed"
            )
            terminal_load_failed = True

    response = make_response(render_template_string(
        _WCCR_MOBILE_ADMIN_PAGE_V1,
        requests=rows,
        registered_devices=registered_devices,
        employee_names=employee_names,
        replacement_states=replacement_states,
        active_employee_ids=active_employee_ids,
        terminal_management_allowed=terminal_management_allowed,
        terminals=terminals,
        terminal_load_failed=terminal_load_failed,
        now=datetime.now(timezone.utc).isoformat(),
        terminal_catalog_token=_wccr_catalog_ui_token(current_user),
        terminal_activation_token=_wccr_activation_ui_token(
            current_user._get_current_object()
        ),
    ))
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; "
        "style-src 'unsafe-inline'; "
        "script-src 'unsafe-inline'; "
        "connect-src 'self'; "
        "form-action 'none'; "
        "base-uri 'none'; "
        "frame-ancestors 'none'"
    )
    return response

# WCCR_PHONE_MANAGEMENT_STEP3
_WCCR_MOBILE_ADMIN_PAGE_V1 = '\n<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width,initial-scale=1">\n<title>WCCR | Device Management</title>\n<style>\n*{box-sizing:border-box}\nbody{margin:0;background:#f4f6fa;color:#172235;\nfont-family:Arial,Helvetica,sans-serif}\nmain{max-width:1120px;margin:25px auto;padding:16px}\nheader{display:flex;justify-content:space-between;\nalign-items:center;gap:16px;flex-wrap:wrap;margin-bottom:20px}\nh1{font-size:27px;margin:0 0 5px}\nh2{font-size:20px;margin:0 0 6px}\np{line-height:1.5}\na{color:#155eae;text-decoration:none}\na:hover{text-decoration:underline}\n.subtitle,.muted{color:#64748b}\n.subtitle{margin:0}\n.panel{background:#fff;border:1px solid #e2e8f0;\nborder-radius:15px;padding:22px;\nbox-shadow:0 3px 15px #14213d0a}\n.tabs{display:flex;gap:8px;margin-bottom:18px;\nborder-bottom:1px solid #dfe5ed;padding-bottom:12px}\n.tab{background:#e9edf4;color:#334155;border-radius:9px;\npadding:12px 17px;font-size:14px}\n.tab.selected{background:#194d89;color:white}\nbutton{border:0;cursor:pointer;font-weight:600}\nbutton:disabled{opacity:.48;cursor:not-allowed}\n.approve,.reject,.secondary{border-radius:9px;\npadding:11px 15px;color:white;font-size:14px}\n.approve{background:#167347}\n.reject{background:#b93636}\n.secondary{background:#255c9e}\n.notice{background:#e8f0fc;border-radius:9px;\npadding:12px;margin-bottom:18px;font-size:14px}\n.search{width:100%;max-width:420px;\nborder:1px solid #cbd5e1;border-radius:9px;\npadding:12px;font-size:15px;margin:14px 0 18px}\n.grid{display:grid;grid-template-columns:\nrepeat(auto-fill,minmax(310px,1fr));gap:15px}\n.phone{border:1px solid #e2e8f0;\nborder-radius:12px;padding:18px;background:white}\n.phone-head{display:flex;align-items:center;\njustify-content:space-between;gap:12px}\n.name{font-size:19px;font-weight:bold}\n.meta{font-size:13px;color:#64748b;margin-top:5px}\n.status{display:inline-block;padding:6px 10px;\nborder-radius:20px;font-size:12px;font-weight:bold}\n.active{background:#e3f5e9;color:#176b39}\n.revoked{background:#edf0f4;color:#526071}\n.pending{background:#fff2d6;color:#865800}\n.actions{display:flex;gap:9px;flex-wrap:wrap;margin-top:16px}\n.actions button{flex:1;min-width:120px}\n.small{font-size:12px;color:#64748b}\n.empty{padding:25px;background:#f8fafc;\nborder-radius:12px;color:#64748b;text-align:center}\ndetails{margin-top:15px;border-top:1px solid #edf0f5;\npadding-top:12px}\nsummary{cursor:pointer;color:#255c9e;font-size:13px}\ndetails p{font-size:12px;overflow-wrap:anywhere}\n.history{margin-top:14px;padding:12px;\nbackground:#f8fafc;border-radius:9px}\n.history-item{padding:9px 0;\nborder-bottom:1px solid #e2e8f0;font-size:13px}\n.history-item:last-child{border-bottom:0}\n[hidden]{display:none!important}\n@media(max-width:650px){\nmain{padding:12px;margin:10px auto}\n.panel{padding:15px}\n.grid{grid-template-columns:1fr}\nh1{font-size:23px}\n.tabs{flex-wrap:wrap}\n.tab{flex:1}\n}\n\n.terminal-info{\n    margin-top:18px;\n    border-top:1px solid #edf0f5;\n}\n.terminal-info > div{\n    display:flex;\n    justify-content:space-between;\n    align-items:center;\n    gap:12px;\n    padding:11px 0;\n    border-bottom:1px solid #edf0f5;\n    font-size:13px;\n}\n.terminal-info span{color:#64748b}\n.terminal-info strong{font-weight:600}\n\n\n#terminalsPanel .grid {\n    grid-template-columns:\n        repeat(auto-fit, minmax(min(100%, 340px), 1fr));\n}\n#terminalsPanel .phone-head {\n    flex-wrap: wrap;\n    gap: 12px;\n}\n#terminalsPanel .name {\n    overflow-wrap: anywhere;\n}\n\n</style>\n</head>\n<body>\n<main>\n<header>\n<div>\n<h1>Device Management</h1>\n<p class="subtitle">My Time - Phones and attendance terminals</p>\n</div>\n<a href="{{ url_for(\'inventory.users\') }}">Back to Manage Users</a>\n</header>\n\n<div id="message" class="notice">Checking administrator access...</div>\n\n<div class="tabs" role="tablist" aria-label="Device management sections">\n<button type="button" class="tab selected" id="phonesTab"\nrole="tab" aria-selected="true" aria-controls="phonesPanel">\nEmployee Phones ({{ registered_devices|length }})\n</button>\n\n{% if terminal_management_allowed %}\n<button type="button" class="tab" id="terminalsTab"\nrole="tab" aria-selected="false"\naria-controls="terminalsPanel">\nTerminals ({{ terminals|length }})\n</button>\n{% endif %}\n\n<button type="button" class="tab" id="approvalsTab"\nrole="tab" aria-selected="false" aria-controls="approvalsPanel">\nApprovals ({{ requests|length }})\n</button>\n</div>\n\n<section class="panel" id="phonesPanel"\nrole="tabpanel" aria-labelledby="phonesTab">\n<h2>Employee Phones</h2>\n<p class="muted">Manage registered phones and view their history.</p>\n<input class="search" id="phoneSearch" type="search"\nplaceholder="Search employee..." aria-label="Search employee phones">\n\n<div class="grid" id="phoneCards">\n{% for d in registered_devices %}\n<article class="phone" data-phone-card\ndata-user-id="{{ d[0] }}">\n<div class="phone-head">\n<div>\n<div class="name">{{ employee_names.get(d[0], \'Employee #\' ~ d[0]) }}</div>\n<div class="meta">Employee #{{ d[0] }}</div>\n</div>\n{% if d[2] == "active" %}\n<span class="status active">Active</span>\n{% else %}\n<span class="status revoked">Revoked</span>\n{% endif %}\n</div>\n\n{% if d[2] == "active" %}\n<p>This phone is authorized for My Time.</p>\n<div class="actions">\n<button class="reject" data-revoke-user="{{ d[0] }}"\ndata-revoke-device="{{ d[1] }}"\ndata-employee="{{ employee_names.get(d[0], \'Employee #\' ~ d[0]) }}"\ndata-action="block" disabled>Block Phone</button>\n<button class="secondary" data-revoke-user="{{ d[0] }}"\ndata-revoke-device="{{ d[1] }}"\ndata-employee="{{ employee_names.get(d[0], \'Employee #\' ~ d[0]) }}"\ndata-action="replace" disabled>Replace Phone</button>\n</div>\n{% else %}\n<p class="muted">This phone registration is no longer active.</p>\n{% if d[0] not in active_employee_ids %}\n{% if replacement_states.get(d[0]) == "allowed" %}\n<p>New registration permitted. Administrator approval required.</p>\n{% else %}\n<div class="actions">\n<button class="secondary" data-revoke-user="{{ d[0] }}"\ndata-revoke-device="{{ d[1] }}"\ndata-action="allow" disabled>Allow Registration</button>\n</div>\n{% endif %}\n{% endif %}\n{% endif %}\n\n<details>\n<summary>Technical Details</summary>\n<p>Device ID: {{ d[1] }}</p>\n<p>Registered: {{ d[3] }}</p>\n<p>Status: {{ d[2] }}</p>\n</details>\n</article>\n{% else %}\n<div class="empty">No registered phones found.</div>\n{% endfor %}\n</div>\n\n<div style="margin-top:20px">\n<button type="button" class="secondary" id="historyButton">\nView History\n</button>\n</div>\n<div id="historyPanel" class="history" hidden>\n<h2>Phone Registration History</h2>\n{% for d in registered_devices %}\n<div class="history-item">\n<strong>{{ employee_names.get(d[0], \'Employee #\' ~ d[0]) }}</strong>\n· {{ d[2] }} · {{ d[3] }}\n<details>\n<summary>Device details</summary>\n<p>{{ d[1] }}</p>\n</details>\n</div>\n{% else %}\n<p>No phone history available.</p>\n{% endfor %}\n</div>\n</section>\n\n\n<!-- WCCR_UNIFIED_DEVICE_UI_V1 -->\n{% if terminal_management_allowed %}\n<section class="panel" id="terminalsPanel"\nrole="tabpanel" aria-labelledby="terminalsTab" hidden>\n\n<h2>Attendance Terminals</h2>\n<!-- WCCR_TERMINAL_CATALOG_UI_V1 -->\n{% if terminal_catalog_token|default(none) %}\n\n<div style="display:flex;justify-content:flex-end;\n            margin:0 0 16px">\n\n<button type="button"\n        class="secondary"\n        id="wccrAddTerminalButton">\n    + Add Terminal\n</button>\n\n</div>\n\n<dialog id="wccrAddTerminalDialog"\n        style="width:min(440px,92vw);\n               border:1px solid #dbe2ea;\n               border-radius:12px;\n               padding:0;\n               color:#172235;\n               box-shadow:0 12px 40px #17223526">\n\n<div style="background:#11283f;color:white;\n            padding:18px 22px;\n            font-size:18px;font-weight:600">\n    Add Terminal\n</div>\n\n<form method="post"\n      action="/api/mobile/admin/v2/terminals/register"\n      style="padding:22px">\n\n<input type="hidden"\n       name="catalog_csrf"\n       value="{{ terminal_catalog_token }}">\n\n<label for="wccrTerminalName"\n       style="display:block;font-weight:600;\n              margin-bottom:7px">\n    Terminal Name\n</label>\n\n<input id="wccrTerminalName"\n       name="display_name"\n       maxlength="80"\n       required\n       placeholder="Warehouse Terminal"\n       style="width:100%;padding:11px;\n              border:1px solid #cbd5e1;\n              border-radius:7px;margin-bottom:18px">\n\n<label for="wccrScannerMac"\n       style="display:block;font-weight:600;\n              margin-bottom:7px">\n    Scanner MAC Address\n</label>\n\n<input id="wccrScannerMac"\n       name="scanner_uid"\n       maxlength="17"\n       required\n       placeholder="XX:XX:XX:XX:XX:XX"\n       autocomplete="off"\n       style="width:100%;padding:11px;\n              border:1px solid #cbd5e1;\n              border-radius:7px">\n\n<p class="muted" style="font-size:13px">\n    Device activation is required before use.\n</p>\n\n<div style="display:flex;justify-content:flex-end;\n            gap:8px;margin-top:20px">\n\n<button type="button"\n        id="wccrCancelTerminalButton"\n        style="padding:11px 16px;\n               background:#e9edf4;\n               border-radius:7px;color:#334155">\n    Cancel\n</button>\n\n<button type="submit" class="secondary">\n    Add Terminal\n</button>\n\n</div>\n\n</form>\n</dialog>\n\n<style>\n#wccrAddTerminalDialog::backdrop {\n    background:rgba(15,23,42,.18);\n}\n</style>\n\n{% endif %}\n\n<p class="muted">\nManage shared fingerprint attendance devices.\n</p>\n\n{% if terminal_load_failed %}\n<div class="notice">\nTerminal information is temporarily unavailable.\n</div>\n{% else %}\n\n<div class="grid">\n{% for t in terminals %}\n<article class="phone">\n<div class="phone-head">\n<div>\n<div class="name">{{ t[2] }}</div>\n<div class="meta">{{ t[1] }}</div>\n</div>\n\n{% if t[4] %}\n<span class="status active">Enabled</span>\n{% else %}\n<span class="status pending">Not activated</span>\n{% endif %}\n</div>\n\n<div class="terminal-info">\n<div>\n<span>Connection</span>\n<strong>Not verified</strong>\n</div>\n<div>\n<span>Registered employees</span>\n<strong>{{ t[5] }}</strong>\n</div>\n<div>\n<span>Registered fingerprints</span>\n<strong>{{ t[6] }}</strong>\n</div>\n</div>\n\n\n{% if terminal_activation_token and not t[4] %}\n<div class="actions"\n     data-terminal-activation="{{ t[0] }}"\n     data-activation-csrf="{{ terminal_activation_token }}">\n\n<button type="button"\n        class="approve"\n        data-terminal-action="issue">\nActivate Terminal\n</button>\n\n<button type="button"\n        class="reject"\n        data-terminal-action="cancel">\nCancel Activation\n</button>\n\n</div>\n\n<div class="notice"\n     data-terminal-result="{{ t[0] }}"\n     role="status"\n     aria-live="polite"\n     hidden></div>\n\n<p class="small">\nActivation code expires after 5 minutes.\nThe terminal remains disabled until device verification.\n</p>\n\n{% else %}\n<p class="small">\nDevice connection has not been verified.\n</p>\n{% endif %}\n\n\n<details>\n<summary>Technical Details</summary>\n<p>Terminal ID: {{ t[0] }}</p>\n<p>Scanner UID: {{ t[3] }}</p>\n<p>Created: {{ t[7] }}</p>\n</details>\n</article>\n\n{% else %}\n<div class="empty">No registered terminals.</div>\n{% endfor %}\n</div>\n\n{% endif %}\n</section>\n{% endif %}\n\n<section class="panel" id="approvalsPanel"\nrole="tabpanel" aria-labelledby="approvalsTab" hidden>\n<h2>Pending Approvals</h2>\n<p class="muted">Review employee phone registration requests.</p>\n<div class="grid">\n{% for r in requests %}\n<article class="phone">\n<div class="phone-head">\n<div>\n<div class="name">{{ employee_names.get(r[1], \'Employee #\' ~ r[1]) }}</div>\n<div class="meta">Employee #{{ r[1] }}</div>\n</div>\n<span class="status pending">\n{{ "Expired" if r[5] <= now else "Pending" }}\n</span>\n</div>\n<p>New phone registration request.</p>\n\n{% if r[3] == "pending" and r[5] > now %}\n<div class="actions">\n<button class="approve" data-request="{{ r[0] }}"\ndata-approve="true" disabled>Approve Phone</button>\n<button class="reject" data-request="{{ r[0] }}"\ndata-approve="false" disabled>Reject Request</button>\n</div>\n{% else %}\n<p class="muted">Request expired. Employee must submit a new request.</p>\n{% endif %}\n\n<details>\n<summary>Technical Details</summary>\n<p>Device ID: {{ r[2] }}</p>\n<p>Request ID: {{ r[0] }}</p>\n<p>Created: {{ r[4] }}</p>\n<p>Expires: {{ r[5] }}</p>\n</details>\n</article>\n{% else %}\n<div class="empty">No pending phone approvals.</div>\n{% endfor %}\n</div>\n</section>\n</main>\n\n<script>\n\n"use strict";\nlet csrfToken = null;\nconst message = document.getElementById("message");\nconst buttons = Array.from(document.querySelectorAll("button[data-request]"));\n\nasync function loadSecurity() {\n    try {\n        const response = await fetch("/api/mobile/admin/csrf", {\n            credentials: "same-origin",\n            cache: "no-store"\n        });\n        const result = await response.json();\n        if (!response.ok || !result.csrf_token) {\n            throw new Error(result.error || "CSRF unavailable");\n        }\n        csrfToken = result.csrf_token;\n        buttons.forEach(button => button.disabled = false);\n        revokeButtons.forEach(button => button.disabled = false);\n        message.textContent = "Ready. Administrator approval required.";\n    } catch (error) {\n        message.textContent = "Security check failed: " + error.message;\n    }\n}\n\nasync function decide(requestId, approve) {\n    if (!csrfToken) return;\n\n    const action = approve ? "APPROVE" : "REJECT";\n    if (!confirm(action + " device registration request " + requestId + "?")) {\n        return;\n    }\n\n    buttons.forEach(button => button.disabled = true);\n    message.textContent = "Submitting decision...";\n\n    try {\n        const response = await fetch(\n            "/api/mobile/admin/v2/enrollment/decision",\n            {\n                method: "POST",\n                credentials: "same-origin",\n                cache: "no-store",\n                headers: {\n                    "Content-Type": "application/json",\n                    "X-WCCR-CSRF": csrfToken\n                },\n                body: JSON.stringify({\n                    request_id: requestId,\n                    approve: approve\n                })\n            }\n        );\n\n        const result = await response.json();\n\n        if (!response.ok) {\n            throw new Error(result.error || result.message ||\n                            "HTTP " + response.status);\n        }\n\n        message.textContent = "Decision saved: " + result.status;\n        window.location.reload();\n    } catch (error) {\n        message.textContent = "Decision failed: " + error.message;\n        buttons.forEach(button => button.disabled = false);\n        revokeButtons.forEach(button => button.disabled = false);\n    }\n}\n\nbuttons.forEach(button => {\n    button.addEventListener("click", () => {\n        decide(\n            button.dataset.request,\n            button.dataset.approve === "true"\n        );\n    });\n});\n\nconst revokeButtons = Array.from(\n    document.querySelectorAll("button[data-revoke-user]")\n);\n\nasync function revokeRegisteredDevice(button) {\n    if (!csrfToken) return;\n\n    const userId = Number(button.dataset.revokeUser);\n    const deviceId = button.dataset.revokeDevice;\n\n    const replacing = button.dataset.action === "replace";\n    const employee = button.dataset.employee || ("#" + userId);\n    const question = button.dataset.action === "allow"\n        ? "Allow a new phone registration for " + employee + "?"\n        : replacing\n        ? "Replace phone for " + employee + "? The current phone will be blocked. The employee must register a new phone and receive approval."\n        : "Block phone for " + employee + "? This phone will no longer be authorized for My Time.";\n    if (!confirm(question)) return;\n\n    button.disabled = true;\n    message.textContent = "Revoking device...";\n\n    try {\n        const response = await fetch(\n            "/api/mobile/admin/device/revoke",\n            {\n                method: "POST",\n                credentials: "same-origin",\n                cache: "no-store",\n                headers: {\n                    "Content-Type": "application/json",\n                    "X-WCCR-CSRF": csrfToken\n                },\n                body: JSON.stringify({\n                    user_id: userId,\n                    device_id: deviceId,\n                    action: button.dataset.action,\n                    reason: "Administrator phone access: " + button.dataset.action\n                })\n            }\n        );\n\n        const result = await response.json();\n\n        if (!response.ok || result.revoked !== true) {\n            throw new Error(result.error || "Revoke failed");\n        }\n\n        window.location.reload();\n    } catch (error) {\n        message.textContent = "Revoke failed: " + error.message;\n        button.disabled = false;\n    }\n}\n\nrevokeButtons.forEach(button => {\n    button.addEventListener("click", () => {\n        revokeRegisteredDevice(button);\n    });\n});\nloadSecurity();\n\n</script>\n<script>\n"use strict";\n(function () {\n    const phonesTab = document.getElementById("phonesTab");\n    const approvalsTab = document.getElementById("approvalsTab");\n    const phonesPanel = document.getElementById("phonesPanel");\n    const approvalsPanel = document.getElementById("approvalsPanel");\n\n    const sections = [\n        [phonesTab, phonesPanel],\n        [approvalsTab, approvalsPanel]\n    ];\n\n    const terminalsTab = document.getElementById("terminalsTab");\n    const terminalsPanel = document.getElementById("terminalsPanel");\n\n    if (terminalsTab && terminalsPanel) {\n        sections.push([terminalsTab, terminalsPanel]);\n    }\n\n    function showTab(selectedTab) {\n        sections.forEach(function (section) {\n            const selected = section[0] === selectedTab;\n            section[1].hidden = !selected;\n            section[0].classList.toggle("selected", selected);\n            section[0].setAttribute(\n                "aria-selected", String(selected)\n            );\n        });\n    }\n\n    sections.forEach(function (section) {\n        section[0].addEventListener("click", function () {\n            showTab(section[0]);\n        });\n    });\n\n    const search = document.getElementById("phoneSearch");\n    search.addEventListener("input", function () {\n        const value = search.value.toLowerCase().trim();\n        document.querySelectorAll("[data-phone-card]").forEach(function (card) {\n            card.hidden = !card.textContent.toLowerCase().includes(value);\n        });\n    });\n\n    const historyButton = document.getElementById("historyButton");\n    const historyPanel = document.getElementById("historyPanel");\n    historyButton.addEventListener("click", function () {\n        historyPanel.hidden = !historyPanel.hidden;\n        historyButton.textContent = historyPanel.hidden\n            ? "View History" : "Hide History";\n    });\n})();\n</script>\n\n{% if terminal_catalog_token|default(none) %}\n<script>\n(function () {\n    const dialog = document.getElementById(\n        \'wccrAddTerminalDialog\'\n    );\n\n    const openButton = document.getElementById(\n        \'wccrAddTerminalButton\'\n    );\n\n    const cancelButton = document.getElementById(\n        \'wccrCancelTerminalButton\'\n    );\n\n    if (!dialog || !openButton || !cancelButton) {\n        return;\n    }\n\n    openButton.addEventListener(\'click\', function () {\n        dialog.showModal();\n    });\n\n    cancelButton.addEventListener(\'click\', function () {\n        dialog.close();\n    });\n})();\n</script>\n{% endif %}\n\n\n<script>\n(function () {\n    if (window.location.hash === \'#terminals\') {\n        const tab = document.getElementById(\'terminalsTab\');\n        if (tab) {\n            tab.click();\n        }\n    }\n})();\n</script>\n\n<script>\n(function () {\n    "use strict";\n\n    const timers = new Map();\n\n    function clearCode(id) {\n        const output = document.querySelector(\n            \'[data-terminal-result="\' + id + \'"]\'\n        );\n\n        if (output) {\n            output.textContent = "";\n            output.hidden = true;\n        }\n\n        if (timers.has(id)) {\n            clearInterval(timers.get(id));\n            timers.delete(id);\n        }\n    }\n\n    function showCode(id, result, output) {\n        const deadline = Number(result.expires_at) * 1000;\n\n        function update() {\n            const remaining = Math.max(\n                0,\n                Math.ceil((deadline - Date.now()) / 1000)\n            );\n\n            if (remaining === 0) {\n                clearCode(id);\n                output.hidden = false;\n                output.textContent =\n                    "Activation expired. Generate a new code.";\n                return;\n            }\n\n            const minutes = Math.floor(remaining / 60);\n            const seconds = String(remaining % 60).padStart(2, "0");\n\n            output.hidden = false;\n            output.textContent =\n                "Activation code: " + result.code +\n                " | Expires in " + minutes + ":" + seconds;\n        }\n\n        timers.set(id, setInterval(update, 1000));\n        update();\n    }\n\n    document.querySelectorAll(\n        "[data-terminal-activation]"\n    ).forEach(function (group) {\n\n        const id = Number(group.dataset.terminalActivation);\n\n        const output = document.querySelector(\n            \'[data-terminal-result="\' + id + \'"]\'\n        );\n\n        const controls = Array.from(\n            group.querySelectorAll("[data-terminal-action]")\n        );\n\n        controls.forEach(function (button) {\n\n            button.addEventListener("click", async function () {\n\n                const action = button.dataset.terminalAction;\n\n                if (action === "cancel" &&\n                    !window.confirm("Cancel pending activation?")) {\n                    return;\n                }\n\n                controls.forEach(b => b.disabled = true);\n\n                if (action === "cancel") {\n                    clearCode(id);\n                }\n\n                try {\n                    if (!csrfToken) {\n                        throw new Error(\n                            "Administrator security is not ready."\n                        );\n                    }\n\n                    const response = await fetch(\n                        "/api/mobile/admin/v2/terminals/activation",\n                        {\n                            method: "POST",\n                            credentials: "same-origin",\n                            cache: "no-store",\n                            redirect: "error",\n                            headers: {\n                                "Content-Type": "application/json",\n                                "X-WCCR-CSRF": csrfToken\n                            },\n                            body: JSON.stringify({\n                                terminal_id: id,\n                                csrf: group.dataset.activationCsrf,\n                                action: action\n                            })\n                        }\n                    );\n\n                    const result = await response.json();\n\n                    if (!response.ok) {\n                        throw new Error(\n                            result.error || "Activation unavailable"\n                        );\n                    }\n\n                    clearCode(id);\n\n                    if (result.status === "issued") {\n                        if (!/^[0-9]{8}$/.test(result.code)) {\n                            throw new Error("Invalid activation response");\n                        }\n\n                        showCode(id, result, output);\n\n                    } else {\n                        output.hidden = false;\n                        output.textContent =\n                            result.status === "cancelled"\n                            ? "Activation cancelled."\n                            : "No pending activation.";\n                    }\n\n                } catch (error) {\n                    clearCode(id);\n                    output.hidden = false;\n                    output.textContent = error.message;\n\n                } finally {\n                    controls.forEach(b => b.disabled = false);\n                }\n            });\n        });\n    });\n\n    window.addEventListener("pagehide", function () {\n        Array.from(timers.keys()).forEach(clearCode);\n    });\n\n})();\n</script>\n\n</body>\n</html>\n'

# WCCR_RECOVERY_HTTP_V1_ADMIN
@mobile_enrollment_admin_v27_bp.post(
    "/api/mobile/admin/v2/recovery/authorize"
)
def wccr_recovery_authorize_v1():
    """Administrator-approved, one-time biometric key recovery."""
    from mobile_api.enrollment_policy import (
        require_enrollment_admin,
        require_distinct_target,
        EnrollmentAccessDenied,
    )
    from mobile_api.mobile_clock_recovery_authorization_v1 import (
        create_schema,
        issue_recovery_grant,
        RecoveryAuthorizationError,
    )
    from mobile_api.mobile_clock_api_v37 import _connection as clock_connection
    from models import User
    from services.employee_time_tracking_service import EmployeeTimeTrackingService
    from uuid import UUID

    try:
        actor = current_user._get_current_object()
        admin_id = require_enrollment_admin(actor, "replace")

        if request.content_length is None or request.content_length > 4096:
            return _error("Invalid request size", 400)

        data = _json()
        required = {
            "user_id", "device_id", "old_key_id", "new_key_id"
        }
        if data is None or set(data) != required:
            return _error("Invalid recovery fields", 400)

        user_id = data["user_id"]
        require_distinct_target(admin_id, user_id)

        device_id = data["device_id"]
        if (
            type(device_id) is not str
            or not 1 <= len(device_id) <= 128
        ):
            return _error("Invalid device", 400)

        for field in ("old_key_id", "new_key_id"):
            value = data[field]
            if type(value) is not str:
                return _error("Invalid key ID", 400)
            try:
                parsed = UUID(value)
            except (ValueError, AttributeError):
                return _error("Invalid key ID", 400)
            if parsed.version != 4 or str(parsed) != value:
                return _error("UUID v4 required", 400)

        if data["old_key_id"] == data["new_key_id"]:
            return _error("Keys must differ", 400)

        target = User.query.filter_by(id=user_id).first()
        if target is None or not EmployeeTimeTrackingService.eligible(target):
            return _error("Employee unavailable", 404)

        with closing(clock_connection()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                create_schema(conn)

                token = issue_recovery_grant(
                    conn,
                    user_id=user_id,
                    device_id=device_id,
                    old_key_id=data["old_key_id"],
                    new_key_id=data["new_key_id"],
                    authorized_by=admin_id,
                    ttl_seconds=300,
                )
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

        response = jsonify({
            "ok": True,
            "status": "approved",
            "recovery_token": token,
            "expires_in_seconds": 300,
        })
        response.headers["Cache-Control"] = "no-store"
        response.headers["Pragma"] = "no-cache"
        return response, 201

    except EnrollmentAccessDenied:
        return _error("Forbidden", 403)
    except RecoveryAuthorizationError:
        return _error("Recovery request rejected", 409)
    except (ValueError, TypeError):
        return _error("Invalid recovery request", 400)
    except sqlite3.Error:
        return _error("Recovery storage unavailable", 503)
    except Exception:
        from flask import current_app
        current_app.logger.exception("Recovery authorization failure")
        return _error("Recovery service unavailable", 503)


# WCCR_TERMINAL_CATALOG_UI_V1

def _wccr_catalog_ui_token(actor):

    from services.terminal_catalog_http_v1 import (
        catalog_csrf
    )

    return catalog_csrf(actor)


@mobile_enrollment_admin_v27_bp.post(
    "/api/mobile/admin/v2/terminals/register"
)
def wccr_terminal_catalog_register_v1():

    from flask import (
        request, redirect, current_app,
        abort, url_for, make_response
    )

    from mobile_api.enrollment_policy import (
        require_enrollment_admin,
        EnrollmentAccessDenied
    )

    from services.terminal_registration_http_v1 import (
        allowed
    )

    from services.terminal_catalog_http_v1 import (
        parse_catalog_form,
        consume_catalog_csrf,
        register_catalog_terminal
    )

    from models import db

    actor = current_user._get_current_object()

    if not allowed(actor):
        abort(403)

    try:
        require_enrollment_admin(actor, "register")
    except EnrollmentAccessDenied:
        abort(403)

    if (
        request.mimetype !=
            "application/x-www-form-urlencoded"
        or request.content_length is None
        or request.content_length > 4096
    ):
        abort(400)

    try:
        token, name, scanner = parse_catalog_form(
            request.form
        )
    except ValueError:
        abort(400)

    if not consume_catalog_csrf(actor, token):
        abort(403)

    try:
        register_catalog_terminal(
            actor,
            db.session(),
            name,
            scanner
        )
    except PermissionError:
        abort(403)
    except (ValueError, sqlite3.IntegrityError):
        return _error(
            "Invalid or duplicate terminal",
            409
        )
    except Exception:
        current_app.logger.exception(
            "Terminal catalog registration failed"
        )
        return _error(
            "Terminal registration unavailable",
            503
        )

    response = redirect(
        url_for(
            "mobile_enrollment_admin_v27."
            "mobile_devices_admin_page_v1",
            _anchor="terminals"
        ),
        code=303
    )

    response.headers["Cache-Control"] = "no-store"

    return response


# WCCR_TERMINAL_ACTIVATION_UI_V1

def _wccr_activation_ui_token(actor):
    from services.terminal_activation_erp_v1 import (
        activation_csrf
    )

    return activation_csrf(actor)


@mobile_enrollment_admin_v27_bp.post(
    "/api/mobile/admin/v2/terminals/activation"
)
def wccr_terminal_activation_management_v1():

    from pathlib import Path
    from flask import current_app
    from models import db

    from mobile_api.enrollment_policy import (
        require_enrollment_admin,
        EnrollmentAccessDenied
    )

    from services.terminal_activation_v1 import (
        ActivationRejected
    )

    from services.terminal_activation_erp_v1 import (
        authorized_actor,
        parse_activation_request,
        valid_activation_csrf,
        execute_activation_management
    )

    actor = current_user._get_current_object()

    try:
        if not authorized_actor(actor):
            return _error("Forbidden", 403)

        require_enrollment_admin(actor, "register")

        if (
            request.mimetype != "application/json"
            or request.content_length is None
            or not 1 <= request.content_length <= 4096
        ):
            return _error("Invalid request", 400)

        def unique_object(pairs):
            result = {}

            for key, value in pairs:
                if key in result:
                    raise ValueError("Duplicate JSON field")
                result[key] = value

            return result

        import json

        try:
            data = json.loads(
                request.get_data(cache=False),
                object_pairs_hook=unique_object
            )

            terminal_id, token, action = (
                parse_activation_request(data)
            )

        except (ValueError, TypeError, UnicodeError):
            return _error("Invalid request", 400)

        if not valid_activation_csrf(actor, token):
            return _error("Forbidden", 403)

        secret_path = (
            Path(__file__).resolve().parents[1]
            / "instance"
            / "terminal_security"
            / "activation_hmac_v1.key"
        )

        with secret_path.open("rb") as stream:
            server_secret = stream.read(33)

        if len(server_secret) != 32:
            return _error("Activation service unavailable", 503)

        result = execute_activation_management(
            actor,
            db.session(),
            terminal_id=terminal_id,
            action=action,
            server_secret=server_secret
        )

        response = jsonify(result)

        response.headers["Cache-Control"] = (
            "no-store, private, max-age=0"
        )

        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"

        return response

    except (PermissionError, EnrollmentAccessDenied):
        return _error("Forbidden", 403)

    except ActivationRejected:
        return _error(
            "Activation unavailable. Cancel any pending "
            "activation or wait until it expires.",
            409
        )

    except Exception:
        current_app.logger.error(
            "Terminal activation management unavailable"
        )

        return _error(
            "Activation service unavailable",
            503
        )


# WCCR_TERMINAL_ACTIVATION_HTTP_V1
# Separate terminal bootstrap endpoints.
# No employee session or attendance authorization.

@mobile_enrollment_v27_bp.route(
    "/api/mobile/v2/terminal/activation/challenge",
    methods=["POST"],
    provide_automatic_options=False
)
def wccr_terminal_activation_challenge_v1():
    from services.terminal_activation_http_v1 import (
        challenge_http
    )

    return challenge_http()


@mobile_enrollment_v27_bp.route(
    "/api/mobile/v2/terminal/activation/complete",
    methods=["POST"],
    provide_automatic_options=False
)
def wccr_terminal_activation_complete_v1():
    from services.terminal_activation_http_v1 import (
        complete_http
    )

    return complete_http()


# WCCR_TERMINAL_RECOVERY_ROUTES_V1

@mobile_enrollment_v27_bp.route(
    "/api/mobile/v2/terminal/recovery/challenge",
    methods=["POST"],
    provide_automatic_options=False
)
def wccr_terminal_recovery_challenge_v1():

    from services.terminal_recovery_http_v2 import (
        challenge_http
    )

    return challenge_http()


@mobile_enrollment_v27_bp.route(
    "/api/mobile/v2/terminal/recovery/complete",
    methods=["POST"],
    provide_automatic_options=False
)
def wccr_terminal_recovery_complete_v1():

    from services.terminal_recovery_http_v2 import (
        complete_http
    )

    return complete_http()

# END WCCR_TERMINAL_RECOVERY_ROUTES_V1


# WCCR_TERMINAL_SESSION_ROUTES_V1

@mobile_enrollment_v27_bp.route(
    "/api/mobile/v2/terminal/session/challenge",
    methods=["POST"],
    provide_automatic_options=False
)
def wccr_terminal_session_challenge_v1():
    from services.terminal_session_http_v1 import challenge_http
    return challenge_http()


@mobile_enrollment_v27_bp.route(
    "/api/mobile/v2/terminal/session/complete",
    methods=["POST"],
    provide_automatic_options=False
)
def wccr_terminal_session_complete_v1():
    from services.terminal_session_http_v1 import complete_http
    return complete_http()


@mobile_enrollment_v27_bp.route(
    "/api/mobile/v2/terminal/session/status",
    methods=["POST"],
    provide_automatic_options=False
)
def wccr_terminal_session_status_v1():
    from services.terminal_session_http_v1 import status_http
    return status_http()


# WCCR_TERMINAL_ENROLLMENT_ROUTES_V2

def _wccr_terminal_enrollment_service_v2():

    from services.terminal_enrollment_http_v2 import (
        EnrollmentHttpService,
    )

    from services.terminal_enrollment_runtime_v1 import (
        authorization_factory,
        evidence_factory,
    )

    return EnrollmentHttpService(
        authorization_factory=authorization_factory,
        evidence_factory=evidence_factory,
    )


@mobile_enrollment_v27_bp.route(
    "/api/mobile/v2/terminal/enrollment/get",
    methods=["POST"],
    provide_automatic_options=False,
)
def wccr_terminal_enrollment_get_v2():
    return _wccr_terminal_enrollment_service_v2().get_http()


@mobile_enrollment_v27_bp.route(
    "/api/mobile/v2/terminal/enrollment/confirm",
    methods=["POST"],
    provide_automatic_options=False,
)
def wccr_terminal_enrollment_confirm_v2():
    return _wccr_terminal_enrollment_service_v2().confirm_http()


@mobile_enrollment_v27_bp.route(
    "/api/mobile/v2/terminal/enrollment/recovery",
    methods=["POST"],
    provide_automatic_options=False,
)
def wccr_terminal_enrollment_recovery_v2():
    return _wccr_terminal_enrollment_service_v2().recovery_http()

# END WCCR_TERMINAL_ENROLLMENT_ROUTES_V2


# WCCR_FINGERPRINT_MANAGEMENT_UI_V1

_WCCR_FINGERPRINT_PAGE_V1 = '\n<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width,initial-scale=1">\n<title>Fingerprint Management</title>\n<style>\n*{box-sizing:border-box}\nbody{margin:0;background:#f4f6fa;color:#172235;\nfont-family:Arial,Helvetica,sans-serif}\nmain{max-width:820px;margin:32px auto;padding:16px}\nh1{font-size:26px;margin:0 0 8px}\nh2{font-size:19px;margin:0 0 16px}\np{line-height:1.5}\na{color:#255c9e;text-decoration:none}\n.panel{background:white;border:1px solid #e2e8f0;\nborder-radius:14px;padding:24px;margin-top:20px}\nlabel{display:block;font-weight:600;margin-bottom:8px}\nselect{width:100%;padding:12px;border:1px solid #cbd5e1;\nborder-radius:8px;background:white;font-size:15px}\nbutton{border:0;border-radius:8px;padding:12px 18px;\nbackground:#255c9e;color:white;font-weight:600;\nfont-size:14px;cursor:pointer}\nbutton:disabled{opacity:.5;cursor:not-allowed}\n.muted{color:#64748b;font-size:14px}\n.status{padding:14px;border-radius:8px;background:#edf2f7;\nmargin:18px 0;font-weight:600}\n.registered{background:#e3f5e9;color:#176b39}\n.waiting,.enrolling{background:#fff2d6;color:#865800}\n.recovery{background:#fee2e2;color:#991b1b}\n.notice{padding:14px;border-radius:8px;background:#e8f0fc}\n.error{background:#fee2e2;color:#991b1b}\n.field{margin-bottom:20px}\nheader{display:flex;justify-content:space-between;\ngap:16px;flex-wrap:wrap;align-items:center}\n\n.terminal-name{\n    font-size:16px;\n    font-weight:600;\n    padding:12px;\n    background:#f1f5f9;\n    border-radius:8px\n}\n[hidden]{display:none!important}\n#wccrRegisterButton{\n    min-height:44px;\n    width:100%;\n    font-size:15px\n}\n</style>\n</head>\n<body>\n<main>\n<header>\n<div>\n<h1>Fingerprint Terminals</h1>\n<p class="muted">Manage employee fingerprints.</p>\n\n<!-- WCCR_USER_FINGERPRINT_INTEGRATION_V1 -->\n<p style="margin:12px 0 0;">\n    <a href="/users"\n       style="font-size:14px;text-decoration:none;">\n        &larr; Back to User Management\n    </a>\n</p>\n</div>\n</header>\n<!-- WCCR_UNIFIED_TERMINAL_NAVIGATION_V1 -->\n<nav aria-label="Fingerprint terminal management" style="display:flex;gap:8px;flex-wrap:wrap;margin:20px 0;padding:8px;background:white;border:1px solid #e2e8f0;border-radius:12px;"><a href="/api/mobile/admin/v2/enrollment/devices#terminals" style="display:block;flex:1;min-width:100px;text-align:center;padding:14px 10px;border-radius:8px;font-size:14px;font-weight:600;text-decoration:none;background:#edf2f7;color:#334155;">Terminals</a><a href="/api/mobile/admin/v2/terminals/fingerprints?terminal_id={{ terminal_id or \'\' }}" aria-current="page" style="display:block;flex:1;min-width:100px;text-align:center;padding:14px 10px;border-radius:8px;font-size:14px;font-weight:600;text-decoration:none;background:#255c9e;color:white;">Employees</a><a href="/api/mobile/admin/v2/terminals/scanner-management?terminal_id={{ terminal_id or \'\' }}" style="display:block;flex:1;min-width:100px;text-align:center;padding:14px 10px;border-radius:8px;font-size:14px;font-weight:600;text-decoration:none;background:#edf2f7;color:#334155;">Maintenance</a></nav>\n\n\n{% if message %}\n<p class="notice" role="status">{{ message }}</p>\n{% endif %}\n\n<section class="panel">\n<form method="get" id="wccrSelectionForm">\n<div class="field">\n{% if terminals|length == 1 %}\n<label>Terminal</label>\n<div class="terminal-name">\n{{ terminals[0][1] }}\n</div>\n{% else %}\n<label for="terminal">Terminal</label>\n{% endif %}\n<select id="terminal"\nname="terminal_id" required\n{% if terminals|length == 1 %}hidden{% endif %}>\n{% for terminal in terminals %}\n<option value="{{ terminal[0] }}"\n{% if terminal[0] == terminal_id %}selected{% endif %}>\n{{ terminal[1] }}\n</option>\n{% endfor %}\n</select>\n</div>\n\n<div class="field">\n<label for="employee">Employee</label>\n<select id="employee" name="user_id" required>\n<option value="">Select employee</option>\n{% for employee in employees %}\n<option value="{{ employee[0] }}"\n{% if employee[0] == user_id %}selected{% endif %}>\n{{ employee[1] }}\n</option>\n{% endfor %}\n</select>\n</div>\n<button type="submit"\nid="wccrViewEmployee">\nView Employee\n</button>\n</form>\n</section>\n\n{% if selected %}\n<section class="panel">\n<h2>{{ selected }}</h2>\n\n<div style="margin:20px 0;">\n    <div style="display:flex;justify-content:space-between;\n                align-items:center;gap:12px;">\n        <strong>Employee Fingerprints</strong>\n        <span class="muted">\n            {{ registered_count }} of 2 registered\n        </span>\n    </div>\n\n    <div style="height:7px;background:#e2e8f0;\n                border-radius:8px;margin:12px 0 18px;\n                overflow:hidden;">\n        <div style="height:7px;background:#198754;\n                    width:{{ registered_count * 50 }}%;">\n        </div>\n    </div>\n\n    {% for finger in fingerprint_slots %}\n\n    <div style="border:1px solid #dce3ed;\n                border-radius:10px;padding:16px;\n                margin-bottom:12px;">\n\n        <div style="display:flex;align-items:center;\n                    justify-content:space-between;gap:12px;">\n\n            <strong>Fingerprint {{ finger.slot }}</strong>\n\n            {% if finger.state == "active" %}\n                <span style="color:#176b39;font-weight:600;">\n                    Registered\n                </span>\n            {% elif finger.state == "pending" %}\n                <span style="color:#865800;">\n                    Registration in progress\n                </span>\n            {% elif finger.state == "recovery_required" %}\n                <span style="color:#991b1b;">\n                    Recovery required\n                </span>\n            {% elif finger.state == "unverified" %}\n                <span style="color:#991b1b;">\n                    Verification required\n                </span>\n            {% else %}\n                <span class="muted">Not registered</span>\n            {% endif %}\n\n        </div>\n\n        {% if finger.fingerprint_id is not none %}\n        <p class="muted" style="margin:8px 0 0;">\n            Fingerprint ID: {{ finger.fingerprint_id }}\n        </p>\n        {% endif %}\n\n        <!-- WCCR_EMPLOYEE_DELETE_UI_V1 -->\n        {% if finger.state == "active" and delete_authorized %}\n\n        {% if delete_operation %}\n        <p class="muted">\n            Maintenance operation:\n            {{ delete_operation|replace(\'_\',\' \')|title }}\n        </p>\n\n        {% elif delete_snapshot_id\n                and finger.fingerprint_id in delete_inventory %}\n\n        <details style="margin-top:12px;">\n            <summary style="color:#991b1b;cursor:pointer;\n                            font-weight:600;">\n                Delete Fingerprint {{ finger.slot }}\n            </summary>\n\n            <form method="post" style="margin-top:12px;">\n                <input type="hidden" name="action"\n                       value="delete_employee_fingerprint">\n                <input type="hidden" name="terminal_id"\n                       value="{{ terminal_id }}">\n                <input type="hidden" name="user_id"\n                       value="{{ user_id }}">\n                <input type="hidden" name="finger_slot"\n                       value="{{ finger.slot }}">\n                <input type="hidden" name="target_id"\n                       value="{{ finger.fingerprint_id }}">\n                <input type="hidden" name="snapshot_request_id"\n                       value="{{ delete_snapshot_id }}">\n                <input type="hidden" name="csrf"\n                       value="{{ delete_csrf }}">\n                <input type="hidden" name="wccr_admin_csrf"\n                       value="{{ wccr_admin_csrf }}">\n\n                <p class="muted">\n                    Only this fingerprint will be removed.\n                    The other fingerprint will not be deleted.\n                </p>\n\n                <label>\n                    <input type="checkbox"\n                           name="confirmed"\n                           value="yes" required>\n                    Confirm permanent deletion\n                </label>\n\n                <button type="submit"\n                        style="background:#a12626;">\n                    Delete Fingerprint {{ finger.slot }}\n                </button>\n            </form>\n        </details>\n\n        {% else %}\n\n        <!-- WCCR_EMPLOYEE_INVENTORY_REQUEST_UI_V1 -->\n\n        <details style="margin-top:12px;">\n            <summary style="color:#991b1b;cursor:pointer;\n                            font-weight:600;">\n                Delete Fingerprint {{ finger.slot }}\n            </summary>\n\n            {% if delete_snapshot_id %}\n\n            <p class="muted">\n                This fingerprint ID was not found in the\n                verified scanner inventory.\n                Deletion is blocked.\n            </p>\n\n            {% elif inventory_request_pending %}\n\n            <p class="notice" role="status">\n                Waiting for scanner inventory.\n                Keep the terminal online.\n            </p>\n\n            <p class="muted">\n                Refresh status to check whether the\n                terminal has completed the request.\n            </p>\n\n            {% elif inventory_request_available %}\n\n            <p class="muted">\n                Fresh scanner inventory is required\n                before this fingerprint can be deleted.\n            </p>\n\n            <form method="post" style="margin-top:12px;">\n                <input type="hidden" name="action"\n                       value="request_scanner_inventory">\n                <input type="hidden" name="terminal_id"\n                       value="{{ terminal_id }}">\n                <input type="hidden" name="user_id"\n                       value="{{ user_id }}">\n                <input type="hidden" name="csrf"\n                       value="{{ delete_csrf }}">\n                <input type="hidden" name="wccr_admin_csrf"\n                       value="{{ wccr_admin_csrf }}">\n\n                <button type="submit">\n                    Request Scanner Inventory\n                </button>\n            </form>\n\n            {% else %}\n\n            <p class="muted">\n                Inventory request service is not available.\n            </p>\n\n            {% endif %}\n        </details>\n\n        {% endif %}\n        {% endif %}\n\n    </div>\n\n    {% endfor %}\n</div>\n\n<div id="wccrFingerprintStatus"\nclass="status {{ status_class }}"\ndata-state="{{ status_class }}"\nrole="status" aria-live="polite">\n{{ status_label }}\n</div>\n\n{% if recovery_binding %}\n<div style="margin-top:16px;padding:14px;\n            border:1px solid #d1d5db;border-radius:8px;">\n\n    {% if recovery_pending %}\n\n    <strong>Waiting for Terminal</strong>\n\n    <p>The terminal is checking the scanner.\n       Keep the terminal online.</p>\n\n    {% else %}\n\n    <strong>Interrupted Registration</strong>\n\n    <p>Resolve the interrupted registration before\n       registering this employee again.</p>\n\n    <p>No physical fingerprint will be deleted.</p>\n\n    <form method="post">\n\n        <input type="hidden"\n               name="action"\n               value="resolve_recovery">\n\n        <input type="hidden"\n               name="terminal_id"\n               value="{{ terminal_id }}">\n\n        <input type="hidden"\n               name="user_id"\n               value="{{ user_id }}">\n\n        <input type="hidden"\n               name="binding_id"\n               value="{{ recovery_binding }}">\n\n        <input type="hidden"\n               name="csrf"\n               value="{{ recovery_base_csrf }}">\n\n        <input type="hidden"\n               name="recovery_csrf"\n               value="{{ recovery_csrf }}">\n\n        <button type="submit">\n            Resolve Recovery\n        </button>\n\n    \n        <input type="hidden" name="wccr_admin_csrf"\nvalue="{{ wccr_admin_csrf }}">\n</form>\n\n    {% endif %}\n\n</div>\n{% endif %}\n\n{% if can_register %}\n<form method="post" id="wccrRegisterForm">\n<input type="hidden" name="terminal_id"\nvalue="{{ terminal_id }}">\n<input type="hidden" name="user_id"\nvalue="{{ user_id }}">\n<input type="hidden" name="csrf"\nvalue="{{ csrf }}">\n<input type="hidden" name="wccr_admin_csrf"\nvalue="{{ wccr_admin_csrf }}">\n<!-- WCCR_FINGERPRINT_DUAL_CSRF_V1 -->\n<button type="submit"\nid="wccrRegisterButton">\nRegister Fingerprint {{ next_finger_slot }}\n</button>\n</form>\n<p class="muted">\nAsk the employee to follow the instructions on the terminal. {% if next_finger_slot == 2 %}Use a different finger from Fingerprint 1.{% endif %}\n</p>\n{% elif status_class == "waiting" %}\n<p>Waiting for the terminal to receive the registration request.</p>\n{% elif status_class == "enrolling" %}\n<p>Follow the fingerprint registration instructions on the terminal.</p>\n{% elif status_class == "recovery" %}\n<p>Registration was interrupted. Administrator assistance is required.</p>\n{% endif %}\n<a id="wccrRefreshStatus"\nhref="?terminal_id={{ terminal_id }}&amp;user_id={{ user_id }}">\nRefresh Status\n</a>\n</section>\n{% endif %}\n</main>\n<!-- WCCR_FINGERPRINT_UI_SIMPLE_V1 -->\n<script>\n(function () {\n    "use strict";\n\n    const form = document.getElementById(\n        "wccrSelectionForm"\n    );\n\n    const terminal = document.getElementById(\n        "terminal"\n    );\n\n    const employee = document.getElementById(\n        "employee"\n    );\n\n    const view = document.getElementById(\n        "wccrViewEmployee"\n    );\n\n    const refresh = document.getElementById(\n        "wccrRefreshStatus"\n    );\n\n    const registration = document.getElementById(\n        "wccrRegisterForm"\n    );\n\n    const registerButton = document.getElementById(\n        "wccrRegisterButton"\n    );\n\n    const status = document.getElementById(\n        "wccrFingerprintStatus"\n    );\n\n    let navigating = false;\n    let submitting = false;\n    let timer = null;\n\n    function cancelRefresh() {\n\n        if (timer !== null) {\n            window.clearTimeout(timer);\n            timer = null;\n        }\n    }\n\n    function openSelection(clearEmployee) {\n\n        if (navigating || submitting) return;\n\n        navigating = true;\n        cancelRefresh();\n\n        const url = new URL(\n            window.location.href\n        );\n\n        url.search = "";\n\n        url.searchParams.set(\n            "terminal_id",terminal.value\n        );\n\n        if (!clearEmployee && employee.value) {\n\n            url.searchParams.set(\n                "user_id",employee.value\n            );\n        }\n\n        window.location.assign(url.toString());\n    }\n\n    if (form && terminal && employee && view) {\n\n        terminal.addEventListener(\n            "change",\n            function () {\n                openSelection(true);\n            }\n        );\n\n        employee.addEventListener(\n            "change",\n            function () {\n                openSelection(false);\n            }\n        );\n\n        view.hidden = true;\n    }\n\n    if (registration && registerButton) {\n\n        registration.addEventListener(\n            "submit",\n            function (event) {\n\n                if (submitting || navigating) {\n                    event.preventDefault();\n                    return;\n                }\n\n                submitting = true;\n                cancelRefresh();\n\n                registerButton.disabled = true;\n\n                registerButton.textContent =\n                    "Starting registration...";\n            }\n        );\n    }\n\n    function scheduleRefresh() {\n\n        cancelRefresh();\n\n        if (\n            navigating ||\n            submitting ||\n            document.hidden ||\n            !status\n        ) {\n            return;\n        }\n\n        const state = status.dataset.state;\n\n        if (\n            state !== "waiting" &&\n            state !== "enrolling"\n        ) {\n            return;\n        }\n\n        timer = window.setTimeout(\n            function () {\n\n                if (\n                    !document.hidden &&\n                    !navigating &&\n                    !submitting\n                ) {\n                    window.location.reload();\n                }\n            },\n            3000\n        );\n    }\n\n    if (refresh && status) {\n\n        const state = status.dataset.state;\n\n        if (\n            state === "waiting" ||\n            state === "enrolling"\n        ) {\n            refresh.hidden = true;\n        }\n    }\n\n    document.addEventListener(\n        "visibilitychange",\n        scheduleRefresh\n    );\n\n    window.addEventListener(\n        "pagehide",\n        cancelRefresh\n    );\n\n    window.addEventListener(\n        "pageshow",\n        function (event) {\n\n            if (event.persisted) {\n                window.location.reload();\n            }\n        }\n    );\n\n    scheduleRefresh();\n\n})();\n</script>\n</body>\n</html>\n'

_WCCR_FINGERPRINT_PAGE_V1 = _WCCR_FINGERPRINT_PAGE_V1.replace('<body>\n<main>\n<header>\n<div>\n<h1>Fingerprint Terminals</h1>\n<p class="muted">Manage employee fingerprints.</p>\n\n<!-- WCCR_USER_FINGERPRINT_INTEGRATION_V1 -->\n<p style="margin:12px 0 0;">\n    <a href="/users"\n       style="font-size:14px;text-decoration:none;">\n        &larr; Back to User Management\n    </a>\n</p>\n</div>\n</header>\n<!-- WCCR_UNIFIED_TERMINAL_NAVIGATION_V1 -->\n<nav aria-label="Fingerprint terminal management" style="display:flex;gap:8px;flex-wrap:wrap;margin:20px 0;padding:8px;background:white;border:1px solid #e2e8f0;border-radius:12px;"><a href="/api/mobile/admin/v2/enrollment/devices#terminals" style="display:block;flex:1;min-width:100px;text-align:center;padding:14px 10px;border-radius:8px;font-size:14px;font-weight:600;text-decoration:none;background:#edf2f7;color:#334155;">Terminals</a><a href="/api/mobile/admin/v2/terminals/fingerprints?terminal_id={{ terminal_id or \'\' }}" aria-current="page" style="display:block;flex:1;min-width:100px;text-align:center;padding:14px 10px;border-radius:8px;font-size:14px;font-weight:600;text-decoration:none;background:#255c9e;color:white;">Employees</a><a href="/api/mobile/admin/v2/terminals/scanner-management?terminal_id={{ terminal_id or \'\' }}" style="display:block;flex:1;min-width:100px;text-align:center;padding:14px 10px;border-radius:8px;font-size:14px;font-weight:600;text-decoration:none;background:#edf2f7;color:#334155;">Maintenance</a></nav>\n\n\n{% if message %}\n<p class="notice" role="status">{{ message }}</p>\n{% endif %}\n\n<section class="panel">\n<form method="get" id="wccrSelectionForm">\n<div class="field">\n{% if terminals|length == 1 %}\n<label>Terminal</label>\n<div class="terminal-name">\n{{ terminals[0][1] }}\n</div>\n{% else %}\n<label for="terminal">Terminal</label>\n{% endif %}\n<select id="terminal"\nname="terminal_id" required\n{% if terminals|length == 1 %}hidden{% endif %}>\n{% for terminal in terminals %}\n<option value="{{ terminal[0] }}"\n{% if terminal[0] == terminal_id %}selected{% endif %}>\n{{ terminal[1] }}\n</option>\n{% endfor %}\n</select>\n</div>\n\n<div class="field">\n<label for="employee">Employee</label>\n<select id="employee" name="user_id" required>\n<option value="">Select employee</option>\n{% for employee in employees %}\n<option value="{{ employee[0] }}"\n{% if employee[0] == user_id %}selected{% endif %}>\n{{ employee[1] }}\n</option>\n{% endfor %}\n</select>\n</div>\n<button type="submit"\nid="wccrViewEmployee">\nView Employee\n</button>\n</form>\n</section>\n\n{% if selected %}\n<section class="panel">\n<h2>{{ selected }}</h2>\n\n<div style="margin:20px 0;">\n    <div style="display:flex;justify-content:space-between;\n                align-items:center;gap:12px;">\n        <strong>Employee Fingerprints</strong>\n        <span class="muted">\n            {{ registered_count }} of 2 registered\n        </span>\n    </div>\n\n    <div style="height:7px;background:#e2e8f0;\n                border-radius:8px;margin:12px 0 18px;\n                overflow:hidden;">\n        <div style="height:7px;background:#198754;\n                    width:{{ registered_count * 50 }}%;">\n        </div>\n    </div>\n\n    {% for finger in fingerprint_slots %}\n\n    <div style="border:1px solid #dce3ed;\n                border-radius:10px;padding:16px;\n                margin-bottom:12px;">\n\n        <div style="display:flex;align-items:center;\n                    justify-content:space-between;gap:12px;">\n\n            <strong>Fingerprint {{ finger.slot }}</strong>\n\n            {% if finger.state == "active" %}\n                <span style="color:#176b39;font-weight:600;">\n                    Registered\n                </span>\n            {% elif finger.state == "pending" %}\n                <span style="color:#865800;">\n                    Registration in progress\n                </span>\n            {% elif finger.state == "recovery_required" %}\n                <span style="color:#991b1b;">\n                    Recovery required\n                </span>\n            {% elif finger.state == "unverified" %}\n                <span style="color:#991b1b;">\n                    Verification required\n                </span>\n            {% else %}\n                <span class="muted">Not registered</span>\n            {% endif %}\n\n        </div>\n\n        {% if finger.fingerprint_id is not none %}\n        <p class="muted" style="margin:8px 0 0;">\n            Fingerprint ID: {{ finger.fingerprint_id }}\n        </p>\n        {% endif %}\n\n        <!-- WCCR_EMPLOYEE_DELETE_UI_V1 -->\n        {% if finger.state == "active" and delete_authorized %}\n\n        {% if delete_operation %}\n        <p class="muted">\n            Maintenance operation:\n            {{ delete_operation|replace(\'_\',\' \')|title }}\n        </p>\n\n        {% elif delete_snapshot_id\n                and finger.fingerprint_id in delete_inventory %}\n\n        <details style="margin-top:12px;">\n            <summary style="color:#991b1b;cursor:pointer;\n                            font-weight:600;">\n                Delete Fingerprint {{ finger.slot }}\n            </summary>\n\n            <form method="post" style="margin-top:12px;">\n                <input type="hidden" name="action"\n                       value="delete_employee_fingerprint">\n                <input type="hidden" name="terminal_id"\n                       value="{{ terminal_id }}">\n                <input type="hidden" name="user_id"\n                       value="{{ user_id }}">\n                <input type="hidden" name="finger_slot"\n                       value="{{ finger.slot }}">\n                <input type="hidden" name="target_id"\n                       value="{{ finger.fingerprint_id }}">\n                <input type="hidden" name="snapshot_request_id"\n                       value="{{ delete_snapshot_id }}">\n                <input type="hidden" name="csrf"\n                       value="{{ delete_csrf }}">\n                <input type="hidden" name="wccr_admin_csrf"\n                       value="{{ wccr_admin_csrf }}">\n\n                <p class="muted">\n                    Only this fingerprint will be removed.\n                    The other fingerprint will not be deleted.\n                </p>\n\n                <label>\n                    <input type="checkbox"\n                           name="confirmed"\n                           value="yes" required>\n                    Confirm permanent deletion\n                </label>\n\n                <button type="submit"\n                        style="background:#a12626;">\n                    Delete Fingerprint {{ finger.slot }}\n                </button>\n            </form>\n        </details>\n\n        {% else %}\n\n        <!-- WCCR_EMPLOYEE_INVENTORY_REQUEST_UI_V1 -->\n\n        <details style="margin-top:12px;">\n            <summary style="color:#991b1b;cursor:pointer;\n                            font-weight:600;">\n                Delete Fingerprint {{ finger.slot }}\n            </summary>\n\n            {% if delete_snapshot_id %}\n\n            <p class="muted">\n                This fingerprint ID was not found in the\n                verified scanner inventory.\n                Deletion is blocked.\n            </p>\n\n            {% elif inventory_request_pending %}\n\n            <p class="notice" role="status">\n                Waiting for scanner inventory.\n                Keep the terminal online.\n            </p>\n\n            <p class="muted">\n                Refresh status to check whether the\n                terminal has completed the request.\n            </p>\n\n            {% elif inventory_request_available %}\n\n            <p class="muted">\n                Fresh scanner inventory is required\n                before this fingerprint can be deleted.\n            </p>\n\n            <form method="post" style="margin-top:12px;">\n                <input type="hidden" name="action"\n                       value="request_scanner_inventory">\n                <input type="hidden" name="terminal_id"\n                       value="{{ terminal_id }}">\n                <input type="hidden" name="user_id"\n                       value="{{ user_id }}">\n                <input type="hidden" name="csrf"\n                       value="{{ delete_csrf }}">\n                <input type="hidden" name="wccr_admin_csrf"\n                       value="{{ wccr_admin_csrf }}">\n\n                <button type="submit">\n                    Request Scanner Inventory\n                </button>\n            </form>\n\n            {% else %}\n\n            <p class="muted">\n                Inventory request service is not available.\n            </p>\n\n            {% endif %}\n        </details>\n\n        {% endif %}\n        {% endif %}\n\n    </div>\n\n    {% endfor %}\n</div>\n\n<div id="wccrFingerprintStatus"\nclass="status {{ status_class }}"\ndata-state="{{ status_class }}"\nrole="status" aria-live="polite">\n{{ status_label }}\n</div>\n\n{% if recovery_binding %}\n<div style="margin-top:16px;padding:14px;\n            border:1px solid #d1d5db;border-radius:8px;">\n\n    {% if recovery_pending %}\n\n    <strong>Waiting for Terminal</strong>\n\n    <p>The terminal is checking the scanner.\n       Keep the terminal online.</p>\n\n    {% else %}\n\n    <strong>Interrupted Registration</strong>\n\n    <p>Resolve the interrupted registration before\n       registering this employee again.</p>\n\n    <p>No physical fingerprint will be deleted.</p>\n\n    <form method="post">\n\n        <input type="hidden"\n               name="action"\n               value="resolve_recovery">\n\n        <input type="hidden"\n               name="terminal_id"\n               value="{{ terminal_id }}">\n\n        <input type="hidden"\n               name="user_id"\n               value="{{ user_id }}">\n\n        <input type="hidden"\n               name="binding_id"\n               value="{{ recovery_binding }}">\n\n        <input type="hidden"\n               name="csrf"\n               value="{{ recovery_base_csrf }}">\n\n        <input type="hidden"\n               name="recovery_csrf"\n               value="{{ recovery_csrf }}">\n\n        <button type="submit">\n            Resolve Recovery\n        </button>\n\n    \n        <input type="hidden" name="wccr_admin_csrf"\nvalue="{{ wccr_admin_csrf }}">\n</form>\n\n    {% endif %}\n\n</div>\n{% endif %}\n\n{% if can_register %}\n<form method="post" id="wccrRegisterForm">\n<input type="hidden" name="terminal_id"\nvalue="{{ terminal_id }}">\n<input type="hidden" name="user_id"\nvalue="{{ user_id }}">\n<input type="hidden" name="csrf"\nvalue="{{ csrf }}">\n<input type="hidden" name="wccr_admin_csrf"\nvalue="{{ wccr_admin_csrf }}">\n<!-- WCCR_FINGERPRINT_DUAL_CSRF_V1 -->\n<button type="submit"\nid="wccrRegisterButton">\nRegister Fingerprint {{ next_finger_slot }}\n</button>\n</form>\n<p class="muted">\nAsk the employee to follow the instructions on the terminal. {% if next_finger_slot == 2 %}Use a different finger from Fingerprint 1.{% endif %}\n</p>\n{% elif status_class == "waiting" %}\n<p>Waiting for the terminal to receive the registration request.</p>\n{% elif status_class == "enrolling" %}\n<p>Follow the fingerprint registration instructions on the terminal.</p>\n{% elif status_class == "recovery" %}\n<p>Registration was interrupted. Administrator assistance is required.</p>\n{% endif %}\n<a id="wccrRefreshStatus"\nhref="?terminal_id={{ terminal_id }}&amp;user_id={{ user_id }}">\nRefresh Status\n</a>\n</section>\n{% endif %}\n</main>\n<!-- WCCR_FINGERPRINT_UI_SIMPLE_V1 -->\n<script>\n(function () {\n    "use strict";\n\n    const form = document.getElementById(\n        "wccrSelectionForm"\n    );\n\n    const terminal = document.getElementById(\n        "terminal"\n    );\n\n    const employee = document.getElementById(\n        "employee"\n    );\n\n    const view = document.getElementById(\n        "wccrViewEmployee"\n    );\n\n    const refresh = document.getElementById(\n        "wccrRefreshStatus"\n    );\n\n    const registration = document.getElementById(\n        "wccrRegisterForm"\n    );\n\n    const registerButton = document.getElementById(\n        "wccrRegisterButton"\n    );\n\n    const status = document.getElementById(\n        "wccrFingerprintStatus"\n    );\n\n    let navigating = false;\n    let submitting = false;\n    let timer = null;\n\n    function cancelRefresh() {\n\n        if (timer !== null) {\n            window.clearTimeout(timer);\n            timer = null;\n        }\n    }\n\n    function openSelection(clearEmployee) {\n\n        if (navigating || submitting) return;\n\n        navigating = true;\n        cancelRefresh();\n\n        const url = new URL(\n            window.location.href\n        );\n\n        url.search = "";\n\n        url.searchParams.set(\n            "terminal_id",terminal.value\n        );\n\n        if (!clearEmployee && employee.value) {\n\n            url.searchParams.set(\n                "user_id",employee.value\n            );\n        }\n\n        window.location.assign(url.toString());\n    }\n\n    if (form && terminal && employee && view) {\n\n        terminal.addEventListener(\n            "change",\n            function () {\n                openSelection(true);\n            }\n        );\n\n        employee.addEventListener(\n            "change",\n            function () {\n                openSelection(false);\n            }\n        );\n\n        view.hidden = true;\n    }\n\n    if (registration && registerButton) {\n\n        registration.addEventListener(\n            "submit",\n            function (event) {\n\n                if (submitting || navigating) {\n                    event.preventDefault();\n                    return;\n                }\n\n                submitting = true;\n                cancelRefresh();\n\n                registerButton.disabled = true;\n\n                registerButton.textContent =\n                    "Starting registration...";\n            }\n        );\n    }\n\n    function scheduleRefresh() {\n\n        cancelRefresh();\n\n        if (\n            navigating ||\n            submitting ||\n            document.hidden ||\n            !status\n        ) {\n            return;\n        }\n\n        const state = status.dataset.state;\n\n        if (\n            state !== "waiting" &&\n            state !== "enrolling"\n        ) {\n            return;\n        }\n\n        timer = window.setTimeout(\n            function () {\n\n                if (\n                    !document.hidden &&\n                    !navigating &&\n                    !submitting\n                ) {\n                    window.location.reload();\n                }\n            },\n            3000\n        );\n    }\n\n    if (refresh && status) {\n\n        const state = status.dataset.state;\n\n        if (\n            state === "waiting" ||\n            state === "enrolling"\n        ) {\n            refresh.hidden = true;\n        }\n    }\n\n    document.addEventListener(\n        "visibilitychange",\n        scheduleRefresh\n    );\n\n    window.addEventListener(\n        "pagehide",\n        cancelRefresh\n    );\n\n    window.addEventListener(\n        "pageshow",\n        function (event) {\n\n            if (event.persisted) {\n                window.location.reload();\n            }\n        }\n    );\n\n    scheduleRefresh();\n\n})();\n</script>\n</body>', '<body><div data-wccr-status-root="1">\n<main>\n<header>\n<div>\n<h1>Fingerprint Terminals</h1>\n<p class="muted">Manage employee fingerprints.</p>\n\n<!-- WCCR_USER_FINGERPRINT_INTEGRATION_V1 -->\n<p style="margin:12px 0 0;">\n    <a href="/users"\n       style="font-size:14px;text-decoration:none;">\n        &larr; Back to User Management\n    </a>\n</p>\n</div>\n</header>\n<!-- WCCR_UNIFIED_TERMINAL_NAVIGATION_V1 -->\n<nav aria-label="Fingerprint terminal management" style="display:flex;gap:8px;flex-wrap:wrap;margin:20px 0;padding:8px;background:white;border:1px solid #e2e8f0;border-radius:12px;"><a href="/api/mobile/admin/v2/enrollment/devices#terminals" style="display:block;flex:1;min-width:100px;text-align:center;padding:14px 10px;border-radius:8px;font-size:14px;font-weight:600;text-decoration:none;background:#edf2f7;color:#334155;">Terminals</a><a href="/api/mobile/admin/v2/terminals/fingerprints?terminal_id={{ terminal_id or \'\' }}" aria-current="page" style="display:block;flex:1;min-width:100px;text-align:center;padding:14px 10px;border-radius:8px;font-size:14px;font-weight:600;text-decoration:none;background:#255c9e;color:white;">Employees</a><a href="/api/mobile/admin/v2/terminals/scanner-management?terminal_id={{ terminal_id or \'\' }}" style="display:block;flex:1;min-width:100px;text-align:center;padding:14px 10px;border-radius:8px;font-size:14px;font-weight:600;text-decoration:none;background:#edf2f7;color:#334155;">Maintenance</a></nav>\n\n\n{% if message %}\n<p class="notice" role="status">{{ message }}</p>\n{% endif %}\n\n<section class="panel">\n<form method="get" id="wccrSelectionForm">\n<div class="field">\n{% if terminals|length == 1 %}\n<label>Terminal</label>\n<div class="terminal-name">\n{{ terminals[0][1] }}\n</div>\n{% else %}\n<label for="terminal">Terminal</label>\n{% endif %}\n<select id="terminal"\nname="terminal_id" required\n{% if terminals|length == 1 %}hidden{% endif %}>\n{% for terminal in terminals %}\n<option value="{{ terminal[0] }}"\n{% if terminal[0] == terminal_id %}selected{% endif %}>\n{{ terminal[1] }}\n</option>\n{% endfor %}\n</select>\n</div>\n\n<div class="field">\n<label for="employee">Employee</label>\n<select id="employee" name="user_id" required>\n<option value="">Select employee</option>\n{% for employee in employees %}\n<option value="{{ employee[0] }}"\n{% if employee[0] == user_id %}selected{% endif %}>\n{{ employee[1] }}\n</option>\n{% endfor %}\n</select>\n</div>\n<button type="submit"\nid="wccrViewEmployee">\nView Employee\n</button>\n</form>\n</section>\n\n{% if selected %}\n<section class="panel">\n<h2>{{ selected }}</h2>\n\n<div style="margin:20px 0;">\n    <div style="display:flex;justify-content:space-between;\n                align-items:center;gap:12px;">\n        <strong>Employee Fingerprints</strong>\n        <span class="muted">\n            {{ registered_count }} of 2 registered\n        </span>\n    </div>\n\n    <div style="height:7px;background:#e2e8f0;\n                border-radius:8px;margin:12px 0 18px;\n                overflow:hidden;">\n        <div style="height:7px;background:#198754;\n                    width:{{ registered_count * 50 }}%;">\n        </div>\n    </div>\n\n    {% for finger in fingerprint_slots %}\n\n    <div style="border:1px solid #dce3ed;\n                border-radius:10px;padding:16px;\n                margin-bottom:12px;">\n\n        <div style="display:flex;align-items:center;\n                    justify-content:space-between;gap:12px;">\n\n            <strong>Fingerprint {{ finger.slot }}</strong>\n\n            {% if finger.state == "active" %}\n                <span style="color:#176b39;font-weight:600;">\n                    Registered\n                </span>\n            {% elif finger.state == "pending" %}\n                <span style="color:#865800;">\n                    Registration in progress\n                </span>\n            {% elif finger.state == "recovery_required" %}\n                <span style="color:#991b1b;">\n                    Recovery required\n                </span>\n            {% elif finger.state == "unverified" %}\n                <span style="color:#991b1b;">\n                    Verification required\n                </span>\n            {% else %}\n                <span class="muted">Not registered</span>\n            {% endif %}\n\n        </div>\n\n        {% if finger.fingerprint_id is not none %}\n        <p class="muted" style="margin:8px 0 0;">\n            Fingerprint ID: {{ finger.fingerprint_id }}\n        </p>\n        {% endif %}\n\n        <!-- WCCR_EMPLOYEE_DELETE_UI_V1 -->\n        {% if finger.state == "active" and delete_authorized %}\n\n        {% if delete_operation %}\n        <p class="muted">\n            Maintenance operation:\n            {{ delete_operation|replace(\'_\',\' \')|title }}\n        </p>\n\n        {% elif delete_snapshot_id\n                and finger.fingerprint_id in delete_inventory %}\n\n        <details style="margin-top:12px;">\n            <summary style="color:#991b1b;cursor:pointer;\n                            font-weight:600;">\n                Delete Fingerprint {{ finger.slot }}\n            </summary>\n\n            <form method="post" style="margin-top:12px;">\n                <input type="hidden" name="action"\n                       value="delete_employee_fingerprint">\n                <input type="hidden" name="terminal_id"\n                       value="{{ terminal_id }}">\n                <input type="hidden" name="user_id"\n                       value="{{ user_id }}">\n                <input type="hidden" name="finger_slot"\n                       value="{{ finger.slot }}">\n                <input type="hidden" name="target_id"\n                       value="{{ finger.fingerprint_id }}">\n                <input type="hidden" name="snapshot_request_id"\n                       value="{{ delete_snapshot_id }}">\n                <input type="hidden" name="csrf"\n                       value="{{ delete_csrf }}">\n                <input type="hidden" name="wccr_admin_csrf"\n                       value="{{ wccr_admin_csrf }}">\n\n                <p class="muted">\n                    Only this fingerprint will be removed.\n                    The other fingerprint will not be deleted.\n                </p>\n\n                <label>\n                    <input type="checkbox"\n                           name="confirmed"\n                           value="yes" required>\n                    Confirm permanent deletion\n                </label>\n\n                <button type="submit"\n                        style="background:#a12626;">\n                    Delete Fingerprint {{ finger.slot }}\n                </button>\n            </form>\n        </details>\n\n        {% else %}\n\n        <!-- WCCR_EMPLOYEE_INVENTORY_REQUEST_UI_V1 -->\n\n        <details style="margin-top:12px;">\n            <summary style="color:#991b1b;cursor:pointer;\n                            font-weight:600;">\n                Delete Fingerprint {{ finger.slot }}\n            </summary>\n\n            {% if delete_snapshot_id %}\n\n            <p class="muted">\n                This fingerprint ID was not found in the\n                verified scanner inventory.\n                Deletion is blocked.\n            </p>\n\n            {% elif inventory_request_pending %}\n\n            <p class="notice" role="status">\n                Waiting for scanner inventory.\n                Keep the terminal online.\n            </p>\n\n            <p class="muted">\n                Refresh status to check whether the\n                terminal has completed the request.\n            </p>\n\n            {% elif inventory_request_available %}\n\n            <p class="muted">\n                Fresh scanner inventory is required\n                before this fingerprint can be deleted.\n            </p>\n\n            <form method="post" style="margin-top:12px;">\n                <input type="hidden" name="action"\n                       value="request_scanner_inventory">\n                <input type="hidden" name="terminal_id"\n                       value="{{ terminal_id }}">\n                <input type="hidden" name="user_id"\n                       value="{{ user_id }}">\n                <input type="hidden" name="csrf"\n                       value="{{ delete_csrf }}">\n                <input type="hidden" name="wccr_admin_csrf"\n                       value="{{ wccr_admin_csrf }}">\n\n                <button type="submit">\n                    Request Scanner Inventory\n                </button>\n            </form>\n\n            {% else %}\n\n            <p class="muted">\n                Inventory request service is not available.\n            </p>\n\n            {% endif %}\n        </details>\n\n        {% endif %}\n        {% endif %}\n\n    </div>\n\n    {% endfor %}\n</div>\n\n<div id="wccrFingerprintStatus"\nclass="status {{ status_class }}"\ndata-state="{{ status_class }}"\nrole="status" aria-live="polite">\n{{ status_label }}\n</div>\n\n{% if recovery_binding %}\n<div style="margin-top:16px;padding:14px;\n            border:1px solid #d1d5db;border-radius:8px;">\n\n    {% if recovery_pending %}\n\n    <strong>Waiting for Terminal</strong>\n\n    <p>The terminal is checking the scanner.\n       Keep the terminal online.</p>\n\n    {% else %}\n\n    <strong>Interrupted Registration</strong>\n\n    <p>Resolve the interrupted registration before\n       registering this employee again.</p>\n\n    <p>No physical fingerprint will be deleted.</p>\n\n    <form method="post">\n\n        <input type="hidden"\n               name="action"\n               value="resolve_recovery">\n\n        <input type="hidden"\n               name="terminal_id"\n               value="{{ terminal_id }}">\n\n        <input type="hidden"\n               name="user_id"\n               value="{{ user_id }}">\n\n        <input type="hidden"\n               name="binding_id"\n               value="{{ recovery_binding }}">\n\n        <input type="hidden"\n               name="csrf"\n               value="{{ recovery_base_csrf }}">\n\n        <input type="hidden"\n               name="recovery_csrf"\n               value="{{ recovery_csrf }}">\n\n        <button type="submit">\n            Resolve Recovery\n        </button>\n\n    \n        <input type="hidden" name="wccr_admin_csrf"\nvalue="{{ wccr_admin_csrf }}">\n</form>\n\n    {% endif %}\n\n</div>\n{% endif %}\n\n{% if can_register %}\n<form method="post" id="wccrRegisterForm">\n<input type="hidden" name="terminal_id"\nvalue="{{ terminal_id }}">\n<input type="hidden" name="user_id"\nvalue="{{ user_id }}">\n<input type="hidden" name="csrf"\nvalue="{{ csrf }}">\n<input type="hidden" name="wccr_admin_csrf"\nvalue="{{ wccr_admin_csrf }}">\n<!-- WCCR_FINGERPRINT_DUAL_CSRF_V1 -->\n<button type="submit"\nid="wccrRegisterButton">\nRegister Fingerprint {{ next_finger_slot }}\n</button>\n</form>\n<p class="muted">\nAsk the employee to follow the instructions on the terminal. {% if next_finger_slot == 2 %}Use a different finger from Fingerprint 1.{% endif %}\n</p>\n{% elif status_class == "waiting" %}\n<p>Waiting for the terminal to receive the registration request.</p>\n{% elif status_class == "enrolling" %}\n<p>Follow the fingerprint registration instructions on the terminal.</p>\n{% elif status_class == "recovery" %}\n<p>Registration was interrupted. Administrator assistance is required.</p>\n{% endif %}\n<a id="wccrRefreshStatus"\nhref="?terminal_id={{ terminal_id }}&amp;user_id={{ user_id }}">\nRefresh Status\n</a>\n</section>\n{% endif %}\n</main>\n<!-- WCCR_FINGERPRINT_UI_SIMPLE_V1 -->\n\n</div><script>\n(function () {\n    "use strict";\n\n    const form = document.getElementById(\n        "wccrSelectionForm"\n    );\n\n    const terminal = document.getElementById(\n        "terminal"\n    );\n\n    const employee = document.getElementById(\n        "employee"\n    );\n\n    const view = document.getElementById(\n        "wccrViewEmployee"\n    );\n\n    const refresh = document.getElementById(\n        "wccrRefreshStatus"\n    );\n\n    const registration = document.getElementById(\n        "wccrRegisterForm"\n    );\n\n    const registerButton = document.getElementById(\n        "wccrRegisterButton"\n    );\n\n    const status = document.getElementById(\n        "wccrFingerprintStatus"\n    );\n\n    let navigating = false;\n    let submitting = false;\n    let timer = null;\n\n    function cancelRefresh() {\n\n        if (timer !== null) {\n            window.clearTimeout(timer);\n            timer = null;\n        }\n    }\n\n    function openSelection(clearEmployee) {\n\n        if (navigating || submitting) return;\n\n        navigating = true;\n        cancelRefresh();\n\n        const url = new URL(\n            window.location.href\n        );\n\n        url.search = "";\n\n        url.searchParams.set(\n            "terminal_id",terminal.value\n        );\n\n        if (!clearEmployee && employee.value) {\n\n            url.searchParams.set(\n                "user_id",employee.value\n            );\n        }\n\n        window.location.assign(url.toString());\n    }\n\n    if (form && terminal && employee && view) {\n\n        terminal.addEventListener(\n            "change",\n            function () {\n                openSelection(true);\n            }\n        );\n\n        employee.addEventListener(\n            "change",\n            function () {\n                openSelection(false);\n            }\n        );\n\n        view.hidden = true;\n    }\n\n    if (registration && registerButton) {\n\n        registration.addEventListener(\n            "submit",\n            function (event) {\n\n                if (submitting || navigating) {\n                    event.preventDefault();\n                    return;\n                }\n\n                submitting = true;\n                cancelRefresh();\n\n                registerButton.disabled = true;\n\n                registerButton.textContent =\n                    "Starting registration...";\n            }\n        );\n    }\n\n    function scheduleRefresh() {\n\n        cancelRefresh();\n\n        if (\n            navigating ||\n            submitting ||\n            document.hidden ||\n            !status\n        ) {\n            return;\n        }\n\n        const state = status.dataset.state;\n\n        if (\n            state !== "waiting" &&\n            state !== "enrolling"\n        ) {\n            return;\n        }\n\n        timer = window.setTimeout(\n            function () {\n\n                if (\n                    !document.hidden &&\n                    !navigating &&\n                    !submitting\n                ) {\n                    window.location.reload();\n                }\n            },\n            3000\n        );\n    }\n\n    if (refresh && status) {\n\n        const state = status.dataset.state;\n\n        if (\n            state === "waiting" ||\n            state === "enrolling"\n        ) {\n            refresh.hidden = true;\n        }\n    }\n\n    document.addEventListener(\n        "visibilitychange",\n        scheduleRefresh\n    );\n\n    window.addEventListener(\n        "pagehide",\n        cancelRefresh\n    );\n\n    window.addEventListener(\n        "pageshow",\n        function (event) {\n\n            if (event.persisted) {\n                window.location.reload();\n            }\n        }\n    );\n\n    scheduleRefresh();\n\n})();\n</script></body>', 1)

_WCCR_FINGERPRINT_PAGE_V1 = _WCCR_FINGERPRINT_PAGE_V1.replace('</body>', '\n{% if wccr_operation_poll %}\n<div data-wccr-operation-poll="1" style="padding:10px;text-align:center;color:#555;">Operation in progress. Status updates automatically.</div>\n<script>(function () {\n    "use strict";\n\n    // WCCR_BACKGROUND_STATUS_UI_V1\n\n    var submitting = false;\n    var running = false;\n    var stopped = false;\n    var revision = 0;\n\n    document.addEventListener("submit", function () {\n        submitting = true;\n        stopped = true;\n        revision++;\n    });\n\n    document.addEventListener("input", function () {\n        revision++;\n    });\n\n    document.addEventListener("change", function () {\n        revision++;\n    });\n\n    document.addEventListener("click", function () {\n        revision++;\n    });\n\n    function interacting() {\n        return submitting\n            || document.hidden\n            || document.querySelector("details[open]") !== null\n            || document.querySelector(\n                \'input[type="checkbox"]:checked\'\n            ) !== null\n            || (\n                document.activeElement\n                && document.activeElement.matches(\n                    "input,select,textarea,button,summary"\n                )\n            );\n    }\n\n    function schedule() {\n        if (!stopped) {\n            window.setTimeout(poll, 2000);\n        }\n    }\n\n    async function poll() {\n        if (stopped) {\n            return;\n        }\n\n        if (running || interacting()) {\n            schedule();\n            return;\n        }\n\n        running = true;\n        var currentRevision = revision;\n\n        try {\n            var response = await fetch(\n                window.location.href,\n                {\n                    method: "GET",\n                    credentials: "same-origin",\n                    cache: "no-store",\n                    redirect: "error"\n                }\n            );\n\n            if (!response.ok) {\n                return;\n            }\n\n            var contentType =\n                response.headers.get("content-type") || "";\n\n            if (!contentType.includes("text/html")) {\n                return;\n            }\n\n            var html = await response.text();\n\n            var next = new DOMParser().parseFromString(\n                html, "text/html"\n            );\n\n            if (\n                stopped\n                || interacting()\n                || revision !== currentRevision\n            ) {\n                return;\n            }\n\n            var currentRoot = document.querySelector(\n                "[data-wccr-status-root]"\n            );\n\n            var nextRoot = next.querySelector(\n                "[data-wccr-status-root]"\n            );\n\n            if (!currentRoot || !nextRoot) {\n                stopped = true;\n                return;\n            }\n\n            if (\n                currentRoot.innerHTML\n                !== nextRoot.innerHTML\n            ) {\n                currentRoot.replaceWith(\n                    document.importNode(nextRoot, true)\n                );\n            }\n\n            if (!next.querySelector(\n                "[data-wccr-operation-poll]"\n            )) {\n                stopped = true;\n            }\n\n        } catch (error) {\n            // Network errors never submit forms\n            // or initiate destructive operations.\n        } finally {\n            running = false;\n            schedule();\n        }\n    }\n\n    schedule();\n})();</script>\n{% endif %}\n</body>', 1)

_WCCR_FINGERPRINT_PAGE_V1 = _WCCR_FINGERPRINT_PAGE_V1.replace('<details style="margin-top:12px;">\n            <summary style="color:#991b1b;cursor:pointer;\n                            font-weight:600;">\n                Delete Fingerprint {{ finger.slot }}\n            </summary>\n\n            <form method="post" style="margin-top:12px;">\n                <input type="hidden" name="action"\n                       value="delete_employee_fingerprint">\n                <input type="hidden" name="terminal_id"\n                       value="{{ terminal_id }}">\n                <input type="hidden" name="user_id"\n                       value="{{ user_id }}">\n                <input type="hidden" name="finger_slot"\n                       value="{{ finger.slot }}">\n                <input type="hidden" name="target_id"\n                       value="{{ finger.fingerprint_id }}">\n                <input type="hidden" name="snapshot_request_id"\n                       value="{{ delete_snapshot_id }}">\n                <input type="hidden" name="csrf"\n                       value="{{ delete_csrf }}">\n                <input type="hidden" name="wccr_admin_csrf"\n                       value="{{ wccr_admin_csrf }}">\n\n                <p class="muted">\n                    Only this fingerprint will be removed.\n                    The other fingerprint will not be deleted.\n                </p>\n\n                <label>\n                    <input type="checkbox"\n                           name="confirmed"\n                           value="yes" required>\n                    Confirm permanent deletion\n                </label>\n\n                <button type="submit"\n                        style="background:#a12626;">\n                    Delete Fingerprint {{ finger.slot }}\n                </button>\n            </form>\n        </details>', '<details style="margin-top:12px;">\n            <summary style="color:#991b1b;cursor:pointer;\n                            font-weight:600;">\n                Delete Fingerprint {{ finger.slot }}\n            </summary>\n\n            <form method="post" style="margin-top:12px;">\n                <input type="hidden" name="action"\n                       value="delete_employee_fingerprint">\n                <input type="hidden" name="terminal_id"\n                       value="{{ terminal_id }}">\n                <input type="hidden" name="user_id"\n                       value="{{ user_id }}">\n                <input type="hidden" name="finger_slot"\n                       value="{{ finger.slot }}">\n                <input type="hidden" name="target_id"\n                       value="{{ finger.fingerprint_id }}">\n                <input type="hidden" name="binding_id"\n                       value="{{ automatic_delete_bindings[finger.slot] }}">\n                <input type="hidden" name="csrf"\n                       value="{{ delete_csrf }}">\n                <input type="hidden" name="wccr_admin_csrf"\n                       value="{{ wccr_admin_csrf }}">\n\n                <p class="muted">\n                    Scanner inventory will be checked automatically.\n                    The other fingerprint will not be deleted.\n                </p>\n\n                <label>\n                    <input type="checkbox"\n                           name="confirmed"\n                           value="yes" required>\n                    Confirm permanent deletion\n                </label>\n\n                <button type="submit"\n                        style="background:#a12626;">\n                    Delete Fingerprint {{ finger.slot }}\n                </button>\n            </form>\n        </details>', 1)

_WCCR_FINGERPRINT_PAGE_V1 = _WCCR_FINGERPRINT_PAGE_V1.replace('{% elif delete_snapshot_id\n                and finger.fingerprint_id in delete_inventory %}', '{% elif finger.slot in automatic_delete_bindings %}', 1)

_WCCR_FINGERPRINT_PAGE_V1 = _WCCR_FINGERPRINT_PAGE_V1.replace('<div id="wccrFingerprintStatus"', '\n{% if automatic_delete_result %}\n<p role="status" aria-live="polite">\n    {{ automatic_delete_result }}\n</p>\n{% endif %}\n<div id="wccrFingerprintStatus"', 1)

_WCCR_FINGERPRINT_PAGE_V1 = _WCCR_FINGERPRINT_PAGE_V1.replace('<script>\n(function () {\n    "use strict";\n\n    const form = document.getElementById(\n        "wccrSelectionForm"\n    );\n\n    const terminal = document.getElementById(\n        "terminal"\n    );\n\n    const employee = document.getElementById(\n        "employee"\n    );\n\n    const view = document.getElementById(\n        "wccrViewEmployee"\n    );\n\n    const refresh = document.getElementById(\n        "wccrRefreshStatus"\n    );\n\n    const registration = document.getElementById(\n        "wccrRegisterForm"\n    );\n\n    const registerButton = document.getElementById(\n        "wccrRegisterButton"\n    );\n\n    const status = document.getElementById(\n        "wccrFingerprintStatus"\n    );\n\n    let navigating = false;\n    let submitting = false;\n    let timer = null;\n\n    function cancelRefresh() {\n\n        if (timer !== null) {\n            window.clearTimeout(timer);\n            timer = null;\n        }\n    }\n\n    function openSelection(clearEmployee) {\n\n        if (navigating || submitting) return;\n\n        navigating = true;\n        cancelRefresh();\n\n        const url = new URL(\n            window.location.href\n        );\n\n        url.search = "";\n\n        url.searchParams.set(\n            "terminal_id",terminal.value\n        );\n\n        if (!clearEmployee && employee.value) {\n\n            url.searchParams.set(\n                "user_id",employee.value\n            );\n        }\n\n        window.location.assign(url.toString());\n    }\n\n    if (form && terminal && employee && view) {\n\n        terminal.addEventListener(\n            "change",\n            function () {\n                openSelection(true);\n            }\n        );\n\n        employee.addEventListener(\n            "change",\n            function () {\n                openSelection(false);\n            }\n        );\n\n        view.hidden = true;\n    }\n\n    if (registration && registerButton) {\n\n        registration.addEventListener(\n            "submit",\n            function (event) {\n\n                if (submitting || navigating) {\n                    event.preventDefault();\n                    return;\n                }\n\n                submitting = true;\n                cancelRefresh();\n\n                registerButton.disabled = true;\n\n                registerButton.textContent =\n                    "Starting registration...";\n            }\n        );\n    }\n\n    function scheduleRefresh() {\n\n        cancelRefresh();\n\n        if (\n            navigating ||\n            submitting ||\n            document.hidden ||\n            !status\n        ) {\n            return;\n        }\n\n        const state = status.dataset.state;\n\n        if (\n            state !== "waiting" &&\n            state !== "enrolling"\n        ) {\n            return;\n        }\n\n        timer = window.setTimeout(\n            function () {\n\n                if (\n                    !document.hidden &&\n                    !navigating &&\n                    !submitting\n                ) {\n                    window.location.reload();\n                }\n            },\n            3000\n        );\n    }\n\n    if (refresh && status) {\n\n        const state = status.dataset.state;\n\n        if (\n            state === "waiting" ||\n            state === "enrolling"\n        ) {\n            refresh.hidden = true;\n        }\n    }\n\n    document.addEventListener(\n        "visibilitychange",\n        scheduleRefresh\n    );\n\n    window.addEventListener(\n        "pagehide",\n        cancelRefresh\n    );\n\n    window.addEventListener(\n        "pageshow",\n        function (event) {\n\n            if (event.persisted) {\n                window.location.reload();\n            }\n        }\n    );\n\n    scheduleRefresh();\n\n})();\n</script>', '<script>\n(function () {\n    "use strict";\n\n    const form = document.getElementById(\n        "wccrSelectionForm"\n    );\n\n    const terminal = document.getElementById(\n        "terminal"\n    );\n\n    const employee = document.getElementById(\n        "employee"\n    );\n\n    const view = document.getElementById(\n        "wccrViewEmployee"\n    );\n\n    const refresh = document.getElementById(\n        "wccrRefreshStatus"\n    );\n\n    const registration = document.getElementById(\n        "wccrRegisterForm"\n    );\n\n    const registerButton = document.getElementById(\n        "wccrRegisterButton"\n    );\n\n    const status = document.getElementById(\n        "wccrFingerprintStatus"\n    );\n\n    let navigating = false;\n    let submitting = false;\n    let timer = null;\n\n    function cancelRefresh() {\n\n        if (timer !== null) {\n            window.clearTimeout(timer);\n            timer = null;\n        }\n    }\n\n    function openSelection(clearEmployee) {\n\n        if (navigating || submitting) return;\n\n        navigating = true;\n        cancelRefresh();\n\n        const url = new URL(\n            window.location.href\n        );\n\n        url.search = "";\n\n        url.searchParams.set(\n            "terminal_id",terminal.value\n        );\n\n        if (!clearEmployee && employee.value) {\n\n            url.searchParams.set(\n                "user_id",employee.value\n            );\n        }\n\n        window.location.assign(url.toString());\n    }\n\n    if (form && terminal && employee && view) {\n\n        terminal.addEventListener(\n            "change",\n            function () {\n                openSelection(true);\n            }\n        );\n\n        employee.addEventListener(\n            "change",\n            function () {\n                openSelection(false);\n            }\n        );\n\n        view.hidden = true;\n    }\n\n    if (registration && registerButton) {\n\n        registration.addEventListener(\n            "submit",\n            function (event) {\n\n                if (submitting || navigating) {\n                    event.preventDefault();\n                    return;\n                }\n\n                submitting = true;\n                cancelRefresh();\n\n                registerButton.disabled = true;\n\n                registerButton.textContent =\n                    "Starting registration...";\n            }\n        );\n    }\n\n    function scheduleRefresh() {\n\n        cancelRefresh();\n\n        if (\n            navigating ||\n            submitting ||\n            document.hidden ||\n            !status\n        ) {\n            return;\n        }\n\n        const state = status.dataset.state;\n\n        if (\n            state !== "waiting" &&\n            state !== "enrolling"\n        ) {\n            return;\n        }\n\n        timer = window.setTimeout(\n            function () {\n\n                if (\n                    !document.hidden &&\n                    !navigating &&\n                    !submitting\n                ) {\n                    window.location.reload();\n                }\n            },\n            3000\n        );\n    }\n\n    if (refresh && status) {\n\n        const state = status.dataset.state;\n\n        if (\n            state === "waiting" ||\n            state === "enrolling"\n        ) {\n            refresh.hidden = true;\n        }\n    }\n\n    document.addEventListener(\n        "visibilitychange",\n        scheduleRefresh\n    );\n\n    window.addEventListener(\n        "pagehide",\n        cancelRefresh\n    );\n\n    window.addEventListener(\n        "pageshow",\n        function (event) {\n\n            if (event.persisted) {\n                window.location.reload();\n            }\n        }\n    );\n\n    // Legacy refresh disabled by smooth UI.\n\n})();\n</script>', 1)

_WCCR_FINGERPRINT_PAGE_V1 = _WCCR_FINGERPRINT_PAGE_V1.replace('<script>(function () {\n    "use strict";\n\n    // WCCR_BACKGROUND_STATUS_UI_V1\n\n    var submitting = false;\n    var running = false;\n    var stopped = false;\n    var revision = 0;\n\n    document.addEventListener("submit", function () {\n        submitting = true;\n        stopped = true;\n        revision++;\n    });\n\n    document.addEventListener("input", function () {\n        revision++;\n    });\n\n    document.addEventListener("change", function () {\n        revision++;\n    });\n\n    document.addEventListener("click", function () {\n        revision++;\n    });\n\n    function interacting() {\n        return submitting\n            || document.hidden\n            || document.querySelector("details[open]") !== null\n            || document.querySelector(\n                \'input[type="checkbox"]:checked\'\n            ) !== null\n            || (\n                document.activeElement\n                && document.activeElement.matches(\n                    "input,select,textarea,button,summary"\n                )\n            );\n    }\n\n    function schedule() {\n        if (!stopped) {\n            window.setTimeout(poll, 2000);\n        }\n    }\n\n    async function poll() {\n        if (stopped) {\n            return;\n        }\n\n        if (running || interacting()) {\n            schedule();\n            return;\n        }\n\n        running = true;\n        var currentRevision = revision;\n\n        try {\n            var response = await fetch(\n                window.location.href,\n                {\n                    method: "GET",\n                    credentials: "same-origin",\n                    cache: "no-store",\n                    redirect: "error"\n                }\n            );\n\n            if (!response.ok) {\n                return;\n            }\n\n            var contentType =\n                response.headers.get("content-type") || "";\n\n            if (!contentType.includes("text/html")) {\n                return;\n            }\n\n            var html = await response.text();\n\n            var next = new DOMParser().parseFromString(\n                html, "text/html"\n            );\n\n            if (\n                stopped\n                || interacting()\n                || revision !== currentRevision\n            ) {\n                return;\n            }\n\n            var currentRoot = document.querySelector(\n                "[data-wccr-status-root]"\n            );\n\n            var nextRoot = next.querySelector(\n                "[data-wccr-status-root]"\n            );\n\n            if (!currentRoot || !nextRoot) {\n                stopped = true;\n                return;\n            }\n\n            if (\n                currentRoot.innerHTML\n                !== nextRoot.innerHTML\n            ) {\n                currentRoot.replaceWith(\n                    document.importNode(nextRoot, true)\n                );\n            }\n\n            if (!next.querySelector(\n                "[data-wccr-operation-poll]"\n            )) {\n                stopped = true;\n            }\n\n        } catch (error) {\n            // Network errors never submit forms\n            // or initiate destructive operations.\n        } finally {\n            running = false;\n            schedule();\n        }\n    }\n\n    schedule();\n})();</script>', '<script>(function () {\n    "use strict";\n\n    // WCCR_SMOOTH_STATUS_UI_V2\n\n    var ROOT = "[data-wccr-status-root]";\n    var POLL = "[data-wccr-operation-poll]";\n\n    var stopped = false;\n    var running = false;\n    var revision = 0;\n\n    document.addEventListener("submit", function () {\n        stopped = true;\n        revision++;\n    });\n\n    ["input", "change", "click"].forEach(function (name) {\n        document.addEventListener(name, function () {\n            revision++;\n        });\n    });\n\n    function interacting() {\n        var root = document.querySelector(ROOT);\n\n        if (!root || document.hidden) {\n            return true;\n        }\n\n        return root.querySelector("details[open]") !== null\n            || root.querySelector(\n                \'input[type="checkbox"]:checked\'\n            ) !== null\n            || (\n                document.activeElement\n                && root.contains(document.activeElement)\n                && document.activeElement.matches(\n                    "input,select,textarea,button,summary"\n                )\n            );\n    }\n\n    function compatible(a, b) {\n        if (a.nodeType !== b.nodeType) {\n            return false;\n        }\n\n        if (a.nodeType !== 1) {\n            return true;\n        }\n\n        if (a.tagName !== b.tagName) {\n            return false;\n        }\n\n        if ((a.id || b.id) && a.id !== b.id) {\n            return false;\n        }\n\n        if (\n            a.getAttribute("name")\n            !== b.getAttribute("name")\n        ) {\n            return false;\n        }\n\n        return true;\n    }\n\n    function syncAttributes(current, next) {\n\n        Array.from(current.attributes).forEach(\n            function (attribute) {\n                if (!next.hasAttribute(attribute.name)) {\n                    current.removeAttribute(attribute.name);\n                }\n            }\n        );\n\n        Array.from(next.attributes).forEach(\n            function (attribute) {\n                if (\n                    current.getAttribute(attribute.name)\n                    !== attribute.value\n                ) {\n                    current.setAttribute(\n                        attribute.name,\n                        attribute.value\n                    );\n                }\n            }\n        );\n    }\n\n    function reconcile(current, next) {\n\n        if (current.isEqualNode(next)) {\n            return;\n        }\n\n        if (!compatible(current, next)) {\n            current.replaceWith(\n                document.importNode(next, true)\n            );\n            return;\n        }\n\n        if (\n            current.nodeType === 3\n            || current.nodeType === 8\n        ) {\n            if (current.nodeValue !== next.nodeValue) {\n                current.nodeValue = next.nodeValue;\n            }\n            return;\n        }\n\n        if (current.nodeType !== 1) {\n            return;\n        }\n\n        syncAttributes(current, next);\n\n        var desired = Array.from(next.childNodes);\n\n        for (var i = 0; i < desired.length; i++) {\n\n            var existing = current.childNodes[i];\n            var incoming = desired[i];\n\n            if (!existing) {\n                current.appendChild(\n                    document.importNode(incoming, true)\n                );\n                continue;\n            }\n\n            if (existing.isEqualNode(incoming)) {\n                continue;\n            }\n\n            var following = current.childNodes[i + 1];\n\n            if (\n                following\n                && following.isEqualNode(incoming)\n            ) {\n                current.removeChild(existing);\n                continue;\n            }\n\n            if (\n                desired[i + 1]\n                && existing.isEqualNode(desired[i + 1])\n            ) {\n                current.insertBefore(\n                    document.importNode(incoming, true),\n                    existing\n                );\n                continue;\n            }\n\n            reconcile(existing, incoming);\n        }\n\n        while (\n            current.childNodes.length > desired.length\n        ) {\n            current.removeChild(current.lastChild);\n        }\n    }\n\n    function schedule() {\n        if (!stopped) {\n            window.setTimeout(poll, 2000);\n        }\n    }\n\n    async function poll() {\n\n        if (stopped) {\n            return;\n        }\n\n        if (running || interacting()) {\n            schedule();\n            return;\n        }\n\n        running = true;\n        var currentRevision = revision;\n\n        try {\n            var response = await fetch(\n                window.location.href,\n                {\n                    method: "GET",\n                    credentials: "same-origin",\n                    cache: "no-store",\n                    redirect: "error"\n                }\n            );\n\n            if (!response.ok) {\n                return;\n            }\n\n            var contentType =\n                response.headers.get("content-type") || "";\n\n            if (!contentType.includes("text/html")) {\n                return;\n            }\n\n            var next = new DOMParser().parseFromString(\n                await response.text(),\n                "text/html"\n            );\n\n            if (\n                stopped\n                || interacting()\n                || revision !== currentRevision\n            ) {\n                return;\n            }\n\n            var currentRoot = document.querySelector(ROOT);\n            var nextRoot = next.querySelector(ROOT);\n\n            if (!currentRoot || !nextRoot) {\n                stopped = true;\n                return;\n            }\n\n            // Preserve unchanged DOM nodes and scroll position.\n            reconcile(currentRoot, nextRoot);\n\n            var currentIndicator =\n                document.querySelector(POLL);\n\n            var nextIndicator =\n                next.querySelector(POLL);\n\n            if (!nextIndicator) {\n\n                if (currentIndicator) {\n                    currentIndicator.remove();\n                }\n\n                stopped = true;\n\n            } else if (currentIndicator) {\n\n                reconcile(\n                    currentIndicator,\n                    nextIndicator\n                );\n            }\n\n        } catch (error) {\n            // Never submit forms or initiate operations\n            // during background status polling.\n        } finally {\n            running = false;\n            schedule();\n        }\n    }\n\n    schedule();\n\n})();</script>', 1)


def _wccr_fingerprint_admin_bridge(connection,actor_id):

    from services.terminal_erp_bridge_v1 import TerminalErpBridge
    from services.erp_permission_registry import ERP_PERMISSION_INDEX
    from services.terminal_permission_registry_v1 import PERMISSION_CODES

    return TerminalErpBridge(
        connection,
        authenticated_actor_id=actor_id,
        account_active=lambda uid: (
            connection.execute(
                'SELECT 1 FROM "user" WHERE id=?',
                (uid,)
            ).fetchone() is not None
        ),
        permission_registered=lambda code: (
            code in PERMISSION_CODES
            and code in ERP_PERMISSION_INDEX
        ),
        runtime_enabled=True,
    )


def _wccr_fingerprint_admin_token():
    # WCCR_FINGERPRINT_DUAL_CSRF_V1
    from mobile_api.enrollment_api_v1 import _csrf_token
    from flask import abort

    token = _csrf_token()
    if not isinstance(token, str) or not token:
        abort(403)
    return token


def _wccr_fingerprint_csrf(actor_id,terminal_id,user_id):

    import hashlib
    import hmac
    import secrets
    from flask import session

    key = "wccr_fingerprint_csrf_v1"

    item = session.get(key)

    if (
        not isinstance(item,dict)
        or item.get("actor") != actor_id
        or not isinstance(item.get("secret"),str)
        or len(item["secret"]) != 64
    ):
        item = {
            "actor": actor_id,
            "secret": secrets.token_hex(32)
        }
        session[key] = item

    payload = (
        f"WCCR:FINGERPRINT:REGISTER:V1:"
        f"{actor_id}:{terminal_id}:{user_id}"
    ).encode("ascii")

    return hmac.new(
        item["secret"].encode("ascii"),
        payload,
        hashlib.sha256
    ).hexdigest()


def _wccr_fingerprint_status(connection,terminal_id,user_id):

    intent = connection.execute(
        """
        SELECT state
        FROM wccr_terminal_enrollment_intent_v1
        WHERE terminal_id=? AND user_id=?
          AND state IN (
              'queued','reserved','recovery_required'
          )
        ORDER BY id DESC LIMIT 1
        """,
        (terminal_id,user_id)
    ).fetchone()

    if intent is not None:

        return {
            "queued": ("Waiting for Terminal","waiting"),
            "reserved": ("Registration in Progress","enrolling"),
            "recovery_required": ("Recovery Required","recovery")
        }[intent[0]]

    fingerprint = connection.execute(
        """
        SELECT state
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=? AND user_id=?
          AND state IN (
              'active','pending','recovery_required'
          )
        ORDER BY
            CASE state
                WHEN 'recovery_required' THEN 0
                WHEN 'pending' THEN 1
                ELSE 2
            END
        LIMIT 1
        """,
        (terminal_id,user_id)
    ).fetchone()

    if fingerprint is not None:

        return {
            "active": ("Registered","registered"),
            "pending": ("Registration in Progress","enrolling"),
            "recovery_required": ("Recovery Required","recovery")
        }[fingerprint[0]]

    return ("Not Registered","unregistered")


@mobile_enrollment_admin_v27_bp.route(
    "/api/mobile/admin/v2/terminals/fingerprints",
    methods=["GET","POST"]
)
def wccr_fingerprint_management_v1():
    # WCCR_INVENTORY_FILE_DIAGNOSTICS_V1
    def _wccr_inventory_trace(message):
        # WCCR_INVENTORY_TRACE_DISABLED_V1
        return None
    from models import db


    import hmac
    import sqlite3

    from contextlib import closing

    from flask import (
        abort,request,redirect,url_for,
        render_template_string,make_response,
        flash,get_flashed_messages
    )

    from flask_login import current_user

    from services.terminal_enrollment_admin_v1 import (
        require_actor,
        create_enrollment_intent,
        employee_fingerprint_slots,
    )

    from services.terminal_employee_policy_http_v1 import (
        terminal_database_path,
    )

    _wccr_inventory_trace('ROUTE_ENTER_' + request.method)
    try:
        actor_id = require_actor(current_user)
    except (ValueError,PermissionError):
        _wccr_inventory_trace('HTTP403_ORIGINAL_LINE_1025')
        abort(403)

    database = terminal_database_path(db.session())

    message = ""

    with closing(
        sqlite3.connect(
            database.as_uri() + (
                "?mode=rw"
                if request.method == "POST"
                else "?mode=ro"
            ),
            uri=True,
            timeout=3.0
        )
    ) as connection:

        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA recursive_triggers=ON")

        if request.method == "POST":
            connection.execute("BEGIN IMMEDIATE")
        else:
            connection.execute("PRAGMA query_only=ON")
            connection.execute("BEGIN")

        bridge = _wccr_fingerprint_admin_bridge(
            connection,actor_id
        )

        all_terminals = connection.execute(
            """
            SELECT id,display_name
            FROM wccr_terminals_v1
            WHERE enabled=1
            ORDER BY display_name
            """
        ).fetchall()

        all_employees = connection.execute(
            """
            SELECT id,username
            FROM "user"
            WHERE employee_time_tracking_enabled=1
              AND lower(trim(role)) != 'technician'
            ORDER BY username
            """
        ).fetchall()

        allowed = {}

        for tid,name in all_terminals:

            permitted = [
                (uid,username)
                for uid,username in all_employees
                if bridge(actor_id,"enroll",tid,uid) is True
            ]

            if permitted:
                allowed[tid] = permitted

        terminals = [
            row for row in all_terminals
            if row[0] in allowed
        ]

        if not terminals:
            _wccr_inventory_trace('HTTP403_ORIGINAL_LINE_1094')
            abort(403)

        values = (
            request.form
            if request.method == "POST"
            else request.args
        )

        terminal_id = values.get(
            "terminal_id",type=int
        )

        user_id = values.get(
            "user_id",type=int
        )

        if terminal_id is None:

            if request.method == "POST":
                abort(400)

            # WCCR_USER_FINGERPRINT_INTEGRATION_V1

            if user_id is not None:

                eligible_terminals = [
                    tid
                    for tid, name in terminals
                    if any(
                        uid == user_id
                        for uid, username in allowed[tid]
                    )
                ]

                if not eligible_terminals:
                    _wccr_inventory_trace('HTTP403_ORIGINAL_LINE_1129')
                    abort(403)

                terminal_id = eligible_terminals[0]

            else:
                terminal_id = terminals[0][0]

        if terminal_id not in allowed:
            _wccr_inventory_trace('HTTP403_ORIGINAL_LINE_1137')
            abort(403)

        employees = allowed[terminal_id]
        employee_map = dict(employees)

        if (
            user_id is not None
            and user_id not in employee_map
        ):
            _wccr_inventory_trace('HTTP403_ORIGINAL_LINE_1146')
            abort(403)

        if request.method == "POST":

            if user_id is None:
                abort(400)


            # WCCR recovery action retains original CSRF.
            if request.form.get("action")=="resolve_recovery":

                try:
                    _wccr_recovery_ui_post_v2(
                        connection,current_user,actor_id,
                        terminal_id,user_id,request.form
                    )

                    connection.commit()

                    flash(
                        "Recovery approved. Waiting for "
                        "the terminal to verify the scanner.",
                        "wccr_fingerprint"
                    )

                except PermissionError:
                    connection.rollback()
                    _wccr_inventory_trace('HTTP403_ORIGINAL_LINE_1173')
                    abort(403)

                except (ValueError,sqlite3.IntegrityError):
                    connection.rollback()

                    flash(
                        "Recovery unavailable. Refresh "
                        "the employee status and try again.",
                        "wccr_fingerprint"
                    )

                return redirect(
                    url_for(
                        request.endpoint,
                        terminal_id=terminal_id,
                        user_id=user_id
                    ),
                    code=303
                )

            # WCCR_EMPLOYEE_INVENTORY_REQUEST_UI_V1
            if request.form.get("action") == "request_scanner_inventory":

                _wccr_inventory_trace('INVENTORY_POST_ENTER')
                import time

                from services.terminal_maintenance_admin_v1 import (
                    authorization,
                )

                from services.terminal_inventory_request_v1 import (
                    request_inventory,
                )

                expected_fields = {
                    "action", "terminal_id", "user_id",
                    "csrf", "wccr_admin_csrf",
                }

                if set(request.form.keys()) != expected_fields:
                    abort(400)

                if any(
                    len(request.form.getlist(key)) != 1
                    for key in expected_fields
                ):
                    abort(400)

                token = request.form.get("csrf", "")

                if (
                    len(token) != 64
                    or not hmac.compare_digest(
                        token.encode("utf-8"),
                        _wccr_fingerprint_csrf(
                            actor_id, terminal_id, user_id
                        ).encode("ascii")
                    )
                ):
                    # WCCR_INVENTORY_HTTP403_DIAGNOSTICS_V1
                    __import__('logging').getLogger(__name__).warning(
                        "WCCR_INVENTORY_HTTP403: FINGERPRINT_CSRF"
                    )
                    _wccr_inventory_trace('FINGERPRINT_CSRF')
                    abort(403)

                # WCCR_EMPLOYEE_ADMIN_CSRF_FIX_V1
                from mobile_api.enrollment_api_v1 import _csrf_valid as _wccr_validate_admin_csrf
                if not _wccr_validate_admin_csrf():
                    __import__('logging').getLogger(__name__).warning(
                        "WCCR_INVENTORY_HTTP403: ADMIN_CSRF"
                    )
                    _wccr_inventory_trace('ADMIN_CSRF')
                    abort(403)

                authorize = authorization(
                    connection, actor_id
                )

                if authorize(
                    actor_id, terminal_id, "delete_one"
                ) is not True:
                    # WCCR_INVENTORY_HTTP403_DIAGNOSTICS_V1
                    __import__('logging').getLogger(__name__).warning(
                        "WCCR_INVENTORY_HTTP403: MAINTENANCE_AUTHORIZATION"
                    )
                    _wccr_inventory_trace('MAINTENANCE_AUTHORIZATION')
                    abort(403)

                storage = connection.execute(
                    """
                    SELECT 1 FROM sqlite_master
                    WHERE type='table'
                      AND name='wccr_terminal_inventory_request_v1'
                    """
                ).fetchone()

                operation = connection.execute(
                    """
                    
    SELECT 1 FROM (
        SELECT terminal_id
        FROM wccr_terminal_maintenance_approval_v1
        WHERE state IN (
            'approved','dispatched','recovery_required'
        )

        UNION ALL

        SELECT terminal_id
        FROM wccr_terminal_employee_delete_intent_v1
        WHERE state='waiting_inventory'
          AND expires_at >
              CAST(strftime('%s','now') AS INTEGER)
    )
    WHERE terminal_id=?
    LIMIT 1

                    """,
                    (terminal_id,)
                ).fetchone()

                if storage is None or operation is not None:

                    connection.rollback()

                    flash(
                        "Scanner inventory request unavailable.",
                        "wccr_fingerprint"
                    )

                else:

                    request_inventory(
                        connection,
                        terminal_id=terminal_id,
                        actor_id=actor_id,
                        now=int(time.time()),
                    )

                    connection.commit()

                    flash(
                        "Scanner inventory requested. "
                        "Keep the terminal online and refresh status.",
                        "wccr_fingerprint"
                    )

                return redirect(
                    url_for(
                        request.endpoint,
                        terminal_id=terminal_id,
                        user_id=user_id
                    ),
                    code=303
                )

            # WCCR_EMPLOYEE_DELETE_UI_V1
            if request.form.get("action") == "delete_employee_fingerprint":

                from services.terminal_employee_delete_intent_v1 import (
                    queue_delete,
                )

                from services.terminal_maintenance_admin_v1 import (
                    authorization,
                )

                expected_fields = {
                    "action", "terminal_id", "user_id",
                    "finger_slot", "target_id",
                    "binding_id", "csrf",
                    "wccr_admin_csrf", "confirmed",
                }

                if set(request.form.keys()) != expected_fields:
                    abort(400)

                if any(
                    len(request.form.getlist(key)) != 1
                    for key in expected_fields
                ):
                    abort(400)

                if request.form.get("confirmed") != "yes":
                    abort(400)

                token = request.form.get("csrf", "")

                if (
                    len(token) != 64
                    or not hmac.compare_digest(
                        token.encode("utf-8"),
                        _wccr_fingerprint_csrf(
                            actor_id, terminal_id, user_id
                        ).encode("ascii")
                    )
                ):
                    _wccr_inventory_trace('HTTP403_ORIGINAL_LINE_1363')
                    abort(403)

                # WCCR_EMPLOYEE_ADMIN_CSRF_FIX_V1
                from mobile_api.enrollment_api_v1 import _csrf_valid as _wccr_validate_admin_csrf
                if not _wccr_validate_admin_csrf():
                    _wccr_inventory_trace('HTTP403_ORIGINAL_LINE_1373')
                    abort(403)

                authorize = authorization(
                    connection, actor_id
                )

                if authorize(
                    actor_id, terminal_id, "delete_one"
                ) is not True:
                    _wccr_inventory_trace('HTTP403_ORIGINAL_LINE_1382')
                    abort(403)

                finger_slot = request.form.get(
                    "finger_slot", type=int
                )

                target_id = request.form.get(
                    "target_id", type=int
                )

                if (
                    finger_slot not in (1, 2)
                    or target_id is None
                    or not 1 <= target_id <= 65534
                ):
                    abort(400)

                try:
                    queue_delete(
                        connection,
                        actor_id=actor_id,
                        terminal_id=terminal_id,
                        user_id=user_id,
                        finger_slot=finger_slot,
                        target_id=target_id,
                        binding_id=request.form.get("binding_id", type=int),
                        reason=(
                            "Administrator requested deletion "
                            "of employee fingerprint slot "
                            + str(finger_slot)
                        ),
                    )

                    connection.commit()

                    flash(
                        "Deletion requested. Checking "
                        "scanner inventory automatically.",
                        "wccr_fingerprint"
                    )

                except PermissionError:
                    connection.rollback()
                    _wccr_inventory_trace('HTTP403_ORIGINAL_LINE_1427')
                    abort(403)

                except (
                    ValueError,
                    sqlite3.IntegrityError
                ) as exc:
                    connection.rollback()

                    import logging

                    logging.getLogger(__name__).warning(
                        "WCCR_EMPLOYEE_DELETE_REJECTED: %s",
                        str(exc)[:512]
                    )

                    flash(
                        "Deletion unavailable. Refresh status "
                        "and verify scanner inventory.",
                        "wccr_fingerprint"
                    )

                return redirect(
                    url_for(
                        request.endpoint,
                        terminal_id=terminal_id,
                        user_id=user_id
                    ),
                    code=303
                )


            if request.form.get("action","") not in (
                "","register"
            ):
                abort(400)

            token = request.form.get("csrf","")

            if (
                len(token) != 64
                or not hmac.compare_digest(
                    token.encode("utf-8"),
                    _wccr_fingerprint_csrf(
                        actor_id,terminal_id,user_id
                    ).encode("ascii")
                )
            ):
                _wccr_inventory_trace('HTTP403_ORIGINAL_LINE_1474')
                abort(403)

            try:

                maintenance_busy = connection.execute(
                    """
                    
    SELECT 1 FROM (
        SELECT terminal_id
        FROM wccr_terminal_maintenance_approval_v1
        WHERE state IN (
            'approved','dispatched','recovery_required'
        )

        UNION ALL

        SELECT terminal_id
        FROM wccr_terminal_employee_delete_intent_v1
        WHERE state='waiting_inventory'
          AND expires_at >
              CAST(strftime('%s','now') AS INTEGER)
    )
    WHERE terminal_id=?
    LIMIT 1

                    """,
                    (terminal_id,)
                ).fetchone()

                if maintenance_busy is not None:
                    raise ValueError(
                        "Maintenance operation in progress"
                    )

                create_enrollment_intent(
                    connection,
                    actor=current_user,
                    terminal_id=terminal_id,
                    user_id=user_id
                )

                connection.commit()

                flash(
                    "Registration requested. "
                    "Ask the employee to use the terminal.",
                    "wccr_fingerprint"
                )

            except (PermissionError,ValueError,sqlite3.IntegrityError):

                connection.rollback()

                flash(
                    "Registration unavailable. Check employee "
                    "permissions or an existing registration.",
                    "wccr_fingerprint"
                )

            return redirect(
                url_for(
                    request.endpoint,
                    terminal_id=terminal_id,
                    user_id=user_id
                ),
                code=303
            )

        selected = employee_map.get(user_id)

        status_label = ""
        status_class = ""
        can_register = False
        csrf = ""
        fingerprint_slots = []
        registered_count = 0
        next_finger_slot = None

        if selected is not None:

            status_label,status_class = (
                _wccr_fingerprint_status(
                    connection,terminal_id,user_id
                )
            )

            policy = connection.execute(
                """
                SELECT enabled,enrollment_allowed
                FROM wccr_terminal_employee_policy_v1
                WHERE user_id=?
                """,
                (user_id,)
            ).fetchone()

            busy = connection.execute(
                """
                SELECT 1
                FROM wccr_terminal_enrollment_intent_v1
                WHERE terminal_id=?
                  AND state IN (
                      'queued','reserved','recovery_required'
                  )
                LIMIT 1
                """,
                (terminal_id,)
            ).fetchone()

            # WCCR_EMPLOYEE_TWO_FINGERPRINTS_V1

            fingerprint_slots = employee_fingerprint_slots(
                connection, terminal_id, user_id
            )

            registered_count = sum(
                item["state"] == "active"
                for item in fingerprint_slots
            )

            available = [
                item["slot"]
                for item in fingerprint_slots
                if item["state"] == "not_registered"
            ]

            if available:
                next_finger_slot = available[0]

            blocked = any(
                item["state"] in (
                    "pending", "recovery_required", "unverified"
                )
                for item in fingerprint_slots
            )

            can_register = (
                status_class in ("unregistered", "registered")
                and next_finger_slot is not None
                and not blocked
                and policy == (1,1)
                and busy is None
            )

            if status_class in ("unregistered", "registered"):

                status_label = (
                    f"{registered_count} of 2 fingerprints registered"
                )

                if blocked:
                    status_label += " - Verification required"

                elif next_finger_slot is not None:

                    if policy != (1,1):
                        status_label += " - Enrollment not allowed"

                    elif busy is not None:
                        status_label += " - Terminal busy"

            if status_class == "unregistered":

                if policy != (1,1):
                    status_label = "Enrollment Not Allowed"
                elif busy is not None:
                    status_label = "Terminal Busy"

            if can_register:
                csrf = _wccr_fingerprint_csrf(
                    actor_id,terminal_id,user_id
                )


        recovery_binding = None
        recovery_pending = False
        recovery_csrf = ""
        recovery_base_csrf = ""

        if user_id and terminal_id:

            (
                recovery_binding,
                recovery_pending,
                recovery_csrf
            ) = _wccr_recovery_ui_state_v2(
                connection,actor_id,terminal_id,user_id
            )

            if recovery_binding is not None:
                recovery_base_csrf = _wccr_fingerprint_csrf(
                    actor_id,terminal_id,user_id
                )

        # WCCR_EMPLOYEE_DELETE_UI_V1
        delete_authorized = False
        delete_snapshot_id = ""
        delete_inventory = []
        delete_operation = ""
        delete_csrf = ""
        inventory_request_available = False
        inventory_request_pending = False

        if selected is not None:

            import time

            from services.terminal_maintenance_admin_v1 import (
                authorization,
            )

            from services.terminal_scanner_inventory_runtime_v1 import (
                require_fresh_snapshot,
            )

            authorize = authorization(
                connection, actor_id
            )

            delete_authorized = authorize(
                actor_id, terminal_id, "delete_one"
            ) is True

            if delete_authorized:

                delete_csrf = _wccr_fingerprint_csrf(
                    actor_id, terminal_id, user_id
                )

                inventory_request_available = (
                    connection.execute(
                        """
                        SELECT 1 FROM sqlite_master
                        WHERE type='table'
                          AND name='wccr_terminal_inventory_request_v1'
                        """
                    ).fetchone() is not None
                )

                if inventory_request_available:

                    from services.terminal_inventory_request_v1 import (
                        pending as pending_inventory_request,
                    )

                    inventory_request_pending = (
                        pending_inventory_request(
                            connection,
                            terminal_id=terminal_id,
                            now=int(time.time()),
                        ) is not None
                    )

                operation = connection.execute(
                    """
                    SELECT state
                    FROM wccr_terminal_maintenance_approval_v1
                    WHERE terminal_id=?
                      AND state IN (
                          'approved',
                          'dispatched',
                          'recovery_required'
                      )
                    LIMIT 1
                    """,
                    (terminal_id,)
                ).fetchone()

                if operation is not None:
                    delete_operation = operation[0]

                if not delete_operation:
                    try:
                        snapshot = require_fresh_snapshot(
                            connection,
                            terminal_id=terminal_id,
                            now=int(time.time()),
                        )

                        # WCCR_AUTO_OPERATION_UI_V1
                        from services.terminal_employee_delete_approval_v1 import (
                            require_post_maintenance_inventory,
                        )

                        require_post_maintenance_inventory(
                            connection,
                            terminal_id,
                            snapshot["request_id"],
                        )

                        delete_snapshot_id = snapshot[
                            "request_id"
                        ]

                        delete_inventory = snapshot[
                            "physical_inventory"
                        ]

                        delete_csrf = _wccr_fingerprint_csrf(
                            actor_id, terminal_id, user_id
                        )

                    except (ValueError, PermissionError):
                        delete_snapshot_id = ""
                        delete_inventory = []


        maintenance_busy = connection.execute(
            """
            
    SELECT 1 FROM (
        SELECT terminal_id
        FROM wccr_terminal_maintenance_approval_v1
        WHERE state IN (
            'approved','dispatched','recovery_required'
        )

        UNION ALL

        SELECT terminal_id
        FROM wccr_terminal_employee_delete_intent_v1
        WHERE state='waiting_inventory'
          AND expires_at >
              CAST(strftime('%s','now') AS INTEGER)
    )
    WHERE terminal_id=?
    LIMIT 1

            """,
            (terminal_id,)
        ).fetchone() is not None

        if maintenance_busy:
            can_register = False


        # WCCR_AUTOMATIC_DELETE_UI_V1

        automatic_delete_bindings = {}
        automatic_delete_waiting = False
        automatic_delete_result = ""

        if terminal_id:
            automatic_delete_waiting = (
                connection.execute("""
                    SELECT 1
                    FROM wccr_terminal_employee_delete_intent_v1
                    WHERE terminal_id=?
                      AND state='waiting_inventory'
                      AND expires_at >
                          CAST(strftime('%s','now') AS INTEGER)
                    LIMIT 1
                """, (terminal_id,)).fetchone() is not None
            )

        if automatic_delete_waiting:
            delete_operation = "waiting_inventory"
            can_register = False

        if selected is not None and delete_authorized:

            latest_delete = connection.execute("""
                SELECT i.state,i.expires_at,a.state
                FROM wccr_terminal_employee_delete_intent_v1 i
                LEFT JOIN wccr_terminal_maintenance_approval_v1 a
                    ON a.approval_id=i.approval_id
                WHERE i.terminal_id=?
                  AND i.user_id=?
                ORDER BY i.created_at DESC,i.rowid DESC
                LIMIT 1
            """, (terminal_id,user_id)).fetchone()

            if latest_delete is not None:
                intent_state,expires_at,approval_state = latest_delete

                if intent_state == "waiting_inventory":
                    if expires_at <= int(time.time()):
                        automatic_delete_result = (
                            "Deletion request expired. Please try again."
                        )
                    else:
                        automatic_delete_result = (
                            "Checking scanner inventory..."
                        )

                elif intent_state == "rejected":
                    automatic_delete_result = (
                        "Deletion rejected. Check terminal status."
                    )

                elif intent_state == "expired":
                    automatic_delete_result = (
                        "Deletion request expired."
                    )

                elif approval_state == "completed":
                    automatic_delete_result = (
                        "Fingerprint removed successfully."
                    )

                elif approval_state == "approved":
                    automatic_delete_result = (
                        "Waiting for physical scanner deletion..."
                    )

                elif approval_state == "dispatched":
                    automatic_delete_result = (
                        "Verifying physical scanner deletion..."
                    )

                elif approval_state == "recovery_required":
                    automatic_delete_result = (
                        "Deletion requires recovery."
                    )

                elif approval_state == "expired":
                    automatic_delete_result = (
                        "Deletion approval expired."
                    )

        if (
            selected is not None
            and delete_authorized
            and not delete_operation
            and not inventory_request_pending
            and not recovery_pending
        ):
            rows = connection.execute("""
                SELECT finger_slot,id,fingerprint_id
                FROM wccr_terminal_fingerprint_v1
                WHERE terminal_id=?
                  AND user_id=?
                  AND state='active'
                  AND verified_at IS NOT NULL
            """, (terminal_id,user_id)).fetchall()

            automatic_delete_bindings = {
                slot: binding_id
                for slot,binding_id,fingerprint_id in rows
            }

            if automatic_delete_bindings:
                delete_csrf = _wccr_fingerprint_csrf(
                    actor_id,terminal_id,user_id
                )

        messages = get_flashed_messages(
            category_filter=["wccr_fingerprint"]
        )

        if messages:
            message = messages[-1]

        response = make_response(
            render_template_string(
                _WCCR_FINGERPRINT_PAGE_V1,
                terminals=terminals,
                employees=employees,
                terminal_id=terminal_id,
                user_id=user_id,
                selected=selected,
                status_label=status_label,
                status_class=status_class,
                can_register=can_register,
                wccr_operation_poll=(automatic_delete_waiting or 
                    maintenance_busy
                    or inventory_request_pending
                    or status_class in (
                        "waiting", "enrolling"
                    )
                    or recovery_pending
                ),
                fingerprint_slots=fingerprint_slots,

                delete_authorized=delete_authorized,
                automatic_delete_bindings=automatic_delete_bindings,
                automatic_delete_result=automatic_delete_result,
                delete_snapshot_id=delete_snapshot_id,
                delete_inventory=delete_inventory,
                delete_operation=delete_operation,
                delete_csrf=delete_csrf,
                inventory_request_available=inventory_request_available,
                inventory_request_pending=inventory_request_pending,
                registered_count=registered_count,
                next_finger_slot=next_finger_slot,
                recovery_binding=recovery_binding,
                recovery_pending=recovery_pending,
                recovery_csrf=recovery_csrf,
                recovery_base_csrf=recovery_base_csrf,
                csrf=csrf,
                wccr_admin_csrf=_wccr_fingerprint_admin_token() if (delete_csrf or can_register or (recovery_binding is not None and not recovery_pending)) else "",
                message=message,
            )
        )

        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; style-src 'unsafe-inline'; connect-src 'self'; "
            "script-src 'sha256-ung1frsOKNlNvj5tCq2zaQg/jvQVFI9PVu4yw5iCdL0=' 'sha256-PPG6ROIWw1KuU4J4i8zVOm8W/NlgugjAdZgdof+yb/4='; "
            "form-action 'self'; base-uri 'none'; "
            "frame-ancestors 'none'"
        )

        return response

# END WCCR_FINGERPRINT_MANAGEMENT_UI_V1

_WCCR_MOBILE_ADMIN_PAGE_V1 = _WCCR_MOBILE_ADMIN_PAGE_V1.replace('<h2>Attendance Terminals</h2>','<h2>Attendance Terminals</h2>\n<!-- WCCR_TERMINALS_NAVIGATION_V1 -->\n<nav aria-label="Fingerprint terminal management" style="display:flex;gap:8px;flex-wrap:wrap;margin:20px 0;padding:8px;background:white;border:1px solid #e2e8f0;border-radius:12px;"><a href="/api/mobile/admin/v2/enrollment/devices#terminals" aria-current="page" style="display:block;flex:1;min-width:100px;text-align:center;padding:14px 10px;border-radius:8px;font-size:14px;font-weight:600;text-decoration:none;background:#255c9e;color:white;">Terminals</a><a href="/api/mobile/admin/v2/terminals/fingerprints" style="display:block;flex:1;min-width:100px;text-align:center;padding:14px 10px;border-radius:8px;font-size:14px;font-weight:600;text-decoration:none;background:#edf2f7;color:#334155;">Employees</a><a href="/api/mobile/admin/v2/terminals/scanner-management" style="display:block;flex:1;min-width:100px;text-align:center;padding:14px 10px;border-radius:8px;font-size:14px;font-weight:600;text-decoration:none;background:#edf2f7;color:#334155;">Maintenance</a></nav>\n<p class="muted">Manage terminals, employee fingerprints and scanner maintenance from these three sections.</p>\n',1)



# WCCR_RECOVERY_UI_V2

def _wccr_recovery_binding_v2(
    connection,terminal_id,user_id
):
    rows = connection.execute("""
        SELECT i.binding_id
        FROM wccr_terminal_enrollment_intent_v1 i
        JOIN wccr_terminal_fingerprint_v1 f
          ON f.id=i.binding_id
         AND f.terminal_id=i.terminal_id
         AND f.user_id=i.user_id
        WHERE i.terminal_id=?
          AND i.user_id=?
          AND i.state='recovery_required'
          AND f.state='recovery_required'
    """,(terminal_id,user_id)).fetchall()

    if len(rows)!=1:
        return None

    return rows[0][0]


def _wccr_recovery_csrf_v2(
    actor_id,terminal_id,user_id,binding_id
):
    import hashlib
    import hmac

    base = _wccr_fingerprint_csrf(
        actor_id,terminal_id,user_id
    )

    payload = (
        f"WCCR:RECOVERY:V2:"
        f"{actor_id}:{terminal_id}:"
        f"{user_id}:{binding_id}"
    ).encode("ascii")

    return hmac.new(
        base.encode("ascii"),
        payload,
        hashlib.sha256
    ).hexdigest()


def _wccr_recovery_ui_state_v2(
    connection,actor_id,terminal_id,user_id
):
    import time

    from services.terminal_recovery_admin_v1 import (
        authorization,
    )

    owns_transaction = not connection.in_transaction

    if owns_transaction:
        connection.execute("BEGIN")

    try:
        binding_id = _wccr_recovery_binding_v2(
            connection,terminal_id,user_id
        )

        if binding_id is None:
            return None,False,""

        allowed = authorization(
            connection,actor_id
        )(actor_id,terminal_id,user_id,"recover")

        if allowed is not True:
            return None,False,""

        now = int(time.time())

        pending = connection.execute("""
            SELECT 1
            FROM wccr_terminal_recovery_approval_v1
            WHERE terminal_id=?
              AND binding_id=?
              AND consumed_at IS NULL
              AND created_at<=?
              AND expires_at>?
            LIMIT 1
        """,(
            terminal_id,binding_id,now,now
        )).fetchone() is not None

        token = ""

        if not pending:
            token = _wccr_recovery_csrf_v2(
                actor_id,terminal_id,user_id,binding_id
            )

        return binding_id,pending,token

    finally:
        if owns_transaction:
            connection.rollback()


def _wccr_recovery_ui_post_v2(
    connection,actor,actor_id,
    terminal_id,user_id,form
):
    import hmac

    from services.terminal_recovery_admin_v1 import (
        approve,
    )

    if not connection.in_transaction:
        raise RuntimeError(
            "Recovery transaction required"
        )

    for field in (
        "action","terminal_id","user_id",
        "binding_id","csrf","recovery_csrf"
    ):
        if len(form.getlist(field))!=1:
            raise PermissionError(
                "Invalid recovery form"
            )

    if form.get("action")!="resolve_recovery":
        raise PermissionError("Invalid action")

    if (
        form.get("terminal_id",type=int)!=terminal_id
        or form.get("user_id",type=int)!=user_id
    ):
        raise PermissionError("Invalid identity")

    binding_id = form.get("binding_id",type=int)

    expected_binding = _wccr_recovery_binding_v2(
        connection,terminal_id,user_id
    )

    if (
        expected_binding is None
        or binding_id!=expected_binding
    ):
        raise PermissionError(
            "Recovery identity changed"
        )

    base = _wccr_fingerprint_csrf(
        actor_id,terminal_id,user_id
    )

    supplied_base = form.get("csrf","")

    if not hmac.compare_digest(
        supplied_base.encode("utf-8"),
        base.encode("utf-8")
    ):
        raise PermissionError(
            "Invalid fingerprint CSRF"
        )

    token = form.get("recovery_csrf","")

    expected = _wccr_recovery_csrf_v2(
        actor_id,terminal_id,user_id,binding_id
    )

    if (
        len(token)!=64
        or not hmac.compare_digest(
            token.encode("utf-8"),
            expected.encode("ascii")
        )
    ):
        raise PermissionError(
            "Invalid recovery CSRF"
        )

    return approve(
        connection,
        actor=actor,
        terminal_id=terminal_id,
        user_id=user_id,
        binding_id=binding_id
    )



# WCCR_TERMINAL_MAINTENANCE_ROUTES_V1
from services.terminal_maintenance_http_v1 import MaintenanceHttpService as _WccrMaintenanceHttpServiceV1

def _wccr_terminal_maintenance_service_v1():
    from services.terminal_enrollment_http_v2 import EnrollmentHttpService
    from services.terminal_enrollment_runtime_v1 import authorization_factory, evidence_factory
    return _WccrMaintenanceHttpServiceV1()

@mobile_enrollment_v27_bp.route('/api/mobile/v2/terminal/maintenance/dispatch', methods=['POST'], provide_automatic_options=False)
def wccr_terminal_maintenance_dispatch_v1():
    return _wccr_terminal_maintenance_service_v1().maintenance_dispatch_http()

@mobile_enrollment_v27_bp.route('/api/mobile/v2/terminal/maintenance/confirm', methods=['POST'], provide_automatic_options=False)
def wccr_terminal_maintenance_confirm_v1():
    return _wccr_terminal_maintenance_service_v1().maintenance_confirm_http()

@mobile_enrollment_v27_bp.route('/api/mobile/v2/terminal/maintenance/reconcile', methods=['POST'], provide_automatic_options=False)
def wccr_terminal_maintenance_reconcile_v1():
    return _wccr_terminal_maintenance_service_v1().maintenance_reconcile_http()

# WCCR_TERMINAL_INVENTORY_ROUTE_V1
@mobile_enrollment_v27_bp.route('/api/mobile/v2/terminal/inventory/snapshot', methods=['POST'], provide_automatic_options=False)
def wccr_terminal_inventory_snapshot_v1():
    from services.terminal_scanner_inventory_http_v1 import (
        ScannerInventoryHttpService,
    )
    return ScannerInventoryHttpService().inventory_http()

# WCCR_SCANNER_MANAGEMENT_UI_V1
@mobile_enrollment_v27_bp.route(
    '/api/mobile/admin/v2/terminals/scanner-management',
    methods=['GET', 'POST'],
)
def wccr_scanner_management_v1():
    from services.terminal_scanner_management_http_v1 import scanner_management_http
    return scanner_management_http()


# WCCR_TERMINAL_ATTENDANCE_ROUTES_V1

def _wccr_attendance_http_v1(action):
    from services.terminal_attendance_http_v1 import (
        AttendanceHttpService,
        parse_request,
    )
    from services.terminal_session_http_v1 import dispatch

    service = AttendanceHttpService()

    return dispatch(
        lambda raw: parse_request(raw, action),
        lambda conn, data: service.execute(conn, data, action),
    )


@mobile_enrollment_v27_bp.route(
    '/api/mobile/v2/terminal/attendance/identify',
    methods=['POST'],
    provide_automatic_options=False,
)
def wccr_terminal_attendance_identify_v1():
    return _wccr_attendance_http_v1('attendance.identify')


@mobile_enrollment_v27_bp.route(
    '/api/mobile/v2/terminal/attendance/clock-in',
    methods=['POST'],
    provide_automatic_options=False,
)
def wccr_terminal_attendance_clock_in_v1():
    return _wccr_attendance_http_v1('attendance.clock_in')


@mobile_enrollment_v27_bp.route(
    '/api/mobile/v2/terminal/attendance/clock-out',
    methods=['POST'],
    provide_automatic_options=False,
)
def wccr_terminal_attendance_clock_out_v1():
    return _wccr_attendance_http_v1('attendance.clock_out')



# WCCR_NATIVE_ADMIN_ROUTES_V1

def _wccr_native_admin_account_active_v1(connection, user_id):

    if type(user_id) is not int or user_id <= 0:
        return False

    if not connection.in_transaction:
        return False

    return connection.execute(
        'SELECT COUNT(*) FROM "user" WHERE id=?',
        (user_id,),
    ).fetchone()[0] == 1


def _wccr_native_admin_service_v1():

    from services.terminal_admin_http_v1 import (
        TransactionSafeAdminHttpService,
    )

    return TransactionSafeAdminHttpService(
        account_active=_wccr_native_admin_account_active_v1,
    )



@mobile_enrollment_v27_bp.route(
    '/api/mobile/v2/terminal/admin/begin',
    methods=["POST"],
    provide_automatic_options=False,
)
def wccr_native_admin_begin_v1():

    return _wccr_native_admin_service_v1().begin_http()


@mobile_enrollment_v27_bp.route(
    '/api/mobile/v2/terminal/admin/complete',
    methods=["POST"],
    provide_automatic_options=False,
)
def wccr_native_admin_complete_v1():

    return _wccr_native_admin_service_v1().complete_http()


@mobile_enrollment_v27_bp.route(
    '/api/mobile/v2/terminal/admin/catalog',
    methods=["POST"],
    provide_automatic_options=False,
)
def wccr_native_admin_catalog_v1():

    return _wccr_native_admin_service_v1().catalog_http()


@mobile_enrollment_v27_bp.route(
    '/api/mobile/v2/terminal/admin/register',
    methods=["POST"],
    provide_automatic_options=False,
)
def wccr_native_admin_register_v1():

    return _wccr_native_admin_service_v1().register_http()


@mobile_enrollment_v27_bp.route(
    '/api/mobile/v2/terminal/admin/delete',
    methods=["POST"],
    provide_automatic_options=False,
)
def wccr_native_admin_delete_v1():

    return _wccr_native_admin_service_v1().delete_http()


@mobile_enrollment_v27_bp.route(
    '/api/mobile/v2/terminal/admin/reregister',
    methods=["POST"],
    provide_automatic_options=False,
)
def wccr_native_admin_reregister_v1():

    return _wccr_native_admin_service_v1().reregister_http()


@mobile_enrollment_v27_bp.route(
    '/api/mobile/v2/terminal/admin/close',
    methods=["POST"],
    provide_automatic_options=False,
)
def wccr_native_admin_close_v1():

    return _wccr_native_admin_service_v1().close_http()

# END WCCR_NATIVE_ADMIN_ROUTES_V1


# WCCR_NATIVE_ADMIN_ACTIVITY_ROUTE_V1

@mobile_enrollment_v27_bp.route(
    "/api/mobile/v2/terminal/admin/activity",
    methods=["POST"],
    provide_automatic_options=False,
)
def wccr_native_admin_activity_v1():

    return _wccr_native_admin_service_v1().dispatch(
        "admin.activity"
    )

# END WCCR_NATIVE_ADMIN_ACTIVITY_ROUTE_V1
