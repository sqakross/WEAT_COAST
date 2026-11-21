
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
    row = conn.execute(
        "SELECT status, expires_at FROM "
        "mobile_pending_enrollment_v21 "
        "WHERE request_id=? AND user_id=?",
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
    response = make_response(render_template_string(
        _WCCR_MOBILE_ADMIN_PAGE_V1,
        requests=rows,
        registered_devices=registered_devices,
        employee_names=employee_names,
        now=datetime.now(timezone.utc).isoformat(),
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

_WCCR_MOBILE_ADMIN_PAGE_V1 = '\n<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width,initial-scale=1">\n<title>WCCR | Phone Management</title>\n<style>\nbody{font-family:Arial,sans-serif;background:#f3f5f8;color:#172235;margin:0}\nmain{max-width:1200px;margin:35px auto;padding:20px}\nheader{display:flex;justify-content:space-between;align-items:center;gap:15px}\nh1{font-size:25px}\na{color:#1565c0}\n.panel{background:white;border-radius:12px;padding:20px;box-shadow:0 2px 12px #0001}\ntable{width:100%;border-collapse:collapse}\nth,td{text-align:left;padding:12px;border-bottom:1px solid #e2e6ed;overflow-wrap:anywhere}\nth{background:#f4f7fb}\nbutton{border:0;border-radius:7px;padding:9px 15px;color:white;cursor:pointer;margin:3px}\n.approve{background:#16834a}\n.reject{background:#c43d3d}\nbutton:disabled{background:#aab1ba;cursor:not-allowed}\n.notice{margin:15px 0;padding:12px;border-radius:8px;background:#e8f0fc}\n.small{font-size:12px;color:#5d6570}\n@media(max-width:700px){table{display:block;overflow-x:auto}}\n</style>\n\n<style>\nbody{background:#f4f6fa}\nmain{max-width:1200px}\n.panel{border:1px solid #e2e8f0;border-radius:16px;\nbox-shadow:0 4px 18px #0000000d}\nh1{font-size:28px}\nh2{color:#173b68}\nbutton{font-weight:600;padding:11px 15px}\nth{color:#334155}\ntd{vertical-align:middle}\n@media(max-width:700px){\nmain{margin:12px auto;padding:12px}\n.panel{padding:12px}\nbutton{margin:4px}\n}\n</style>\n</head>\n<body>\n<main>\n<header>\n<h1>Phone Management</h1>\n<a href="{{ url_for(\'inventory.users\') }}">Back to Manage Users</a>\n</header>\n<div class="panel">\n<h2>Employee Phones</h2>\n<p>View, block and replace employee phones.</p>\n<table>\n<thead>\n<tr><th>Employee</th><th>Device ID</th><th>Status</th><th>Action</th></tr>\n</thead>\n<tbody>\n{% for d in registered_devices %}\n<tr>\n<td><strong>{{ employee_names.get(d[0], "Employee #" ~ d[0]) }}</strong><div class="small">Employee #{{ d[0] }}</div></td>\n<td class="small">{{ d[1] }}</td>\n<td>{{ d[2] }}</td>\n<td>\n{% if d[2] == "active" %}\n<button class="reject" data-revoke-user="{{ d[0] }}"\ndata-revoke-device="{{ d[1] }}" disabled>Block Phone</button><button class="approve" data-revoke-user="{{ d[0] }}" data-revoke-device="{{ d[1] }}" disabled>Replace Phone</button>\n{% else %}\n<span class="small">Revoked</span>\n{% endif %}\n</td>\n</tr>\n{% else %}\n<tr><td colspan="4">No registered devices.</td></tr>\n{% endfor %}\n</tbody>\n</table>\n<hr style="margin:25px 0;border:0;border-top:1px solid #ddd"><h2>Pending Approvals</h2>\n<p>Approve or reject employee phone enrollment requests.</p>\n<div id="message" class="notice">Loading security token...</div>\n<table>\n<thead>\n<tr>\n<th>Employee</th>\n<th>Device ID</th>\n<th>Request ID</th>\n<th>Created (UTC)</th>\n<th>Expires (UTC)</th>\n<th>Status</th>\n<th>Actions</th>\n</tr>\n</thead>\n<tbody>\n{% for r in requests %}\n<tr>\n<td><strong>{{ employee_names.get(r[1], "Employee #" ~ r[1]) }}</strong><div class="small">Employee #{{ r[1] }}</div></td>\n<td class="small">{{ r[2] }}</td>\n<td class="small">{{ r[0] }}</td>\n<td>{{ r[4] }}</td>\n<td>{{ r[5] }}</td>\n<td>{{ "Expired" if r[5] <= now else r[3] }}</td>\n<td>\n{% if r[3] == "pending" and r[5] > now %}\n<button class="approve" data-request="{{ r[0] }}" data-approve="true" disabled>Approve Phone</button>\n<button class="reject" data-request="{{ r[0] }}" data-approve="false" disabled>Reject Request</button>\n{% else %}\n<span class="small">No action</span>\n{% endif %}\n</td>\n</tr>\n{% else %}\n<tr><td colspan="7">No pending requests.</td></tr>\n{% endfor %}\n</tbody>\n</table>\n</div>\n</main>\n<script>\n"use strict";\nlet csrfToken = null;\nconst message = document.getElementById("message");\nconst buttons = Array.from(document.querySelectorAll("button[data-request]"));\n\nasync function loadSecurity() {\n    try {\n        const response = await fetch("/api/mobile/admin/csrf", {\n            credentials: "same-origin",\n            cache: "no-store"\n        });\n        const result = await response.json();\n        if (!response.ok || !result.csrf_token) {\n            throw new Error(result.error || "CSRF unavailable");\n        }\n        csrfToken = result.csrf_token;\n        buttons.forEach(button => button.disabled = false);\n        revokeButtons.forEach(button => button.disabled = false);\n        message.textContent = "Ready. Administrator approval required.";\n    } catch (error) {\n        message.textContent = "Security check failed: " + error.message;\n    }\n}\n\nasync function decide(requestId, approve) {\n    if (!csrfToken) return;\n\n    const action = approve ? "APPROVE" : "REJECT";\n    if (!confirm(action + " device registration request " + requestId + "?")) {\n        return;\n    }\n\n    buttons.forEach(button => button.disabled = true);\n    message.textContent = "Submitting decision...";\n\n    try {\n        const response = await fetch(\n            "/api/mobile/admin/v2/enrollment/decision",\n            {\n                method: "POST",\n                credentials: "same-origin",\n                cache: "no-store",\n                headers: {\n                    "Content-Type": "application/json",\n                    "X-WCCR-CSRF": csrfToken\n                },\n                body: JSON.stringify({\n                    request_id: requestId,\n                    approve: approve\n                })\n            }\n        );\n\n        const result = await response.json();\n\n        if (!response.ok) {\n            throw new Error(result.error || result.message ||\n                            "HTTP " + response.status);\n        }\n\n        message.textContent = "Decision saved: " + result.status;\n        window.location.reload();\n    } catch (error) {\n        message.textContent = "Decision failed: " + error.message;\n        buttons.forEach(button => button.disabled = false);\n        revokeButtons.forEach(button => button.disabled = false);\n    }\n}\n\nbuttons.forEach(button => {\n    button.addEventListener("click", () => {\n        decide(\n            button.dataset.request,\n            button.dataset.approve === "true"\n        );\n    });\n});\n\nconst revokeButtons = Array.from(\n    document.querySelectorAll("button[data-revoke-user]")\n);\n\nasync function revokeRegisteredDevice(button) {\n    if (!csrfToken) return;\n\n    const userId = Number(button.dataset.revokeUser);\n    const deviceId = button.dataset.revokeDevice;\n\n    if (!confirm("Revoke device for employee " + userId + " Device: " + deviceId)) return;\n\n    button.disabled = true;\n    message.textContent = "Revoking device...";\n\n    try {\n        const response = await fetch(\n            "/api/mobile/admin/device/revoke",\n            {\n                method: "POST",\n                credentials: "same-origin",\n                cache: "no-store",\n                headers: {\n                    "Content-Type": "application/json",\n                    "X-WCCR-CSRF": csrfToken\n                },\n                body: JSON.stringify({\n                    user_id: userId,\n                    device_id: deviceId,\n                    reason: "Administrator requested phone re-enrollment"\n                })\n            }\n        );\n\n        const result = await response.json();\n\n        if (!response.ok || result.revoked !== true) {\n            throw new Error(result.error || "Revoke failed");\n        }\n\n        window.location.reload();\n    } catch (error) {\n        message.textContent = "Revoke failed: " + error.message;\n        button.disabled = false;\n    }\n}\n\nrevokeButtons.forEach(button => {\n    button.addEventListener("click", () => {\n        revokeRegisteredDevice(button);\n    });\n});\nloadSecurity();\n</script>\n</body>\n</html>\n'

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
