
import pathlib
import sqlite3

from flask import (
    abort,
    current_app,
    make_response,
    redirect,
    render_template_string,
    request,
    session,
)

from flask_login import current_user
from itsdangerous import URLSafeTimedSerializer, BadSignature

from services.terminal_scanner_management_v1 import (
    management_state,
    approve_management,
)

ENDPOINT = "/api/mobile/admin/v2/terminals/scanner-management"

DATABASE = (
    pathlib.Path(__file__).resolve().parents[1]
    / "instance" / "inventory.db"
)

CSRF_SALT = "wccr-scanner-management-admin-v1"

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Scanner Management</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f4f6fa;color:#172235;
font-family:Arial,Helvetica,sans-serif}
main{max-width:960px;margin:24px auto;padding:16px}
header{display:flex;justify-content:space-between;
align-items:center;gap:16px;flex-wrap:wrap}
h1{font-size:26px;margin:0 0 8px}
h2{font-size:19px;margin:0 0 16px}
p{line-height:1.5}
a{color:#255c9e;text-decoration:none}
.panel{background:white;border:1px solid #dce3ed;
border-radius:12px;padding:20px;margin-top:18px}
.grid{display:grid;grid-template-columns:
repeat(auto-fit,minmax(150px,1fr));gap:12px}
.metric{padding:16px;background:#f4f6fa;border-radius:8px}
.number{display:block;font-size:28px;font-weight:700;margin-top:8px}
.muted{color:#64748b;font-size:14px}
.notice{padding:14px;background:#fff2d6;border-radius:8px}
.good{padding:14px;background:#e3f5e9;border-radius:8px}
.danger{color:#991b1b}
table{border-collapse:collapse;width:100%}
th,td{padding:12px;text-align:left;border-bottom:1px solid #e2e8f0}
input,select{padding:10px;border:1px solid #cbd5e1;
border-radius:6px;font-size:14px;max-width:100%}
button,.button{display:inline-block;padding:11px 16px;
border:0;border-radius:7px;background:#255c9e;color:white;
font-size:14px;font-weight:600;cursor:pointer}
button.delete{background:#a12626}
button:disabled{opacity:.45;cursor:not-allowed}
label{display:block;font-weight:600;margin:12px 0 6px}
.actions{display:flex;gap:12px;flex-wrap:wrap}
.small{font-size:13px}
</style>
</head>
<body>
<main>
<header>
<div>
<h1>Scanner Management</h1>
<div class="muted">{{ terminal_name }}</div>
</div>
<a href="/api/mobile/admin/v2/enrollment/devices#terminals">
Back to Device Management
</a>
</header>

<section class="panel">
<form method="get" action="{{ endpoint }}">
<label for="terminal_id">Terminal</label>
<select name="terminal_id" id="terminal_id">
{% for item in terminals %}
<option value="{{ item[0] }}"
{% if item[0] == state.terminal_id %}selected{% endif %}>
{{ item[1] }}
</option>
{% endfor %}
</select>
<button type="submit">View Scanner</button>
</form>
</section>

{% if not state.snapshot_available %}
<p class="notice" role="status">
Waiting for a signed scanner inventory.
Deletion is unavailable until the terminal reports its inventory.
</p>
{% elif not state.snapshot_fresh %}
<p class="notice" role="status">
Scanner inventory is outdated. Deletion is disabled.
</p>
{% else %}
<p class="good" role="status">
Fresh authenticated scanner inventory received.
</p>
{% endif %}

{% if state.maintenance %}
<section class="panel">
<h2>Maintenance Status</h2>
<p><strong>{{ state.maintenance.state|replace('_',' ')|title }}</strong></p>
<p>Action: {{ state.maintenance.action|replace('_',' ')|title }}</p>
{% if state.maintenance.target_id is not none %}
<p>Fingerprint ID: {{ state.maintenance.target_id }}</p>
{% endif %}
{% if state.maintenance.state == 'approved' %}
<p>Waiting for the terminal to receive the approved request.</p>
{% elif state.maintenance.state == 'dispatched' %}
<p>Waiting for scanner confirmation.</p>
{% else %}
<p class="danger">Recovery required. Additional deletion is blocked.</p>
{% endif %}
</section>
{% endif %}

<section class="panel">
<h2>Scanner Inventory</h2>
<div class="grid">
<div class="metric">Stored fingerprints
<span class="number">{{ state.physical_count
if state.physical_count is not none else '—' }}</span></div>
<div class="metric">Active bindings
<span class="number">{{ state.active_ids|length }}</span></div>
<div class="metric">Unassigned
<span class="number">{{ state.unassigned_ids|length
if state.unassigned_ids is not none else '—' }}</span></div>
<div class="metric">Recovery required
<span class="number">{{ state.recovery_ids|length }}</span></div>
</div>
{% if state.missing_active_ids %}
<p class="notice">Active fingerprints missing from scanner:
{{ state.missing_active_ids|join(', ') }}.
Maintenance is blocked.</p>
{% endif %}
<p class="muted">
Refresh reads the latest authenticated inventory stored by ERP.
It does not directly send a command to the scanner.
</p>
<a class="button"
href="{{ endpoint }}?terminal_id={{ state.terminal_id }}">
Refresh Scanner Inventory
</a>
</section>

<section class="panel">
<h2>Stored Fingerprints</h2>
{% if state.physical_inventory is none %}
<p class="muted">No authenticated inventory available.</p>
{% elif not state.physical_inventory %}
<p>No fingerprints stored on scanner.</p>
{% else %}
<table>
<thead><tr><th>Fingerprint ID</th><th>Status</th></tr></thead>
<tbody>
{% for fid in state.physical_inventory %}
<tr>
<td>#{{ '%04d'|format(fid) }}</td>
<td>
{% if fid in state.active_ids %}Active employee
{% elif fid in state.pending_ids %}Registration pending
{% elif fid in state.recovery_ids %}
<span class="danger">Recovery required</span>
{% else %}Unassigned{% endif %}
</td>
</tr>
{% endfor %}
</tbody>
</table>
{% endif %}
</section>

{% if state.deletable_ids %}
<section class="panel">
<h2>Delete Stored Fingerprint</h2>
<form method="post" action="{{ endpoint }}">
<input type="hidden" name="terminal_id" value="{{ state.terminal_id }}">
<input type="hidden" name="csrf" value="{{ csrf }}">
<input type="hidden" name="snapshot_request_id"
value="{{ state.snapshot_request_id }}">
<input type="hidden" name="action" value="delete_one">
<label for="target_id">Fingerprint</label>
<select name="target_id" id="target_id" required>
{% for fid in state.deletable_ids %}
<option value="{{ fid }}">#{{ '%04d'|format(fid) }}</option>
{% endfor %}
</select>
<label for="delete_reason">Reason</label>
<input id="delete_reason" name="reason" maxlength="256" required>
<label><input type="checkbox" name="confirmed" value="yes" required>
I authorize permanent deletion of this fingerprint.</label>
<button class="delete" type="submit">Approve Deletion</button>
</form>
</section>
{% endif %}

<section class="panel">
<h2 class="danger">Clear All Fingerprints</h2>
{% if state.clear_all_allowed %}
<p>All stored fingerprints will be removed after terminal confirmation.</p>
<form method="post" action="{{ endpoint }}">
<input type="hidden" name="terminal_id" value="{{ state.terminal_id }}">
<input type="hidden" name="csrf" value="{{ csrf }}">
<input type="hidden" name="snapshot_request_id"
value="{{ state.snapshot_request_id }}">
<input type="hidden" name="action" value="delete_all">
<label for="clear_reason">Reason</label>
<input id="clear_reason" name="reason" maxlength="256" required>
<label for="confirmation">Type CLEAR ALL to confirm</label>
<input id="confirmation" name="confirmation"
autocomplete="off" required>
<button class="delete" type="submit">Approve Clear All</button>
</form>
{% else %}
<p class="muted">
Unavailable. A fresh inventory, eligible fingerprints,
and no conflicting operations are required.
</p>
<button class="delete" disabled>Clear All Fingerprints</button>
{% endif %}
</section>
</main>
</body>
</html>
"""


def _actor():
    if not current_user.is_authenticated:
        abort(403)

    if not current_user.is_active:
        abort(403)

    value = str(current_user.get_id())

    if not value.isascii() or not value.isdecimal():
        abort(403)

    actor_id = int(value)

    if not 0 < actor_id <= 2147483647:
        abort(403)

    return actor_id


def _serializer():
    if not current_app.secret_key:
        abort(403)

    return URLSafeTimedSerializer(
        current_app.secret_key,
        salt=CSRF_SALT,
    )


def _csrf_token(actor_id, terminal_id):
    sid = session.get("_id")

    if not isinstance(sid, str) or not sid:
        abort(403)

    return _serializer().dumps({
        "actor_id": actor_id,
        "terminal_id": terminal_id,
        "sid": sid,
        "purpose": "scanner-management",
    })


def _csrf_valid(token, actor_id, terminal_id):
    sid = session.get("_id")

    if not isinstance(sid, str) or not sid:
        return False

    if not isinstance(token, str) or not 0 < len(token) <= 2048:
        return False

    try:
        data = _serializer().loads(token, max_age=900)
    except BadSignature:
        return False

    return data == {
        "actor_id": actor_id,
        "terminal_id": terminal_id,
        "sid": sid,
        "purpose": "scanner-management",
    }


def _single(values, name, required=True):
    items = values.getlist(name)

    if not items and not required:
        return None

    if len(items) != 1:
        abort(400)

    return items[0]


def _positive(value):
    if (
        not isinstance(value, str)
        or not value.isascii()
        or not value.isdecimal()
        or len(value) > 10
    ):
        abort(400)

    number = int(value)

    if not 0 < number <= 2147483647:
        abort(400)

    return number


def _connection(write=False):
    mode = "rw" if write else "ro"

    connection = sqlite3.connect(
        DATABASE.as_uri() + "?mode=" + mode,
        uri=True,
        timeout=10,
        isolation_level=None,
    )

    try:
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA recursive_triggers=ON")

        if not write:
            connection.execute("PRAGMA query_only=ON")

        connection.execute(
            "BEGIN IMMEDIATE" if write else "BEGIN"
        )

        return connection

    except BaseException:
        connection.close()
        raise


def _response(value, status=200):
    response = make_response(value, status)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    return response


def scanner_management_http():
    actor_id = _actor()

    if request.method not in ("GET", "POST"):
        abort(405)

    write = request.method == "POST"

    if write:
        if request.mimetype != "application/x-www-form-urlencoded":
            abort(415)

        if request.content_length is None or request.content_length > 8192:
            abort(413)

        terminal_id = _positive(
            _single(request.form, "terminal_id")
        )

        if not _csrf_valid(
            _single(request.form, "csrf"),
            actor_id,
            terminal_id,
        ):
            abort(403)

        action = _single(request.form, "action")

        common = {
            "terminal_id", "csrf", "action",
            "snapshot_request_id", "reason",
        }

        if action == "delete_one":
            allowed = common | {"target_id", "confirmed"}

            if _single(request.form, "confirmed") != "yes":
                abort(400)

            target_id = _positive(
                _single(request.form, "target_id")
            )

        elif action == "delete_all":
            allowed = common | {"confirmation"}

            if _single(request.form, "confirmation") != "CLEAR ALL":
                abort(400)

            target_id = None

        else:
            abort(400)

        if set(request.form.keys()) != allowed:
            abort(400)

        snapshot_request_id = _single(
            request.form, "snapshot_request_id"
        )

        reason = _single(request.form, "reason")

        connection = _connection(write=True)

        try:
            approve_management(
                connection,
                actor_id=actor_id,
                terminal_id=terminal_id,
                action=action,
                target_id=target_id,
                snapshot_request_id=snapshot_request_id,
                reason=reason,
            )

            connection.commit()

        except PermissionError:
            connection.rollback()
            abort(403)

        except ValueError as exc:
            connection.rollback()

            # WCCR_TERMINAL_14C_FIX1
            # Only known, non-sensitive validation errors
            # may be displayed to the authorized operator.

            detail = str(exc)

            public_errors = {
                "Scanner inventory changed; refresh required",
                "Unresolved maintenance approval",
                "Valid reason required",
                "Snapshot identity required",
                "Unsupported scanner action",
                "Unexpected fingerprint target",
                "Invalid identifier",
            }

            current_app.logger.warning(
                "WCCR_SCANNER_APPROVAL_REJECTED "
                "terminal_id=%s actor_id=%s action=%s "
                "target_id=%s reason=%r",
                terminal_id,
                actor_id,
                action,
                target_id,
                detail[:512],
            )

            message = (
                detail
                if detail in public_errors
                else "A scanner maintenance validation failed. "
                     "See the ERP server log."
            )

            return _response(
                render_template_string(
                    """
                    <!doctype html>
                    <html lang="en">
                    <head>
                    <meta charset="utf-8">
                    <title>Scanner Approval Rejected</title>
                    </head>
                    <body style="font-family:Arial;background:#f4f6fa;
                    color:#172235;padding:32px">
                    <main style="max-width:680px;margin:auto;
                    background:white;padding:24px;border-radius:12px">
                    <h2>Scanner approval rejected</h2>
                    <p>{{ message }}</p>
                    <p>No deletion was approved by this request.</p>
                    <a href="{{ endpoint }}?terminal_id={{ terminal_id }}">
                    Return to Scanner Management
                    </a>
                    </main>
                    </body>
                    </html>
                    """,
                    message=message,
                    endpoint=ENDPOINT,
                    terminal_id=terminal_id,
                ),
                409,
            )

        finally:
            connection.close()

        response = redirect(
            ENDPOINT + "?terminal_id=" + str(terminal_id),
            code=303,
        )

        response.headers["Cache-Control"] = "no-store"
        return response

    connection = _connection()

    try:
        terminals = []
        states = {}

        rows = connection.execute(
            "SELECT id,display_name "
            "FROM wccr_terminals_v1 "
            "WHERE enabled=1 ORDER BY id"
        ).fetchall()

        for terminal_id, name in rows:
            try:
                state = management_state(
                    connection,
                    actor_id=actor_id,
                    terminal_id=terminal_id,
                )
            except PermissionError:
                continue

            terminals.append((terminal_id, name))
            states[terminal_id] = state

        if not terminals:
            abort(403)

        requested = _single(
            request.args, "terminal_id", required=False
        )

        selected = (
            terminals[0][0]
            if requested is None
            else _positive(requested)
        )

        if selected not in states:
            abort(403)

        names = dict(terminals)

        return _response(render_template_string(
            PAGE,
            endpoint=ENDPOINT,
            state=states[selected],
            terminal_name=names[selected],
            terminals=terminals,
            csrf=_csrf_token(actor_id, selected),
        ))

    finally:
        connection.close()
