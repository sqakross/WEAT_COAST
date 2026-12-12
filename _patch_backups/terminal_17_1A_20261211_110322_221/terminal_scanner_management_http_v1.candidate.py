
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

PAGE = '\n<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width,initial-scale=1">\n<title>Scanner Management</title>\n<style>\n*{box-sizing:border-box}\nbody{margin:0;background:#f4f6fa;color:#172235;\nfont-family:Arial,Helvetica,sans-serif}\nmain{max-width:960px;margin:24px auto;padding:16px}\nheader{display:flex;justify-content:space-between;\nalign-items:center;gap:16px;flex-wrap:wrap}\nh1{font-size:26px;margin:0 0 8px}\nh2{font-size:19px;margin:0 0 16px}\np{line-height:1.5}\na{color:#255c9e;text-decoration:none}\n.panel{background:white;border:1px solid #dce3ed;\nborder-radius:12px;padding:20px;margin-top:18px}\n.grid{display:grid;grid-template-columns:\nrepeat(auto-fit,minmax(150px,1fr));gap:12px}\n.metric{padding:16px;background:#f4f6fa;border-radius:8px}\n.number{display:block;font-size:28px;font-weight:700;margin-top:8px}\n.muted{color:#64748b;font-size:14px}\n.notice{padding:14px;background:#fff2d6;border-radius:8px}\n.good{padding:14px;background:#e3f5e9;border-radius:8px}\n.danger{color:#991b1b}\ntable{border-collapse:collapse;width:100%}\nth,td{padding:12px;text-align:left;border-bottom:1px solid #e2e8f0}\ninput,select{padding:10px;border:1px solid #cbd5e1;\nborder-radius:6px;font-size:14px;max-width:100%}\nbutton,.button{display:inline-block;padding:11px 16px;\nborder:0;border-radius:7px;background:#255c9e;color:white;\nfont-size:14px;font-weight:600;cursor:pointer}\nbutton.delete{background:#a12626}\nbutton:disabled{opacity:.45;cursor:not-allowed}\nlabel{display:block;font-weight:600;margin:12px 0 6px}\n.actions{display:flex;gap:12px;flex-wrap:wrap}\n.small{font-size:13px}\n</style>\n</head>\n<body>\n<main>\n<header>\n<div>\n<h1>Fingerprint Terminals</h1>\n<div class="muted">{{ terminal_name }}</div>\n</div>\n</header>\n<!-- WCCR_UNIFIED_TERMINAL_NAVIGATION_V1 -->\n<nav aria-label="Fingerprint terminal management" style="display:flex;gap:8px;flex-wrap:wrap;margin:20px 0;padding:8px;background:white;border:1px solid #e2e8f0;border-radius:12px;"><a href="/api/mobile/admin/v2/enrollment/devices#terminals" style="display:block;flex:1;min-width:100px;text-align:center;padding:14px 10px;border-radius:8px;font-size:14px;font-weight:600;text-decoration:none;background:#edf2f7;color:#334155;">Terminals</a><a href="/api/mobile/admin/v2/terminals/fingerprints?terminal_id={{ state.terminal_id }}" style="display:block;flex:1;min-width:100px;text-align:center;padding:14px 10px;border-radius:8px;font-size:14px;font-weight:600;text-decoration:none;background:#edf2f7;color:#334155;">Employees</a><a href="/api/mobile/admin/v2/terminals/scanner-management?terminal_id={{ state.terminal_id }}" aria-current="page" style="display:block;flex:1;min-width:100px;text-align:center;padding:14px 10px;border-radius:8px;font-size:14px;font-weight:600;text-decoration:none;background:#255c9e;color:white;">Maintenance</a></nav>\n\n\n<section class="panel">\n<form method="get" action="{{ endpoint }}">\n<label for="terminal_id">Terminal</label>\n<select name="terminal_id" id="terminal_id">\n{% for item in terminals %}\n<option value="{{ item[0] }}"\n{% if item[0] == state.terminal_id %}selected{% endif %}>\n{{ item[1] }}\n</option>\n{% endfor %}\n</select>\n<button type="submit">View Scanner</button>\n</form>\n</section>\n\n{% if not state.snapshot_available %}\n<p class="notice" role="status">\nWaiting for a signed scanner inventory.\nDeletion is unavailable until the terminal reports its inventory.\n</p>\n{% elif not state.snapshot_fresh %}\n<p class="notice" role="status">\nScanner inventory is outdated. Deletion is disabled.\n</p>\n{% else %}\n<p class="good" role="status">\nFresh authenticated scanner inventory received.\n</p>\n{% endif %}\n\n{% if state.maintenance %}\n<section class="panel">\n<h2>Maintenance Status</h2>\n<p><strong>{{ state.maintenance.state|replace(\'_\',\' \')|title }}</strong></p>\n<p>Action: {{ state.maintenance.action|replace(\'_\',\' \')|title }}</p>\n{% if state.maintenance.target_id is not none %}\n<p>Fingerprint ID: {{ state.maintenance.target_id }}</p>\n{% endif %}\n{% if state.maintenance.state == \'approved\' %}\n<p>Waiting for the terminal to receive the approved request.</p>\n{% elif state.maintenance.state == \'dispatched\' %}\n<p>Waiting for scanner confirmation.</p>\n{% else %}\n<p class="danger">Recovery required. Additional deletion is blocked.</p>\n{% endif %}\n</section>\n{% endif %}\n\n<section class="panel">\n<h2>Scanner Inventory</h2>\n<div class="grid">\n<div class="metric">Stored fingerprints\n<span class="number">{{ state.physical_count\nif state.physical_count is not none else \'—\' }}</span></div>\n<div class="metric">Active bindings\n<span class="number">{{ state.active_ids|length }}</span></div>\n<div class="metric">Unassigned\n<span class="number">{{ state.unassigned_ids|length\nif state.unassigned_ids is not none else \'—\' }}</span></div>\n<div class="metric">Recovery required\n<span class="number">{{ state.recovery_ids|length }}</span></div>\n</div>\n{% if state.missing_active_ids %}\n<p class="notice">Active fingerprints missing from scanner:\n{{ state.missing_active_ids|join(\', \') }}.\nMaintenance is blocked.</p>\n{% endif %}\n<p class="muted">\nRefresh reads the latest authenticated inventory stored by ERP.\nIt does not directly send a command to the scanner.\n</p>\n<a class="button"\nhref="{{ endpoint }}?terminal_id={{ state.terminal_id }}">\nRefresh Scanner Inventory\n</a>\n</section>\n\n<section class="panel">\n<h2>Stored Fingerprints</h2>\n{% if state.physical_inventory is none %}\n<p class="muted">No authenticated inventory available.</p>\n{% elif not state.physical_inventory %}\n<p>No fingerprints stored on scanner.</p>\n{% else %}\n<table>\n<thead><tr><th>Fingerprint ID</th><th>Status</th></tr></thead>\n<tbody>\n{% for fid in state.physical_inventory %}\n<tr>\n<td>#{{ \'%04d\'|format(fid) }}</td>\n<td>\n{% if fid in state.active_ids %}Active employee\n{% elif fid in state.pending_ids %}Registration pending\n{% elif fid in state.recovery_ids %}\n<span class="danger">Recovery required</span>\n{% else %}Unassigned{% endif %}\n</td>\n</tr>\n{% endfor %}\n</tbody>\n</table>\n{% endif %}\n</section>\n\n{% if state.deletable_ids %}\n<section class="panel">\n<h2>Delete Stored Fingerprint</h2>\n<form method="post" action="{{ endpoint }}">\n<input type="hidden" name="terminal_id" value="{{ state.terminal_id }}">\n<input type="hidden" name="csrf" value="{{ csrf }}">\n<input type="hidden" name="snapshot_request_id"\nvalue="{{ state.snapshot_request_id }}">\n<input type="hidden" name="action" value="delete_one">\n<label for="target_id">Fingerprint</label>\n<select name="target_id" id="target_id" required>\n{% for fid in state.deletable_ids %}\n<option value="{{ fid }}">#{{ \'%04d\'|format(fid) }}</option>\n{% endfor %}\n</select>\n<label for="delete_reason">Reason</label>\n<input id="delete_reason" name="reason" maxlength="256" required>\n<label><input type="checkbox" name="confirmed" value="yes" required>\nI authorize permanent deletion of this fingerprint.</label>\n<button class="delete" type="submit">Approve Deletion</button>\n</form>\n</section>\n{% endif %}\n\n<section class="panel">\n<h2 class="danger">Clear All Fingerprints</h2>\n{% if state.clear_all_allowed %}\n<p>All stored fingerprints will be removed after terminal confirmation.</p>\n<form method="post" action="{{ endpoint }}">\n<input type="hidden" name="terminal_id" value="{{ state.terminal_id }}">\n<input type="hidden" name="csrf" value="{{ csrf }}">\n<input type="hidden" name="snapshot_request_id"\nvalue="{{ state.snapshot_request_id }}">\n<input type="hidden" name="action" value="delete_all">\n<label for="clear_reason">Reason</label>\n<input id="clear_reason" name="reason" maxlength="256" required>\n<label for="confirmation">Type CLEAR ALL to confirm</label>\n<input id="confirmation" name="confirmation"\nautocomplete="off" required>\n<button class="delete" type="submit">Approve Clear All</button>\n</form>\n{% else %}\n<p class="muted">\nUnavailable. A fresh inventory, eligible fingerprints,\nand no conflicting operations are required.\n</p>\n<button class="delete" disabled>Clear All Fingerprints</button>\n{% endif %}\n</section>\n</main>\n</body>\n</html>\n'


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

            # WCCR_TERMINAL_14C_FIX2
            import logging as _wccr_approval_logging

            _wccr_approval_logging.getLogger(__name__).warning(
                "WCCR_SCANNER_APPROVAL_REJECTED: %s",
                str(exc)[:512],
            )

            return _response(
                "Approval rejected. "
                "See ERP log: WCCR_SCANNER_APPROVAL_REJECTED. "
                "Return to Scanner Management and refresh inventory.",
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
