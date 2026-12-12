import ast
import hashlib
import importlib.util
import os
import pathlib
import sqlite3
import sys

root = pathlib.Path(sys.argv[1]).resolve()
work = pathlib.Path(sys.argv[2]).resolve()
sys.path.insert(0, str(root))

checks = 0

def ok(value, label):
    global checks
    if not value:
        raise AssertionError(label)
    checks += 1
    print("PASS:", label, flush=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

services = root / "services"
route = root / "mobile_api" / "enrollment_http_v27.py"

target = services / "terminal_scanner_management_http_v1.py"

expected = {
    services / "terminal_scanner_management_v1.py":
        "1D5D3FC9119076E86C0C303FA16E295AFA5EF7780A9263EF3932B514EAA3627D",

    services / "terminal_scanner_inventory_http_v1.py":
        "B0D46CD99F864AE322A8641E81BBCF26E8FE5429621976061299A19C3D98B390",

    services / "terminal_scanner_inventory_runtime_v1.py":
        "839D5A7E373D942068EDDD3B232C9750451F41CD1A92CB5878913597998853C1",

    services / "terminal_maintenance_admin_v1.py":
        "64BA3D8EA66E2DCC9CEB84B1EDDB2FA376F9C9927CF1210A1C4040D860AA3248",

    route:
        "F9D400E0B44F74EA300DC8FE2A389BFBB7AC06BCBFE2942B046CB24D7EEFD8E0",
}

for path, digest in expected.items():
    ok(
        path.is_file() and sha(path) == digest,
        "Checkpoint: " + path.name
    )

ok(not target.exists(), "New HTTP service target absent")

protected = {
    path: sha(path)
    for directory in (
        services,
        root / "mobile_api",
        root / "inventory",
        root / "migrations",
        root / "templates",
    )
    for path in directory.rglob("*")
    if path.is_file()
    and path.suffix in (".py", ".html")
    and path not in (route, target)
}

endpoint = "/api/mobile/admin/v2/terminals/scanner-management"

module_source = r'''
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

        except ValueError:
            connection.rollback()
            return _response(
                "Approval rejected. Refresh inventory and verify the request.",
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
'''

compile(module_source, str(target), "exec")
ok(True, "Management HTTP service syntax")

candidate = work / target.name
candidate.write_bytes(module_source.encode("utf-8"))

spec = importlib.util.spec_from_file_location(
    "wccr_management_http_candidate",
    candidate,
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

from flask import Flask, Blueprint, session
from flask_login import LoginManager, UserMixin, login_user
from unittest.mock import patch
from jinja2 import Environment
from werkzeug.exceptions import HTTPException

Environment().parse(module.PAGE)
ok(True, "Complete Scanner Management Jinja syntax")

# Prepare existing route integration.

original = route.read_bytes()
source = original.decode("utf-8-sig")
tree = ast.parse(source)

ok(endpoint not in source, "Management endpoint absent")

existing = []

for node in tree.body:
    if not isinstance(node, ast.FunctionDef):
        continue

    for decorator in node.decorator_list:
        if not isinstance(decorator, ast.Call):
            continue

        if any(
            isinstance(arg, ast.Constant)
            and arg.value ==
                "/api/mobile/v2/terminal/inventory/snapshot"
            for arg in decorator.args
        ):
            existing.append(decorator)

ok(len(existing) == 1, "Existing blueprint route located")

decorator = existing[0]

ok(
    isinstance(decorator.func, ast.Attribute)
    and isinstance(decorator.func.value, ast.Name),
    "Existing blueprint contract verified"
)

blueprint_name = decorator.func.value.id

new_route = (
    "\n\n# WCCR_SCANNER_MANAGEMENT_UI_V1\n"
    "@" + blueprint_name + ".route(\n"
    "    " + repr(endpoint) + ",\n"
    "    methods=['GET', 'POST'],\n"
    ")\n"
    "def wccr_scanner_management_v1():\n"
    "    from services.terminal_scanner_management_http_v1 import scanner_management_http\n"
    "    return scanner_management_http()\n"
)

# Add navigation to the existing Fingerprint Management page.
# Preserve all existing template content.

templates = []

for node in tree.body:
    if isinstance(node, ast.Assign):
        if any(
            isinstance(item, ast.Name)
            and item.id == "_WCCR_FINGERPRINT_PAGE_V1"
            for item in node.targets
        ):
            templates.append(node)

ok(
    len(templates) == 1,
    "Existing Fingerprint Management template located"
)

template_node = templates[0]

ok(
    isinstance(template_node.value, ast.Constant)
    and isinstance(template_node.value.value, str),
    "Existing embedded template contract verified"
)

old_html = template_node.value.value

ok(
    old_html.count("</header>") == 1,
    "Unique navigation insertion boundary"
)

link = (
    '<a href="' + endpoint + '">'
    'Scanner Management</a>\n'
)

new_html = old_html.replace(
    "</header>",
    link + "</header>",
    1,
)

Environment().parse(new_html)

ok(
    new_html.replace(link, "", 1) == old_html,
    "Existing Fingerprint Management HTML preserved"
)

# AST byte offsets are UTF-8 byte positions.

lines = source.encode("utf-8").splitlines(keepends=True)
value = template_node.value

start = sum(
    len(line) for line in lines[:value.lineno - 1]
) + value.col_offset

end = sum(
    len(line) for line in lines[:value.end_lineno - 1]
) + value.end_col_offset

encoded = source.encode("utf-8")

fixed = (
    encoded[:start]
    + repr(new_html).encode("utf-8")
    + encoded[end:]
).decode("utf-8").rstrip("\r\n") + new_route

fixed_tree = ast.parse(fixed)

compile(fixed, str(route), "exec")

ok(
    len(fixed_tree.body) == len(tree.body) + 1,
    "Exactly one administrative route added"
)

for before, after in zip(tree.body, fixed_tree.body[:-1]):
    if before is template_node:
        ok(
            isinstance(after, ast.Assign)
            and after.value.value == new_html,
            "Only intended template navigation changed"
        )
    else:
        if ast.dump(before) != ast.dump(after):
            raise AssertionError(
                "Unexpected original route modification"
            )

ok(True, "All other original route logic preserved")

# Test HTTP contract with actual Flask routing and
# actual session-bound CSRF. No production DB writes.

app = Flask(__name__)
app.secret_key = os.urandom(32)
app.config["TESTING"] = True

login = LoginManager(app)

class TestUser(UserMixin):
    def __init__(self, identifier):
        self.id = str(identifier)

@login.user_loader
def load_user(identifier):
    return TestUser(identifier)

bp = Blueprint("scanner_management_test", __name__)

with patch.dict(
    sys.modules,
    {"services.terminal_scanner_management_http_v1": module},
):
    exec(
        compile(new_route, "<route-test>", "exec"),
        {blueprint_name: bp},
    )

    app.register_blueprint(bp)

    with app.test_request_context():
        login_user(TestUser(100))

        session["_id"] = "test-session-A"

        token = module._csrf_token(100, 1)

        ok(
            module._csrf_valid(token, 100, 1),
            "Valid actor/session/terminal CSRF accepted"
        )

        ok(
            not module._csrf_valid(token, 101, 1),
            "Cross-actor CSRF rejected"
        )

        ok(
            not module._csrf_valid(token, 100, 2),
            "Cross-terminal CSRF rejected"
        )

        ok(
            not module._csrf_valid(token + "x", 100, 1),
            "Modified CSRF rejected"
        )

        session["_id"] = "test-session-B"

        ok(
            not module._csrf_valid(token, 100, 1),
            "Cross-session CSRF rejected"
        )

        session.pop("_id")

        ok(
            not module._csrf_valid(token, 100, 1),
            "Missing session identity rejected"
        )

    client = app.test_client()

    ok(
        client.get(endpoint).status_code == 403,
        "Anonymous GET rejected"
    )

    ok(
        client.post(endpoint).status_code == 403,
        "Anonymous POST rejected"
    )

    ok(
        client.put(endpoint).status_code == 405,
        "Unsupported HTTP method rejected"
    )

    # Use a separate SQLite copy for route integration.

    db_path = root / "instance" / "inventory.db"

    fixture_path = work / "scanner_management_test.db"

    production = sqlite3.connect(
        db_path.as_uri() + "?mode=ro",
        uri=True,
    )

    fixture = sqlite3.connect(fixture_path)

    try:
        production.execute("PRAGMA query_only=ON")
        production.backup(fixture)
    finally:
        fixture.close()
        production.close()

    module.DATABASE = fixture_path

    from services.terminal_maintenance_admin_v1 import authorization

    fixture = sqlite3.connect(fixture_path)
    fixture.execute("PRAGMA foreign_keys=ON")
    fixture.execute("PRAGMA recursive_triggers=ON")
    fixture.execute("BEGIN")

    try:
        actors = []

        for (identifier,) in fixture.execute(
            'SELECT id FROM "user" WHERE lower(role)=\'superadmin\''
        ).fetchall():

            if authorization(
                fixture, identifier
            )(identifier, 1, "delete_all") is True:
                actors.append(identifier)

        ok(
            len(actors) == 1,
            "Actual primary administrator resolved"
        )

        actor_id = actors[0]

        baseline_fk = sorted(
            fixture.execute(
                "PRAGMA foreign_key_check"
            ).fetchall(),
            key=repr,
        )

    finally:
        fixture.close()

    # Login only through the isolated Flask test app.

    @app.context_processor
    def test_context():
        return {}

    with client.session_transaction() as browser:
        browser["_user_id"] = str(actor_id)
        browser["_fresh"] = True
        browser["_id"] = "scanner-http-test"

    login.session_protection = None

    response = client.get(
        endpoint + "?terminal_id=1"
    )

    ok(
        response.status_code == 200,
        "Authorized Scanner Management GET"
    )

    html = response.get_data(as_text=True)

    ok(
        "Scanner Management" in html
        and "Stored Fingerprints" in html,
        "Actual management page rendered"
    )

    ok(
        response.headers.get("Cache-Control") == "no-store",
        "Sensitive page caching disabled"
    )

    ok(
        client.get(
            endpoint + "?terminal_id=1&terminal_id=2"
        ).status_code == 400,
        "Duplicate terminal parameter rejected"
    )

    ok(
        client.post(
            endpoint,
            data={"terminal_id": "1", "csrf": "invalid"},
        ).status_code == 403,
        "Invalid POST CSRF rejected"
    )

    # Insert a synthetic inventory into the isolated copy.
    # The production guarded signature path was verified earlier.

    import time
    import uuid

    from services import terminal_scanner_inventory_runtime_v1 as runtime
    from services import terminal_scanner_inventory_payload_v1 as payload

    fixture = sqlite3.connect(fixture_path)
    fixture.execute("PRAGMA foreign_keys=ON")
    fixture.execute("PRAGMA recursive_triggers=ON")

    try:
        identity = fixture.execute(
            "SELECT t.terminal_uid,t.scanner_uid,k.key_id "
            "FROM wccr_terminals_v1 t "
            "JOIN wccr_terminal_device_keys_v1 k "
            "ON k.terminal_id=t.id "
            "WHERE t.id=1 AND k.status='active' "
            "AND k.revoked_at IS NULL"
        ).fetchall()

        ok(len(identity) == 1, "Isolated TCL identity resolved")

        terminal_uid, scanner_uid, key_id = identity[0]

        now = int(time.time())
        request_id = str(uuid.uuid4())

        fixture.execute("BEGIN IMMEDIATE")

        runtime.store_verified(
            fixture,
            context={
                "terminal_id": 1,
                "terminal_uid": terminal_uid,
                "scanner_uid": scanner_uid,
                "key_id": key_id,
                "session_id": str(uuid.uuid4()),
                "request_id": request_id,
                "action": payload.SIGNED_ACTION,
                "accepted_at": now,
            },
            signed_payload=payload.canonical_bytes({
                "physical_inventory": [1,2,3],
                "physical_count": 3,
                "captured_at": now,
            }),
            issued_at=now,
        )

        fixture.commit()

    finally:
        fixture.close()

    response = client.get(endpoint + "?terminal_id=1")

    ok(response.status_code == 200, "Fresh inventory page rendered")

    html = response.get_data(as_text=True)

    ok(
        "#0001" in html
        and "#0002" in html
        and "#0003" in html,
        "Physical fingerprint inventory displayed"
    )

    ok(
        "Approve Clear All" in html
        and "Approve Deletion" in html,
        "Eligible administrative controls displayed"
    )

    from html.parser import HTMLParser

    class TokenParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.tokens = []

        def handle_starttag(self, tag, attrs):
            values = dict(attrs)

            if tag == "input" and values.get("name") == "csrf":
                self.tokens.append(values.get("value"))

    parser = TokenParser()
    parser.feed(html)

    ok(
        bool(parser.tokens)
        and len(set(parser.tokens)) == 1,
        "Actual rendered CSRF extracted"
    )

    token = parser.tokens[0]

    form = {
        "terminal_id": "1",
        "csrf": token,
        "action": "delete_all",
        "snapshot_request_id": request_id,
        "reason": "Isolated HTTP approval test",
        "confirmation": "CLEAR ALL",
    }

    wrong = dict(form, confirmation="yes")

    ok(
        client.post(endpoint, data=wrong).status_code == 400,
        "Missing explicit Clear All confirmation rejected"
    )

    wrong = dict(
        form,
        snapshot_request_id=str(uuid.uuid4()),
    )

    ok(
        client.post(endpoint, data=wrong).status_code == 409,
        "Outdated snapshot approval rejected through HTTP"
    )

    wrong = dict(form, physical_inventory="[1,2,3]")

    ok(
        client.post(endpoint, data=wrong).status_code == 400,
        "Browser-supplied inventory rejected"
    )

    response = client.post(endpoint, data=form)

    ok(
        response.status_code == 303,
        "Actual authorized approval POST accepted"
    )

    from services.terminal_maintenance_approval_v1 import TABLE

    fixture = sqlite3.connect(fixture_path)

    try:
        rows = fixture.execute(
            "SELECT state,action,dispatched_at "
            "FROM " + TABLE +
            " WHERE terminal_id=1 AND state='approved'"
        ).fetchall()

        ok(
            rows == [("approved", "delete_all", None)],
            "HTTP approval committed without physical dispatch"
        )

        ok(
            sorted(
                fixture.execute(
                    "PRAGMA foreign_key_check"
                ).fetchall(),
                key=repr,
            ) == baseline_fk,
            "No new foreign key violations"
        )

        ok(
            fixture.execute(
                "PRAGMA integrity_check"
            ).fetchall() == [("ok",)],
            "Isolated database integrity"
        )

    finally:
        fixture.close()

    ok(
        client.post(endpoint, data=form).status_code == 409,
        "Duplicate approval rejected through HTTP"
    )

    response = client.get(endpoint + "?terminal_id=1")

    ok(
        response.status_code == 200
        and "Waiting for the terminal" in response.get_data(as_text=True)
        and "Approve Clear All" not in response.get_data(as_text=True),
        "Pending approval displayed and additional controls blocked"
    )

    with client.session_transaction() as browser:
        browser["_user_id"] = "2147483647"

    ok(
        client.get(endpoint).status_code == 403,
        "Unauthorized actor cannot read scanner management"
    )

# Installation only after all isolated tests pass.

route_backup = work / "enrollment_http_v27.py.original"
route_backup.write_bytes(original)

route_candidate = work / "enrollment_http_v27.py.candidate"
route_candidate.write_bytes(fixed.encode("utf-8"))

ok(
    sha(route_backup) == expected[route],
    "Original route backup verified"
)

ok(
    sha(route) == expected[route],
    "Production route unchanged before installation"
)

ok(
    all(
        sha(path) == digest
        for path, digest in protected.items()
    ),
    "Protected production files unchanged before installation"
)

def atomic_write(path, content):
    temporary = path.with_name(
        path.name + ".wccr_install_tmp"
    )

    created = False

    try:
        with temporary.open("xb") as stream:
            created = True
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(temporary, path)

    finally:
        if created and temporary.exists():
            temporary.unlink()

installed = False
route_changed = False

try:
    ok(not target.exists(), "HTTP target still absent")

    atomic_write(target, candidate.read_bytes())
    installed = True

    ok(
        sha(target) == sha(candidate),
        "Installed management HTTP module verified"
    )

    atomic_write(route, route_candidate.read_bytes())
    route_changed = True

    ok(
        sha(route) == sha(route_candidate),
        "Installed route and navigation verified"
    )

    for path in (target, route):
        compile(path.read_bytes(), str(path), "exec")

    ok(
        True,
        "Installed Python syntax verified"
    )

    ok(
        all(
            sha(path) == digest
            for path, digest in protected.items()
        ),
        "All unrelated production sources preserved"
    )

except BaseException:
    if route_changed:
        atomic_write(route, original)

    if installed and target.exists():
        target.unlink()

    print("INSTALLATION_ROLLBACK_EXECUTED=YES")
    raise

print()
print("=" * 76)
print("FINAL SCANNER MANAGEMENT HTTP + UI")
print("=" * 76)
print("CORE_CHECKS_PASS:", checks)
print("PROTECTED_FILES:", len(protected))
print("MANAGEMENT_HTTP_SHA256:", sha(target))
print("ENROLLMENT_HTTP_SHA256:", sha(route))
print("ADMIN_HTTP_ROUTE_INSTALLED=YES")
print("MANAGEMENT_UI_INSTALLED=YES")
print("FINGERPRINT_MANAGEMENT_NAVIGATION=YES")
print("SESSION_BOUND_CSRF=PASS")
print("ACTOR_BOUND_CSRF=PASS")
print("TERMINAL_BOUND_CSRF=PASS")
print("ACTUAL_HTTP_APPROVAL_TEST=PASS")
print("APPROVAL_WITHOUT_DISPATCH=PASS")
print("DUPLICATE_APPROVAL_PROTECTION=PASS")
print("ORIGINAL_ROUTES_PRESERVED=YES")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("LIVE_HTTP_VERIFICATION=PENDING")
print("ANDROID_INVENTORY_INTEGRATION=PENDING")
print("SCANNER_MANAGEMENT_UI=PASS")