import ast
import hashlib
import os
import sys
from pathlib import Path

from flask import Flask, request, session, render_template_string
from types import SimpleNamespace
from itsdangerous import (
    URLSafeTimedSerializer,
    BadSignature,
    SignatureExpired,
)

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

ui = root / "mobile_api/enrollment_http_v27.py"
api = root / "mobile_api/enrollment_api_v1.py"

marker = "WCCR_FINGERPRINT_DUAL_CSRF_V1"

count = 0

def check(condition, label):
    global count
    if not condition:
        raise RuntimeError(label)
    count += 1
    print("PASS:", label, flush=True)

def digest(data):
    return hashlib.sha256(data).hexdigest().upper()

def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(
            "Unexpected source anchor: " + old[:100]
        )
    return source.replace(old, new, 1)

def function_node(source, name):
    nodes = [
        n for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef)
        and n.name == name
    ]
    if len(nodes) != 1:
        raise RuntimeError("Function anchor: " + name)
    return nodes[0]

original = {
    ui: ui.read_bytes(),
    api: api.read_bytes(),
}

check(
    digest(original[ui]) ==
    "62593BC588E0B6AC688153CE5C87BEB3DB99F9EC6AEC62822FA6E520EA15525F",
    "Fingerprint UI checkpoint"
)

ui_text = original[ui].decode("utf-8")
api_text = original[api].decode("utf-8")

check(
    marker not in ui_text and marker not in api_text,
    "Patch not previously installed"
)

ui_newline = "\r\n" if "\r\n" in ui_text else "\n"
api_newline = "\r\n" if "\r\n" in api_text else "\n"

ui_text = ui_text.replace("\r\n", "\n")
api_text = api_text.replace("\r\n", "\n")

guard = function_node(api_text, "_guard")
validator = function_node(api_text, "_csrf_valid")
generator = function_node(api_text, "_csrf_token")

guard_text = ast.get_source_segment(api_text, guard)

check(
    '_authorized()' in guard_text
    and '_rate_allowed()' in guard_text
    and '_csrf_valid()' in guard_text,
    "Original authorization and rate guard"
)

route = function_node(
    ui_text,
    "wccr_fingerprint_management_v1"
)

route_text = ast.get_source_segment(ui_text, route)

check(
    'request.form.get("csrf","")' in route_text
    and 'hmac.compare_digest(' in route_text
    and 'create_enrollment_intent(' in route_text,
    "Original fingerprint CSRF protection"
)

# Keep the existing signed-token validator.
# Accept a form token only on the exact fingerprint route.

old = '    token = request.headers.get("X-WCCR-CSRF", "")'

new = '''    token = request.headers.get("X-WCCR-CSRF", "")

    # WCCR_FINGERPRINT_DUAL_CSRF_V1
    if (
        not token
        and request.method == "POST"
        and request.path ==
            "/api/mobile/admin/v2/terminals/fingerprints"
        and (request.endpoint or "").rsplit(".", 1)[-1]
            == "wccr_fingerprint_management_v1"
        and request.mimetype ==
            "application/x-www-form-urlencoded"
    ):
        values = request.form.getlist("wccr_admin_csrf")
        if len(values) != 1:
            return False
        token = values[0]'''

validator_text = ast.get_source_segment(
    api_text, validator
)

validator_new = replace_once(
    validator_text, old, new
)

api_candidate = replace_once(
    api_text, validator_text, validator_new
)

check(
    ast.get_source_segment(
        api_candidate,
        function_node(api_candidate, "_guard")
    ) == guard_text,
    "Original admin guard unchanged"
)

# Add the existing signed admin token to the HTML form.
# Preserve the independent fingerprint-specific token.

tree = ast.parse(ui_text)

templates = [
    n for n in tree.body
    if isinstance(n, ast.Assign)
    and any(
        isinstance(t, ast.Name)
        and t.id == "_WCCR_FINGERPRINT_PAGE_V1"
        for t in n.targets
    )
]

check(len(templates) == 1, "Unique fingerprint template")

template_node = templates[0]
template = ast.literal_eval(template_node.value)

old_html = (
    '<input type="hidden" name="csrf"\n'
    'value="{{ csrf }}">'
)

new_html = old_html + (
    '\n<input type="hidden" name="wccr_admin_csrf"\n'
    'value="{{ wccr_admin_csrf }}">'
    '\n<!-- WCCR_FINGERPRINT_DUAL_CSRF_V1 -->'
)

template_candidate = replace_once(
    template, old_html, new_html
)

lines = ui_text.splitlines(keepends=True)

check(
    template_node.lineno == template_node.end_lineno,
    "Expected template storage format"
)

lines[template_node.lineno - 1] = (
    "_WCCR_FINGERPRINT_PAGE_V1 = "
    + repr(template_candidate)
    + "\n"
)

ui_candidate = "".join(lines)

ui_candidate = replace_once(
    ui_candidate,
    "                csrf=csrf,\n"
    "                message=message,",
    "                csrf=csrf,\n"
    "                wccr_admin_csrf="
    "_wccr_fingerprint_admin_token() "
    "if can_register else \"\",\n"
    "                message=message,"
)

helper = '''def _wccr_fingerprint_admin_token():
    # WCCR_FINGERPRINT_DUAL_CSRF_V1
    from mobile_api.enrollment_api_v1 import _csrf_token
    from flask import abort

    token = _csrf_token()
    if not isinstance(token, str) or not token:
        abort(403)
    return token


'''

ui_candidate = replace_once(
    ui_candidate,
    "def _wccr_fingerprint_csrf(actor_id,terminal_id,user_id):",
    helper +
    "def _wccr_fingerprint_csrf(actor_id,terminal_id,user_id):"
)

compile(api_candidate, str(api), "exec")
compile(ui_candidate, str(ui), "exec")

check(True, "Both candidate modules compile")

# Confirm that the CSP-protected JavaScript is unchanged.

def script_body(html):
    return html.split("<script>", 1)[1].split(
        "</script>", 1
    )[0]

check(
    script_body(template_candidate) ==
    script_body(template),
    "Original JavaScript and CSP hash preserved"
)

for name in (
    "_wccr_fingerprint_csrf",
    "_wccr_fingerprint_admin_bridge",
    "_wccr_fingerprint_status",
    "admin_guard",
):
    check(
        ast.dump(function_node(ui_text, name)) ==
        ast.dump(function_node(ui_candidate, name)),
        "Protected function unchanged: " + name
    )

# CORE tests execute the actual candidate validator
# and original token generator in isolated Flask contexts.
# Production ERP and SQLite are not imported.

app = Flask("wccr_csrf_core_test")
app.secret_key = os.urandom(32)

from flask import current_app

namespace = {
    "request": request,
    "session": session,
    "current_app": current_app,
    "current_user": SimpleNamespace(id=1),
    "URLSafeTimedSerializer": URLSafeTimedSerializer,
    "BadSignature": BadSignature,
    "SignatureExpired": SignatureExpired,
}

for name in (
    "_csrf_serializer",
    "_csrf_token",
    "_csrf_valid",
):
    node = function_node(api_candidate, name)
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, "<core-test>", "exec"), namespace)

make_token = namespace["_csrf_token"]
valid = namespace["_csrf_valid"]

fingerprint_path = (
    "/api/mobile/admin/v2/terminals/fingerprints"
)

other_path = (
    "/api/mobile/admin/v2/enrollment/decision"
)

app.add_url_rule(
    fingerprint_path,
    endpoint="wccr_fingerprint_management_v1",
    view_func=lambda: "",
    methods=["GET", "POST"]
)

app.add_url_rule(
    other_path,
    endpoint="other_admin_endpoint",
    view_func=lambda: "",
    methods=["POST"]
)

with app.test_request_context(fingerprint_path):
    session["_id"] = "isolated-session-1"
    token = make_token()

    check(
        isinstance(token, str) and bool(token),
        "Original signed admin token generated"
    )

    rendered = render_template_string(
        template_candidate,
        terminals=[(1, "Test terminal")],
        employees=[(6, "TEST")],
        terminal_id=1,
        user_id=6,
        selected="TEST",
        status_label="Not Registered",
        status_class="unregistered",
        can_register=True,
        csrf="a" * 64,
        wccr_admin_csrf=token,
        message=""
    )

    check(
        'name="csrf"' in rendered
        and 'value="' + "a" * 64 + '"' in rendered,
        "Original fingerprint token rendered"
    )

    check(
        'name="wccr_admin_csrf"' in rendered
        and 'value="' + token + '"' in rendered,
        "Signed admin token rendered"
    )

def test_request(
    label,
    expected,
    *,
    path=fingerprint_path,
    method="POST",
    data=None,
    headers=None,
    sid="isolated-session-1",
    uid=1,
    content_type=None
):
    with app.test_request_context(
        path,
        method=method,
        data=data,
        headers=headers,
        content_type=content_type
    ):
        session["_id"] = sid
        namespace["current_user"] = SimpleNamespace(id=uid)
        check(valid() is expected, label)

form = {"wccr_admin_csrf": token}

test_request(
    "Valid fingerprint form accepted",
    True,
    data=form
)

test_request(
    "Missing token rejected",
    False,
    data={"csrf": "a" * 64}
)

test_request(
    "Fake token rejected",
    False,
    data={"wccr_admin_csrf": "fake"}
)

test_request(
    "Wrong session rejected",
    False,
    data=form,
    sid="different-session"
)

test_request(
    "Wrong actor rejected",
    False,
    data=form,
    uid=2
)

test_request(
    "Other endpoint rejects form token",
    False,
    path=other_path,
    data=form
)

test_request(
    "Existing API header remains accepted",
    True,
    path=other_path,
    headers={"X-WCCR-CSRF": token}
)

test_request(
    "Invalid header cannot fall back to form",
    False,
    data=form,
    headers={"X-WCCR-CSRF": "invalid"}
)

test_request(
    "GET cannot use form token",
    False,
    method="GET",
    data=form
)

from werkzeug.datastructures import MultiDict

test_request(
    "Duplicate admin token rejected",
    False,
    data=MultiDict([
        ("wccr_admin_csrf", token),
        ("wccr_admin_csrf", token),
    ])
)

test_request(
    "Multipart token rejected",
    False,
    data=form,
    content_type="multipart/form-data"
)

test_request(
    "Oversized token rejected",
    False,
    data={"wccr_admin_csrf": "a" * 2049}
)

# Confirm the independent fingerprint token still
# rejects a different employee or terminal.

fp_node = function_node(
    ui_candidate, "_wccr_fingerprint_csrf"
)

fp_ns = {}

exec(
    compile(
        ast.Module(body=[fp_node], type_ignores=[]),
        "<fingerprint-test>",
        "exec"
    ),
    fp_ns
)

fp = fp_ns["_wccr_fingerprint_csrf"]

with app.test_request_context(fingerprint_path):
    first = fp(1, 1, 6)

    check(
        first == fp(1, 1, 6),
        "Fingerprint token stable within session"
    )

    check(
        first != fp(1, 1, 7),
        "Fingerprint token bound to employee"
    )

    check(
        first != fp(1, 2, 6),
        "Fingerprint token bound to terminal"
    )

candidates = {
    ui: ui_candidate.replace(
        "\n", ui_newline
    ).encode("utf-8"),
    api: api_candidate.replace(
        "\n", api_newline
    ).encode("utf-8"),
}

for path, data in original.items():
    saved = backup / (path.stem + ".original.py")
    saved.write_bytes(data)

    check(
        saved.read_bytes() == data,
        "Backup verified: " + path.name
    )

    check(
        path.read_bytes() == data,
        "Production checkpoint: " + path.name
    )

installed = []

try:
    for path, data in candidates.items():

        if path.read_bytes() != original[path]:
            raise RuntimeError(
                "Concurrent source modification"
            )

        temp = path.with_name(
            path.name + ".wccr_install_tmp"
        )

        if temp.exists():
            raise RuntimeError("Unexpected temporary file")

        temp.write_bytes(data)
        os.replace(temp, path)
        installed.append(path)

        check(
            path.read_bytes() == data,
            "Installed source verified: " + path.name
        )

        compile(path.read_bytes(), str(path), "exec")

        print(
            "SHA256 AFTER:",
            path.name,
            digest(data),
            flush=True
        )

except BaseException:
    for path in reversed(installed):
        if path.read_bytes() == candidates[path]:
            temp = path.with_name(
                path.name + ".wccr_rollback_tmp"
            )
            temp.write_bytes(original[path])
            os.replace(temp, path)
            print("ROLLBACK:", path.name, flush=True)
    raise

print("CORE CHECKS:", count, flush=True)
print("DATABASE MODIFIED: NO", flush=True)
print("ANDROID MODIFIED: NO", flush=True)
print("CSRF PROTECTION DISABLED: NO", flush=True)
print("BACKUP:", backup, flush=True)
print("INSTALLATION COMPLETE", flush=True)