import ast
import hashlib
import os
import sys
import threading
import sqlite3

from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
from flask import Flask, request

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

target = root / "mobile_api/enrollment_api_v1.py"
ui = root / "mobile_api/enrollment_http_v27.py"

EXPECTED_API = (
    "05053A48FDCA8090F5CAF5BEB6FFF78A420"
    "69B5FB039A88CC0C94734381828C1"
)

EXPECTED_UI = (
    "F1FE05F2B5FA88D450606A408B11FD0222"
    "EBE73A2720EC9D287ED19A28CF2C13"
)

MARKER = "WCCR_FINGERPRINT_READ_RATE_V1"

count = 0

def check(condition, label):
    global count
    if not condition:
        raise RuntimeError(label)
    count += 1
    print("PASS:", label, flush=True)

def digest(data):
    return hashlib.sha256(data).hexdigest().upper()

def node(source, name):
    found = [
        n for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef)
        and n.name == name
    ]
    if len(found) != 1:
        raise RuntimeError("Function anchor: " + name)
    return found[0]

def segment(source, name):
    return ast.get_source_segment(
        source, node(source, name)
    )

def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError("Unexpected anchor: " + old)
    return source.replace(old, new, 1)

print("WCCR TERMINAL - STEP 2.28D.10D FIX 4")
print("=" * 80)
print("MODE: RATE LIMIT INSTALL + CORE TEST")
print("DATABASE MODIFICATION: NO")
print("ANDROID MODIFICATION: NO")

original = target.read_bytes()
ui_original = ui.read_bytes()

check(
    digest(original) == EXPECTED_API,
    "Approved API checkpoint"
)

check(
    digest(ui_original) == EXPECTED_UI,
    "Approved dual CSRF UI checkpoint"
)

raw = original.decode("utf-8")
newline = "\r\n" if "\r\n" in raw else "\n"
source = raw.replace("\r\n", "\n")

check(
    MARKER not in source,
    "Patch not previously installed"
)

check(
    "_LIMIT_WINDOW = 60" in source
    and "_LIMIT_COUNT = 12" in source,
    "Original rate limit configuration"
)

old_rate = segment(source, "_rate_allowed")

check(
    'key = (str(current_user.id), request.remote_addr or "")'
    in old_rate,
    "Original actor and IP identity"
)

check(
    "if len(values) >= _LIMIT_COUNT:" in old_rate,
    "Original limit enforcement"
)

new_rate = replace_once(
    old_rate,
    '    key = (str(current_user.id), request.remote_addr or "")',
    '''    key = (str(current_user.id), request.remote_addr or "")
    limit = _LIMIT_COUNT

    # WCCR_FINGERPRINT_READ_RATE_V1
    # Only authenticated fingerprint status reads
    # receive a separate bounded request budget.
    if (
        request.method == "GET"
        and request.path ==
            "/api/mobile/admin/v2/terminals/fingerprints"
        and (request.endpoint or "").rsplit(".", 1)[-1]
            == "wccr_fingerprint_management_v1"
    ):
        key = key + ("fingerprint_status_read",)
        limit = 60'''
)

new_rate = replace_once(
    new_rate,
    "if len(values) >= _LIMIT_COUNT:",
    "if len(values) >= limit:"
)

candidate = replace_once(
    source, old_rate, new_rate
)

compile(candidate, str(target), "exec")

check(True, "Candidate Python syntax")

for name in (
    "_guard",
    "_authorized",
    "_csrf_valid",
    "_csrf_token",
    "_csrf_serializer",
    "_error"
):
    check(
        segment(candidate, name) ==
        segment(source, name),
        "Protected function unchanged: " + name
    )

check(
    candidate.replace(new_rate, old_rate, 1) == source,
    "Only rate limiter function modified"
)

# Isolated tests of actual candidate function.

app = Flask("wccr_rate_core")

fp_path = (
    "/api/mobile/admin/v2/terminals/fingerprints"
)

other_path = "/api/mobile/admin/enrollment/begin"

app.add_url_rule(
    fp_path,
    endpoint="wccr_fingerprint_management_v1",
    view_func=lambda: "",
    methods=["GET", "POST"]
)

app.add_url_rule(
    other_path,
    endpoint="other_admin",
    view_func=lambda: "",
    methods=["GET", "POST"]
)

app.add_url_rule(
    "/wrong-path",
    endpoint="wrong_endpoint",
    view_func=lambda: "",
    methods=["GET"]
)

clock = SimpleNamespace(value=1000.0)

namespace = {
    "request": request,
    "current_user": SimpleNamespace(id=1),
    "time": SimpleNamespace(
        monotonic=lambda: clock.value
    ),
    "_LIMIT_WINDOW": 60,
    "_LIMIT_COUNT": 12,
    "_lock": threading.Lock(),
    "_attempts": defaultdict(list),
}

exec(
    compile(
        ast.Module(
            body=[node(candidate, "_rate_allowed")],
            type_ignores=[]
        ),
        "<rate-core>",
        "exec"
    ),
    namespace
)

rate = namespace["_rate_allowed"]

def allowed(
    path=fp_path,
    method="GET",
    actor=1,
    ip="127.0.0.1"
):
    with app.test_request_context(
        path,
        method=method,
        environ_base={"REMOTE_ADDR": ip}
    ):
        namespace["current_user"] = (
            SimpleNamespace(id=actor)
        )
        return rate()

check(
    all(allowed() for _ in range(60)),
    "60 fingerprint status reads accepted"
)

check(
    not allowed(),
    "61st fingerprint status read rejected"
)

check(
    all(
        allowed(method="POST")
        for _ in range(12)
    ),
    "Status reads do not consume POST budget"
)

check(
    not allowed(method="POST"),
    "13th mutation request rejected"
)

check(
    not allowed(other_path, "POST"),
    "Other mutations retain original shared budget"
)

check(
    not allowed(other_path, "GET"),
    "Other GET requests retain original shared budget"
)

check(
    allowed(actor=2),
    "Different administrator has independent read budget"
)

check(
    allowed(ip="127.0.0.2"),
    "Different IP has independent read budget"
)

check(
    allowed(method="POST", actor=2),
    "Different administrator retains mutation access"
)

check(
    not allowed("/wrong-path"),
    "Unrelated endpoint cannot use status read budget"
)

clock.value += 59

check(
    not allowed(),
    "Read limit remains active before expiry"
)

check(
    not allowed(method="POST"),
    "Mutation limit remains active before expiry"
)

clock.value += 2

check(
    allowed(),
    "Read budget recovers after window"
)

check(
    allowed(method="POST"),
    "Mutation budget recovers after window"
)

# Normal UI polling must not exhaust mutation budget.

namespace["_attempts"].clear()

for second in range(180):
    clock.value = 2000.0 + second

    if second % 2 == 0:
        if not allowed():
            raise RuntimeError(
                "Normal polling unexpectedly blocked"
            )

check(
    True,
    "Three minutes of two-second polling accepted"
)

check(
    all(
        allowed(method="POST")
        for _ in range(12)
    ),
    "Polling preserves full mutation budget"
)

check(
    not allowed(method="POST"),
    "Mutation protection remains enforced"
)

# Read existing job without modifying production SQLite.

db = root / "instance/inventory.db"

conn = sqlite3.connect(
    db.resolve().as_uri() + "?mode=ro",
    uri=True,
    timeout=5
)

try:
    conn.execute("PRAGMA query_only=ON")

    jobs = conn.execute(
        """
        SELECT id, terminal_id, user_id,
               state, binding_id, finger_slot
        FROM wccr_terminal_enrollment_intent_v1
        WHERE terminal_id=? AND user_id=?
        ORDER BY id
        """,
        (1, 6)
    ).fetchall()

    print("\nEXISTING TEST ENROLLMENT")

    for job in jobs:
        print(
            "INTENT:", job[0],
            "TERMINAL:", job[1],
            "USER:", job[2],
            "STATE:", job[3],
            "BINDING:", job[4],
            "SLOT:", job[5]
        )

    check(
        any(job[0] == 1 for job in jobs),
        "Existing enrollment intent preserved"
    )

    print("\nEXISTING FINGERPRINT STATE")

    rows = conn.execute(
        """
        SELECT id, fingerprint_id, state
        FROM wccr_terminal_fingerprint_v1
        WHERE terminal_id=? AND user_id=?
        """,
        (1, 6)
    ).fetchall()

    for row in rows:
        print(
            "ROW:", row[0],
            "FINGERPRINT ID:", row[1],
            "STATE:", row[2]
        )

finally:
    conn.close()

check(True, "Database inspected read-only")

# Install only after all tests pass.

data = candidate.replace(
    "\n", newline
).encode("utf-8")

saved = backup / "enrollment_api_v1.original.py"
saved.write_bytes(original)

check(
    saved.read_bytes() == original,
    "Rollback backup verified"
)

check(
    target.read_bytes() == original,
    "Production API unchanged during tests"
)

check(
    ui.read_bytes() == ui_original,
    "Fingerprint UI unchanged during tests"
)

temp = target.with_name(
    target.name + ".wccr_rate_install_tmp"
)

if temp.exists():
    raise RuntimeError("Unexpected temporary file")

installed = False

try:
    temp.write_bytes(data)
    os.replace(temp, target)
    installed = True

    check(
        target.read_bytes() == data,
        "Installed rate limiter verified"
    )

    compile(
        target.read_bytes(),
        str(target),
        "exec"
    )

    check(
        ui.read_bytes() == ui_original,
        "Dual CSRF UI preserved"
    )

    check(
        saved.read_bytes() == original,
        "Rollback checkpoint preserved"
    )

except BaseException:
    if installed and target.read_bytes() == data:
        rollback = target.with_name(
            target.name + ".wccr_rate_rollback_tmp"
        )
        rollback.write_bytes(original)
        os.replace(rollback, target)
        print("ROLLBACK: COMPLETE")
    raise

finally:
    if temp.exists():
        temp.unlink()

print("\n" + "=" * 80)
print("CORE CHECKS:", count)
print("FINGERPRINT STATUS GET: 60 PER MINUTE")
print("ORIGINAL API LIMIT: 12 PER MINUTE")
print("RATE LIMIT DISABLED: NO")
print("AUTHORIZATION MODIFIED: NO")
print("CSRF MODIFIED: NO")
print("DATABASE MODIFIED: NO")
print("ANDROID MODIFIED: NO")
print("SHA256 AFTER:", digest(target.read_bytes()))
print("BACKUP:", backup)
print("INSTALLATION COMPLETE")
print("ERP RESTART REQUIRED")