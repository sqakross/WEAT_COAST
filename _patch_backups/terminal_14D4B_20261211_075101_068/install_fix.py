import ast
import hashlib
import pathlib
import sys
import copy
import time

target = pathlib.Path(sys.argv[1])
source = target.read_bytes().decode("utf-8-sig")
source = source.replace("\r\n", "\n")

MARKER = "WCCR_INVENTORY_APPROVAL_REVISION_V1"

if MARKER in source:
    raise RuntimeError("Patch already installed")


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError("Non-unique anchor: " + old[:100])
    return text.replace(old, new, 1)


candidate = replace_once(
    source,
    "import sqlite3\nimport time",
    "import sqlite3\nimport time\n"
    "import hashlib\nimport hmac\nimport json",
)

helper = '''

# WCCR_INVENTORY_APPROVAL_REVISION_V1

def _inventory_approval_revision(
    snapshot,
    bindings,
    actor_id,
    terminal_id,
):
    document = {
        "version": 1,
        "actor_id": actor_id,
        "terminal_id": terminal_id,
        "terminal_uid": snapshot["terminal_uid"],
        "scanner_uid": snapshot["scanner_uid"],
        "key_id": snapshot["key_id"],
        "physical_inventory": sorted(
            snapshot["physical_inventory"]
        ),
        "bindings": sorted(
            (
                item["fingerprint_id"],
                item["user_id"],
                item["state"],
            )
            for item in bindings
        ),
    }

    raw = json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")

    return hashlib.sha256(raw).hexdigest()


def _inventory_approval_token(
    snapshot,
    bindings,
    actor_id,
    terminal_id,
):
    revision = _inventory_approval_revision(
        snapshot,
        bindings,
        actor_id,
        terminal_id,
    )

    return "v1:" + str(snapshot["captured_at"]) + ":" + revision


def _inventory_approval_matches(
    token,
    snapshot,
    bindings,
    actor_id,
    terminal_id,
    now,
):
    if type(token) is not str:
        return False

    parts = token.split(":")

    if len(parts) != 3 or parts[0] != "v1":
        return False

    if not parts[1].isascii() or not parts[1].isdigit():
        return False

    if len(parts[1]) > 19:
        return False

    captured = int(parts[1])

    # Limit the lifetime of an opened approval form.
    if not 0 <= now - captured <= 120:
        return False

    if captured > snapshot["captured_at"]:
        return False

    if snapshot["fresh"] is not True:
        return False

    expected = _inventory_approval_revision(
        snapshot,
        bindings,
        actor_id,
        terminal_id,
    )

    if len(parts[2]) != 64 or not parts[2].isascii():
        return False

    return hmac.compare_digest(parts[2], expected)


'''

candidate = replace_once(
    candidate,
    "def _require_transaction(connection):",
    helper + "def _require_transaction(connection):",
)

candidate = replace_once(
    candidate,
    '"snapshot_request_id": snapshot["request_id"],',
    '''"snapshot_request_id": _inventory_approval_token(
            snapshot,
            bindings,
            actor_id,
            terminal_id,
        ),''',
)

old_guard = '''    if snapshot["request_id"] != snapshot_request_id:

        raise ValueError(
            "Scanner inventory changed; refresh required"
        )'''

new_guard = '''    if not _inventory_approval_matches(
        snapshot_request_id,
        snapshot,
        _bindings(connection, terminal_id),
        actor_id,
        terminal_id,
        now,
    ):

        raise ValueError(
            "Scanner inventory changed; refresh required"
        )'''

candidate = replace_once(
    candidate,
    old_guard,
    new_guard,
)

tree = ast.parse(candidate)

compile(candidate, str(target), "exec")

print("PASS: Candidate Python syntax")

# Verify that all unrelated functions remain unchanged.

original_tree = ast.parse(source)

original_functions = {
    node.name: ast.dump(node, include_attributes=False)
    for node in original_tree.body
    if isinstance(node, ast.FunctionDef)
}

candidate_functions = {
    node.name: ast.dump(node, include_attributes=False)
    for node in tree.body
    if isinstance(node, ast.FunctionDef)
}

for name, original in original_functions.items():
    if name in ("management_state", "approve_management"):
        continue

    if candidate_functions.get(name) != original:
        raise RuntimeError("Unrelated function changed: " + name)

print("PASS: Unrelated functions preserved")

# Execute only the new pure validation helpers.
# No production imports and no database connection.

names = {
    "_inventory_approval_revision",
    "_inventory_approval_token",
    "_inventory_approval_matches",
}

test_tree = ast.Module(
    body=[
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in names
    ],
    type_ignores=[],
)

import hmac
import json

namespace = {
    "hashlib": hashlib,
    "hmac": hmac,
    "json": json,
}

exec(
    compile(test_tree, "<isolated-tests>", "exec"),
    namespace,
)

make_token = namespace["_inventory_approval_token"]
matches = namespace["_inventory_approval_matches"]

now = int(time.time())

snapshot = {
    "terminal_uid": "TEST_TERMINAL",
    "scanner_uid": "TEST_SCANNER",
    "key_id": "TEST_KEY",
    "request_id": "REQUEST_A",
    "physical_inventory": [1, 2, 3],
    "captured_at": now - 10,
    "fresh": True,
}

bindings = [
    {
        "fingerprint_id": 3,
        "user_id": 6,
        "state": "recovery_required",
    }
]

token = make_token(snapshot, bindings, 10, 1)


def check(label, condition):
    if condition is not True:
        raise RuntimeError("Test failed: " + label)
    print("PASS: " + label)


check(
    "Original inventory accepted",
    matches(token, snapshot, bindings, 10, 1, now),
)

updated = copy.deepcopy(snapshot)
updated["request_id"] = "REQUEST_B"
updated["captured_at"] = now

check(
    "New request ID with unchanged inventory accepted",
    matches(token, updated, bindings, 10, 1, now),
)

for field, value, label in (
    ("physical_inventory", [1, 2], "Removed fingerprint rejected"),
    ("physical_inventory", [1, 2, 4], "Changed fingerprint rejected"),
    ("physical_inventory", [1, 2, 3, 4], "Added fingerprint rejected"),
    ("scanner_uid", "OTHER", "Changed scanner rejected"),
    ("terminal_uid", "OTHER", "Changed terminal identity rejected"),
    ("key_id", "OTHER", "Changed signing key rejected"),
    ("fresh", False, "Stale inventory rejected"),
):
    changed = copy.deepcopy(updated)
    changed[field] = value

    check(
        label,
        not matches(token, changed, bindings, 10, 1, now),
    )

changed_bindings = copy.deepcopy(bindings)
changed_bindings[0]["state"] = "active"

check(
    "Changed binding state rejected",
    not matches(token, updated, changed_bindings, 10, 1, now),
)

changed_bindings = copy.deepcopy(bindings)
changed_bindings[0]["user_id"] = 99

check(
    "Changed employee binding rejected",
    not matches(token, updated, changed_bindings, 10, 1, now),
)

check(
    "Different administrator rejected",
    not matches(token, updated, bindings, 11, 1, now),
)

check(
    "Different terminal rejected",
    not matches(token, updated, bindings, 10, 2, now),
)

check(
    "Expired approval form rejected",
    not matches(token, updated, bindings, 10, 1, now + 121),
)

check(
    "Legacy request ID rejected",
    not matches("REQUEST_A", updated, bindings, 10, 1, now),
)

check(
    "Malformed token rejected",
    not matches("invalid", updated, bindings, 10, 1, now),
)

check(
    "Modified revision rejected",
    not matches(
        token[:-64] + "0" * 64,
        updated,
        bindings,
        10,
        1,
        now,
    ),
)

# Preserve the existing authorization and deletion policy.

for required in (
    "_require_transaction(connection)",
    "authorize = _authorize(",
    "housekeeping(",
    "snapshot = require_fresh_snapshot(",
    "if _pending(connection, terminal_id) is not None:",
    "plan_delete(",
    "result = approve(",
):
    if required not in candidate:
        raise RuntimeError("Missing existing guard: " + required)

print("PASS: Existing authorization and policy guards preserved")

# Install only after all isolated tests pass.

original_bytes = target.read_bytes()

try:
    target.write_bytes(candidate.encode("utf-8"))

    installed = target.read_text(encoding="utf-8")

    if installed != candidate:
        raise RuntimeError("Installed source mismatch")

    compile(installed, str(target), "exec")

except BaseException:
    target.write_bytes(original_bytes)
    raise

print("PASS: Inventory approval revision installed")
print(
    "SHA256 AFTER:",
    hashlib.sha256(target.read_bytes()).hexdigest().upper(),
)