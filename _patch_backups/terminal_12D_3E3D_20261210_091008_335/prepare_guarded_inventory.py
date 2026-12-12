import ast
import hashlib
import pathlib
import sys

root = pathlib.Path(sys.argv[1]).resolve()
runner = pathlib.Path(sys.argv[2]).resolve()

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

def require(value, label):
    if not value:
        raise AssertionError(label)
    print("PASS:", label, flush=True)

fixture = (
    root / "_patch_backups" /
    "terminal_12D_3D3C_FIX3_20261210_084738_920" /
    "test_guarded_maintenance_fix3.py"
)

require(
    sha(fixture) ==
    "61448B44A904816424D108763CE0B3BECB03DE98E23311C98BDDE94A8E90969F",
    "Exact successful guarded fixture verified"
)

source = fixture.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

boundary = []

for node in tree.body:

    if not isinstance(node, ast.Assign):
        continue

    if (
        any(
            isinstance(target, ast.Name)
            and target.id == "service"
            for target in node.targets
        )
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "MaintenanceHttpService"
    ):

        boundary.append(node)

require(
    len(boundary) == 1,
    "Exact guarded session fixture boundary"
)

prefix = "".join(
    source.splitlines(keepends=True)[
        :boundary[0].lineno - 1
    ]
)

require(
    "session_service.challenge(" in prefix
    and "session_service.complete(" in prefix
    and 'session["status"] == "active"' in prefix,
    "Complete genuine challenge and session retained"
)

require(
    'sqlite3.connect(":memory:")' in prefix
    and '?mode=ro' in prefix
    and 'production.backup(db)' in prefix,
    "Read-only production access retained"
)

require(
    "def create_approval(" not in prefix
    and "def request(" not in prefix,
    "Previous maintenance tests excluded"
)

extension = r'''

# WCCR ACTUAL GUARDED INVENTORY INTEGRATION

import importlib.util
import json

from services import (
    terminal_scanner_inventory_runtime_v1 as inventory_runtime,
)

from services import (
    terminal_scanner_inventory_payload_v1 as inventory_payload,
)

candidate = (
    root / "_patch_backups" /
    "terminal_12D_3E3A_FIX1_20261210_090212_627" /
    "terminal_scanner_inventory_http_v1.py"
)

migration = (
    root / "_patch_backups" /
    "terminal_12D_3E3A_FIX1_20261210_090212_627" /
    "wccrterminal13_scanner_inventory.py"
)

checkpoints = {
    candidate:
        "B0D46CD99F864AE322A8641E81BBCF26E8FE5429621976061299A19C3D98B390",

    migration:
        "A30E9573C5BB7AC14D6EBF31B4C204BE63F17B08D808BFC799966B5ACAB2080F",

    services / "terminal_scanner_inventory_runtime_v1.py":
        "839D5A7E373D942068EDDD3B232C9750451F41CD1A92CB5878913597998853C1",

    services / "terminal_scanner_inventory_payload_v1.py":
        "8109BBF53F28C0726A3D6A07E0DD92D6D4576641ACEC6E9926D105B71F356BFD",

    services / "terminal_session_authorization_v1.py":
        "C14BA5F126773EFB465DF8F34819BE0B9807CDB582D0CD6EDA5A16105C77B712",

    root / "mobile_api" / "enrollment_http_v27.py":
        "3F7C674B5D830FB48B055D946F263B1ED67710C90D2CB0937EE305BC400239F9",
}

for path, digest_value in checkpoints.items():

    ok(
        sha(path) == digest_value,
        "Inventory checkpoint: " + path.name
    )

all_protected = {
    path: sha(path)
    for directory in (
        services,
        root / "mobile_api",
        root / "inventory",
        root / "migrations",
    )
    for path in directory.rglob("*.py")
}

spec = importlib.util.spec_from_file_location(
    "wccr_guarded_inventory_candidate",
    candidate,
)

inventory_http = importlib.util.module_from_spec(
    spec
)

spec.loader.exec_module(
    inventory_http
)

service = inventory_http.ScannerInventoryHttpService()

ok(
    db.execute(
        "PRAGMA database_list"
    ).fetchone()[2] == "",
    "Inventory test restricted to memory database"
)

ok(
    not db.in_transaction,
    "Guarded session transaction closed"
)

db.execute("BEGIN IMMEDIATE")

try:

    inventory_runtime.install(db)

    db.commit()

except BaseException:

    db.rollback()
    raise

ok(
    True,
    "Inventory schema installed on isolated ERP copy"
)

inventory_checks_start = checks

def make_request(
    ids,
    signer=None,
    captured_at=None,
    issued_at=None,
):

    if signer is None:
        signer = private_key

    current = int(time.time())

    if issued_at is None:
        issued_at = current

    if captured_at is None:
        captured_at = issued_at

    document = {
        "session_id": session["session_id"],
        "terminal_uid": terminal_uid,
        "scanner_uid": scanner_uid,
        "key_id": key_id,
        "session_token": session["session_token"],
        "request_id": str(uuid.uuid4()),
        "issued_at": issued_at,
        "payload": {
            "physical_inventory": list(ids),
            "physical_count": len(ids),
            "captured_at": captured_at,
        },
    }

    message = action_message(
        session_id=document["session_id"],
        terminal_uid=document["terminal_uid"],
        scanner_uid=document["scanner_uid"],
        key_id=document["key_id"],
        session_token=document["session_token"],
        request_id=document["request_id"],
        issued_at=document["issued_at"],
        action=inventory_payload.SIGNED_ACTION,
        payload=inventory_payload.canonical_bytes(
            document["payload"]
        ),
    )

    document["signature_hex"] = signer.sign(
        message,
        ec.ECDSA(hashes.SHA256()),
    ).hex()

    return document


def parse_document(document):

    raw = json.dumps(
        document,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return inventory_http._parse_inventory_request(
        raw
    )


def execute_document(document):

    return service.execute(
        db,
        parse_document(document),
    )


def reject_document(document, label):

    before = tuple(db.iterdump())

    try:

        execute_document(document)

    except crypto.SessionRejected:

        ok(True, label)

    else:

        raise AssertionError(
            "Unexpected acceptance: " + label
        )

    ok(
        not db.in_transaction,
        "Rejected request transaction closed"
    )

    ok(
        tuple(db.iterdump()) == before,
        "Rejected request preserved complete database"
    )


def read_snapshot():

    db.execute("BEGIN IMMEDIATE")

    try:

        return inventory_runtime.require_fresh_snapshot(
            db,
            terminal_id=terminal_id,
            now=int(time.time()),
        )

    finally:

        db.rollback()


# 1. Real guarded request with a wrong private key.

reject_document(
    make_request(
        [1, 2, 3],
        signer=wrong_key,
    ),
    "Wrong private key rejected by actual Inventory HTTP service"
)

# 2. Real signed payload altered after signing.

tampered = make_request(
    [1, 2, 3]
)

tampered["payload"]["physical_inventory"] = [
    1, 2, 4
]

reject_document(
    tampered,
    "Modified inventory rejected by actual Guarded Session"
)

# 3. Stale inventory signed with the correct key.

reject_document(
    make_request(
        [1, 2, 3],
        captured_at=int(time.time()) - 60,
    ),
    "Valid signature cannot authorize stale scanner inventory"
)

# 4. Wrong scanner identity.

bad_scanner = make_request(
    [1, 2, 3]
)

bad_scanner["scanner_uid"] = "AA:BB:CC:DD:EE:01"

reject_document(
    bad_scanner,
    "Wrong scanner identity rejected"
)

# 5. Wrong session token.

bad_token = make_request(
    [1, 2, 3]
)

bad_token["session_token"] = (
    "b" * 64
    if session["session_token"] != "b" * 64
    else "c" * 64
)

reject_document(
    bad_token,
    "Wrong session token rejected"
)

ok(
    db.execute(
        "SELECT COUNT(*) FROM " +
        inventory_runtime.TABLE
    ).fetchone()[0] == 0,
    "Rejected requests did not create inventory snapshot"
)

# 6. First real guarded inventory submission.

first = make_request(
    [1, 2, 3]
)

result = execute_document(first)

ok(
    result["state"] == "accepted",
    "Actual ScannerInventoryHttpService.execute accepted signed request"
)

ok(
    result["terminal_id"] == terminal_id,
    "Snapshot bound to authorized terminal"
)

ok(
    result["request_id"] == first["request_id"],
    "Snapshot bound to authenticated request"
)

ok(
    result["physical_count"] == 3,
    "Signed physical fingerprint count persisted"
)

ok(
    result["maintenance"] is None,
    "No nonexistent maintenance approval returned"
)

snapshot = read_snapshot()

ok(
    snapshot["physical_inventory"] == [1, 2, 3],
    "Actual guarded inventory committed"
)

ok(
    snapshot["key_id"] == key_id
    and snapshot["scanner_uid"] == scanner_uid,
    "Snapshot bound to active key and scanner"
)

# 7. Replay the exact same authenticated request.

reject_document(
    first,
    "Exact signed request replay rejected by full runtime"
)

# 8. Create an actual administrative approval
# on the isolated terminal using the real ERP authorization.

db.execute("BEGIN IMMEDIATE")

try:

    approved = approve(
        db,
        actor_id=actor_id,
        terminal_id=terminal_id,
        scanner_uid=scanner_uid,
        key_id=key_id,
        action="delete_all",
        target_id=None,
        physical_inventory=[1, 2, 3],
        reason="Isolated guarded inventory discovery test",
        now=int(time.time()),
        authorize=authorization(
            db,
            actor_id,
        ),
    )

    approval_id = (
        approved
        if type(approved) is str
        else approved["approval_id"]
    )

    ok(
        load(db, approval_id)["state"] == "approved",
        "Actual authorized maintenance approval created"
    )

    db.commit()

except BaseException:

    db.rollback()
    raise

# Ensure the new capture timestamp is newer.

deadline = time.monotonic() + 5

while int(time.time()) <= first["payload"]["captured_at"]:

    if time.monotonic() >= deadline:
        raise RuntimeError(
            "Server clock did not advance"
        )

    time.sleep(0.05)

second = make_request(
    [1, 2, 3]
)

result = execute_document(second)

ok(
    result["state"] == "accepted",
    "Second fresh signed inventory accepted"
)

pending = result["maintenance"]

ok(
    type(pending) is dict,
    "Pending maintenance discovered through guarded inventory"
)

ok(
    pending["approval_id"] == approval_id,
    "Correct terminal approval returned"
)

ok(
    pending["action"] == "delete_all"
    and pending["state"] == "approved",
    "Approval action and state preserved"
)

ok(
    load(db, approval_id)["state"] == "approved",
    "Inventory discovery did not dispatch deletion"
)

ok(
    load(db, approval_id)["dispatched_at"] is None,
    "No destructive operation authorized by discovery"
)

ok(
    read_snapshot()["request_id"] == second["request_id"],
    "New authenticated snapshot replaced previous snapshot"
)

reject_document(
    second,
    "Replay rejected while maintenance approval exists"
)

# 9. A fresh request containing an older capture
# must not replace the latest accepted inventory.

older_capture = first["payload"]["captured_at"] - 1

reject_document(
    make_request(
        [1, 2],
        captured_at=older_capture,
    ),
    "Older signed capture cannot overwrite latest inventory"
)

ok(
    read_snapshot()["physical_inventory"] == [1, 2, 3],
    "Rejected older capture preserved latest inventory"
)

# 10. Confirm inventory storage and discovery remain atomic.
# No physical delete command is issued.

ok(
    db.execute(
        "SELECT COUNT(*) FROM " +
        inventory_runtime.TABLE +
        " WHERE terminal_id=?",
        (terminal_id,),
    ).fetchone()[0] == 1,
    "Exactly one current snapshot per terminal"
)

ok(
    db.execute(
        "SELECT COUNT(*) FROM " +
        inventory_runtime.TABLE +
        " WHERE terminal_id=?",
        (original_terminal_id,),
    ).fetchone()[0] == 0,
    "Test snapshot did not affect registered TCL terminal"
)

ok(
    db.execute("""
        SELECT public_key_der,public_key_sha256
        FROM wccr_terminal_device_keys_v1
        WHERE key_id=?
    """, (original_key_id,)).fetchone() == original_key,
    "Original TCL key material unchanged"
)

ok(
    load(db, approval_id)["state"] == "approved",
    "Maintenance approval remains undispatched"
)

ok(
    sorted(
        db.execute(
            "PRAGMA foreign_key_check"
        ).fetchall(),
        key=repr,
    ) == baseline_fk,
    "No new foreign key violations"
)

ok(
    db.execute(
        "PRAGMA integrity_check"
    ).fetchall() == [("ok",)],
    "Complete isolated ERP database integrity"
)

db.close()

ok(
    all(
        sha(path) == digest_value
        for path, digest_value in all_protected.items()
    ),
    "All protected production files unchanged"
)

ok(
    all(
        sha(path) == digest_value
        for path, digest_value in protected.items()
    ),
    "Original guarded fixture protected sources unchanged"
)

print()
print("=" * 76)
print("FINAL GUARDED INVENTORY RESULT")
print("=" * 76)

print(
    "INVENTORY_CORE_CHECKS=" +
    str(checks - inventory_checks_start)
)

print("TOTAL_CHECKS_PASS=" + str(checks))
print("PROTECTED_FILES:", len(all_protected))
print("REAL_GUARDED_SESSION_TEST=PASS")
print("ACTUAL_INVENTORY_HTTP_EXECUTE_TEST=PASS")
print("FULL_GUARDED_SESSION_TEST=PASS")
print("REAL_ECDSA_INTEGRATION_TEST=PASS")
print("FULL_SESSION_REPLAY_PROTECTION=PASS")
print("SIGNED_INVENTORY_PERSISTENCE=PASS")
print("AUTHORIZED_APPROVAL_DISCOVERY=PASS")
print("DISCOVERY_WITHOUT_DISPATCH=PASS")
print("CROSS_TERMINAL_ISOLATION=PASS")
print("ORIGINAL_TCL_KEY_PRESERVED=YES")
print("PRODUCTION_SOURCE_WRITES=0")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("PRODUCTION_MIGRATION_APPLIED=NO")
print("HTTP_ROUTE_INSTALLED=NO")
print("LIVE_DELETE_ENABLED=NO")
'''

combined = prefix + "\n\n" + extension

ast.parse(combined)

compile(
    combined,
    str(runner),
    "exec",
)

require(
    True,
    "Complete guarded integration runner syntax"
)

runner.write_bytes(
    combined.encode("utf-8")
)

print("RUNNER_SHA256:", sha(runner))
print("GUARDED_RUNNER_PREPARED=YES")