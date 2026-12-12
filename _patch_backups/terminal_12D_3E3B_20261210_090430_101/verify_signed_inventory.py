import hashlib
import importlib.util
import json
import pathlib
import sqlite3
import sys
import time
import uuid

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

root = pathlib.Path(sys.argv[1]).resolve()
previous = pathlib.Path(sys.argv[2]).resolve()

sys.path.insert(0, str(root))

services = root / "services"

checks = 0

def ok(value, message):
    global checks
    if not value:
        raise AssertionError(message)
    checks += 1
    print("PASS:", message, flush=True)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

http_path = (
    previous /
    "terminal_scanner_inventory_http_v1.py"
)

migration_path = (
    previous /
    "wccrterminal13_scanner_inventory.py"
)

expected = {
    http_path:
        "B0D46CD99F864AE322A8641E81BBCF26E8FE5429621976061299A19C3D98B390",

    migration_path:
        "A30E9573C5BB7AC14D6EBF31B4C204BE63F17B08D808BFC799966B5ACAB2080F",

    services / "terminal_scanner_inventory_runtime_v1.py":
        "839D5A7E373D942068EDDD3B232C9750451F41CD1A92CB5878913597998853C1",

    services / "terminal_scanner_inventory_payload_v1.py":
        "8109BBF53F28C0726A3D6A07E0DD92D6D4576641ACEC6E9926D105B71F356BFD",

    services / "terminal_session_authorization_v1.py":
        "C14BA5F126773EFB465DF8F34819BE0B9807CDB582D0CD6EDA5A16105C77B712",

    services / "terminal_session_runtime_guard_v1.py":
        "307F634C73A715315580D618B115F0CFF69C6F8DF437FC4DAD62C87B3CF14616",

    root / "mobile_api" / "enrollment_http_v27.py":
        "3F7C674B5D830FB48B055D946F263B1ED67710C90D2CB0937EE305BC400239F9",
}

for path, digest in expected.items():
    ok(
        sha(path) == digest,
        "Checkpoint: " + path.name
    )

protected = {
    path: sha(path)
    for directory in (
        services,
        root / "mobile_api",
        root / "inventory",
        root / "migrations",
    )
    for path in directory.rglob("*.py")
}

from services import terminal_session_crypto_v1 as crypto

from services import terminal_session_authorization_v1 as auth

from services import terminal_scanner_inventory_payload_v1 as payload

from services import terminal_scanner_inventory_runtime_v1 as runtime

spec = importlib.util.spec_from_file_location(
    "inventory_http_candidate",
    http_path,
)

http = importlib.util.module_from_spec(spec)

spec.loader.exec_module(http)

now = int(time.time())

private_key = ec.generate_private_key(
    ec.SECP256R1()
)

wrong_key = ec.generate_private_key(
    ec.SECP256R1()
)

public_der = private_key.public_key().public_bytes(
    serialization.Encoding.DER,
    serialization.PublicFormat.SubjectPublicKeyInfo,
)

public_digest = hashlib.sha256(
    public_der
).hexdigest()

ok(
    len(public_der) <= 512,
    "Independent P-256 test key generated"
)

body = {
    "session_id": str(uuid.uuid4()),
    "terminal_uid": "WCCR-TERMINAL-01",
    "scanner_uid": "CC:35:5A:00:4B:FB",
    "key_id": str(uuid.uuid4()),
    "session_token": "a" * 64,
    "request_id": str(uuid.uuid4()),
    "issued_at": now,
    "signature_hex": "",
    "payload": {
        "physical_inventory": [1, 2, 3],
        "physical_count": 3,
        "captured_at": now,
    },
}

def signed_message(document):

    return auth.action_message(
        session_id=document["session_id"],
        terminal_uid=document["terminal_uid"],
        scanner_uid=document["scanner_uid"],
        key_id=document["key_id"],
        session_token=document["session_token"],
        request_id=document["request_id"],
        issued_at=document["issued_at"],
        action=payload.SIGNED_ACTION,
        payload=payload.canonical_bytes(
            document["payload"]
        ),
    )

def sign(document, key=private_key):

    result = dict(document)

    result["signature_hex"] = key.sign(
        signed_message(document),
        ec.ECDSA(hashes.SHA256()),
    ).hex()

    return result

def parse(document):

    return http._parse_inventory_request(
        json.dumps(
            document,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )

signed = sign(body)

parsed = parse(signed)

ok(
    parsed["action"] == payload.SIGNED_ACTION,
    "Inventory HTTP signed action verified"
)

ok(
    parsed["signature_der"] ==
    bytes.fromhex(signed["signature_hex"]),
    "Real DER signature preserved by HTTP parser"
)

def verify(document):

    data = parse(document)

    message = auth.action_message(
        session_id=data["session_id"],
        terminal_uid=data["terminal_uid"],
        scanner_uid=data["scanner_uid"],
        key_id=data["key_id"],
        session_token=data["session_token"],
        request_id=data["request_id"],
        issued_at=data["issued_at"],
        action=data["action"],
        payload=data["payload"],
    )

    private_key.public_key().verify(
        data["signature_der"],
        message,
        ec.ECDSA(hashes.SHA256()),
    )

    return data

from cryptography.exceptions import InvalidSignature

verify(signed)

ok(
    True,
    "Real ECDSA signature verified against canonical HTTP payload"
)

def rejected(callback, message):

    try:
        callback()

    except (
        InvalidSignature,
        ValueError,
        TypeError,
        PermissionError,
        crypto.SessionRejected,
        sqlite3.IntegrityError,
    ):
        ok(True, message)

    else:
        raise AssertionError(
            "Unexpected acceptance: " + message
        )

modified = dict(
    signed,
    payload={
        "physical_inventory": [1, 2, 4],
        "physical_count": 3,
        "captured_at": now,
    },
)

rejected(
    lambda: verify(modified),
    "Modified physical inventory invalidates signature"
)

rejected(
    lambda: verify(sign(body, wrong_key)),
    "Wrong private key rejected"
)

for field, value in (
    ("terminal_uid", "WCCR-TERMINAL-02"),
    ("scanner_uid", "AA:BB:CC:DD:EE:01"),
    ("key_id", str(uuid.uuid4())),
    ("session_id", str(uuid.uuid4())),
    ("session_token", "b" * 64),
    ("request_id", str(uuid.uuid4())),
    ("issued_at", now + 1),
):

    altered = dict(signed)
    altered[field] = value

    rejected(
        lambda: verify(altered),
        "Signed identity protection: " + field
    )

# Verify the production cryptographic function
# using its actual installed argument contract.

import inspect

signature = inspect.signature(
    crypto.verify_signature
)

print(
    "ACTUAL_CRYPTO_VERIFY_CONTRACT:",
    signature
)

def production_verify(document):

    data = parse(document)

    message = signed_message(document)

    arguments = {}

    for name in signature.parameters:

        if name in (
            "public_key_der",
            "public_der",
            "key_der",
        ):
            arguments[name] = public_der

        elif name in (
            "public_key_sha256",
            "public_sha256",
            "key_sha256",
            "expected_sha256",
            "expected_digest",
            "expected_public_key_sha256",
        ):
            arguments[name] = public_digest

        elif name in (
            "message",
            "signed_message",
        ):
            arguments[name] = message

        elif name in (
            "signature",
            "signature_der",
        ):
            arguments[name] = data["signature_der"]

        else:
            raise RuntimeError(
                "Unknown production crypto parameter: "
                + name
            )

    signature.bind(**arguments)

    result = crypto.verify_signature(
        **arguments
    )

    if result is False:
        raise ValueError(
            "Production signature rejected"
        )

production_verify(signed)

ok(
    True,
    "Actual production cryptographic verifier accepted ECDSA"
)

rejected(
    lambda: production_verify(modified),
    "Actual production verifier rejects modified payload"
)

rejected(
    lambda: production_verify(
        sign(body, wrong_key)
    ),
    "Actual production verifier rejects wrong key"
)

# Storage integration against the real ERP schema.
# All writes below are confined to a memory copy.

db_path = root / "instance" / "inventory.db"

source = sqlite3.connect(
    db_path.as_uri() + "?mode=ro",
    uri=True,
    timeout=15,
)

source.execute("PRAGMA query_only=ON")

db = sqlite3.connect(":memory:")

try:
    source.backup(db)
finally:
    source.close()

db.execute("PRAGMA foreign_keys=ON")
db.execute("PRAGMA recursive_triggers=ON")

ok(
    db.execute(
        "PRAGMA database_list"
    ).fetchone()[2] == "",
    "Independent ERP memory copy"
)

ok(
    db.execute(
        "SELECT version_num FROM alembic_version"
    ).fetchall() == [("wccrterminal12",)],
    "Production revision unchanged"
)

baseline_fk = sorted(
    db.execute(
        "PRAGMA foreign_key_check"
    ).fetchall(),
    key=repr,
)

identity = db.execute(
    """
    SELECT t.id,t.terminal_uid,t.scanner_uid,k.key_id
    FROM wccr_terminals_v1 AS t
    JOIN wccr_terminal_device_keys_v1 AS k
      ON k.terminal_id=t.id
    WHERE t.id=1
      AND t.enabled=1
      AND k.status='active'
      AND k.revoked_at IS NULL
    """
).fetchall()

ok(
    len(identity) == 1,
    "Registered pilot identity resolved"
)

terminal_id, terminal_uid, scanner_uid, key_id = identity[0]

db.execute("BEGIN IMMEDIATE")

runtime.install(db)

db.commit()

def snapshot_count():

    return db.execute(
        "SELECT COUNT(*) FROM " + runtime.TABLE
    ).fetchone()[0]

ok(
    snapshot_count() == 0,
    "New inventory storage starts empty"
)

# Verify signed payload and persistence together.
# The test key is independent of the registered
# production tablet key.
# This does not emulate a completed guarded session.

document = dict(
    body,
    terminal_uid=terminal_uid,
    scanner_uid=scanner_uid,
    key_id=key_id,
    request_id=str(uuid.uuid4()),
)

document = sign(document)

production_verify(document)

verified = parse(document)

context = {
    "terminal_id": terminal_id,
    "terminal_uid": terminal_uid,
    "scanner_uid": scanner_uid,
    "key_id": key_id,
    "session_id": verified["session_id"],
    "request_id": verified["request_id"],
    "accepted_at": now,
    "action": verified["action"],
}

db.execute("BEGIN IMMEDIATE")

try:

    result = runtime.store_verified(
        db,
        context=context,
        signed_payload=verified["payload"],
        issued_at=verified["issued_at"],
    )

    ok(
        result["state"] == "accepted",
        "Cryptographically tested payload persisted on ERP copy"
    )

    result["maintenance"] = http.pending_maintenance(
        db,
        context,
    )

    ok(
        "maintenance" in result,
        "Inventory and maintenance discovery transaction"
    )

    db.commit()

except BaseException:

    db.rollback()
    raise

ok(
    snapshot_count() == 1,
    "Single inventory snapshot committed"
)

db.execute("BEGIN IMMEDIATE")

try:

    rejected(
        lambda: runtime.store_verified(
            db,
            context=context,
            signed_payload=verified["payload"],
            issued_at=verified["issued_at"],
        ),
        "Duplicate snapshot request rejected"
    )

    snapshot = runtime.require_fresh_snapshot(
        db,
        terminal_id=terminal_id,
        now=now,
    )

    ok(
        snapshot["physical_inventory"] == [1, 2, 3],
        "Rejected duplicate preserves stored inventory"
    )

finally:

    db.rollback()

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
    "ERP copy integrity verified"
)

db.close()

ok(
    all(
        sha(path) == digest
        for path, digest in protected.items()
    ),
    "All protected production files unchanged"
)

print()
print("=" * 76)
print("FINAL CRYPTO VERIFICATION")
print("=" * 76)

print("CORE_TESTS_PASS=" + str(checks))
print("PROTECTED_FILES:", len(protected))
print("REAL_ECDSA_PAYLOAD_TEST=PASS")
print("PRODUCTION_CRYPTO_VERIFIER_TEST=PASS")
print("SIGNED_IDENTITY_PROTECTION=PASS")
print("SIGNED_PAYLOAD_STORAGE_TEST=PASS")
print("DUPLICATE_SNAPSHOT_TEST=PASS")
print("FULL_GUARDED_SESSION_TEST=PENDING")
print("PRODUCTION_SOURCE_WRITES=0")
print("PRODUCTION_DATABASE_WRITES=0")
print("PRODUCTION_MIGRATION_APPLIED=NO")
print("HTTP_ROUTE_INSTALLED=NO")
print("SCANNER_COMMANDS_SENT=0")
print("LIVE_DELETE_ENABLED=NO")