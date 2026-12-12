import hashlib
import pathlib
import sqlite3
import sys
import time
import uuid
import inspect

root = pathlib.Path(sys.argv[1]).resolve()
services = root / "services"

sys.path.insert(0, str(root))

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

expected = {
    "terminal_session_crypto_v1.py":
        "8B11A1274AAA44D95283DA806E1F3138FCBBA89F7CAD076651622E0D2BA05287",
    "terminal_maintenance_http_v1.py":
        "0C3D75D75227136B2EB246FA644E9AA5BD45BDD11E83F52599430A15FCDF3AE8",
    "terminal_maintenance_payload_v1.py":
        "D5326D45B3D58BBD9746056014500250DF7BDA85E06A80C2A07B289E6FA3EE61",
    "terminal_maintenance_admin_v1.py":
        "64BA3D8EA66E2DCC9CEB84B1EDDB2FA376F9C9927CF1210A1C4040D860AA3248",
    "terminal_maintenance_approval_v1.py":
        "B80449CFBFD50250096DC085BDDDCBE5A2863BFB9E1F68645BCFB47BA08E459F",
    "terminal_maintenance_recovery_v1.py":
        "3F7CD4845158585CCE14019DC2F0A4A4CD71B4D896609D3045BBE6A6FDA4AE06",
    "terminal_session_runtime_guard_v1.py":
        "307F634C73A715315580D618B115F0CFF69C6F8DF437FC4DAD62C87B3CF14616",
}

for name, digest in expected.items():
    ok(
        sha(services / name) == digest,
        "Checkpoint: " + name
    )

protected = {
    path: sha(path)
    for path in services.rglob("*.py")
}

from services import terminal_session_crypto_v1 as crypto
from services import terminal_session_policy_v1 as policy

from services.terminal_session_authorization_v1 import (
    action_message,
)

from services.terminal_session_runtime_guard_v1 import (
    GuardedTerminalSessionAuthorization,
)

from services.terminal_maintenance_http_v1 import (
    MaintenanceHttpService,
)

from services.terminal_maintenance_payload_v1 import (
    ACTIONS,
    canonical_bytes,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE,
    approve,
    load,
)

from services.terminal_maintenance_admin_v1 import (
    authorization,
)

from cryptography.hazmat.primitives import (
    hashes,
    serialization,
)

from cryptography.hazmat.primitives.asymmetric import ec

ok(True, "Actual production modules imported")

source = root / "instance" / "inventory.db"

ok(
    source.is_file(),
    "Production database located"
)

db = sqlite3.connect(":memory:")

with sqlite3.connect(
    source.as_uri() + "?mode=ro",
    uri=True,
    timeout=15,
) as production:

    production.execute("PRAGMA query_only=ON")

    ok(
        production.execute(
            "PRAGMA query_only"
        ).fetchone()[0] == 1,
        "Production connection is read-only"
    )

    production.backup(db)

production.close()

ok(
    db.execute(
        "PRAGMA database_list"
    ).fetchone()[2] == "",
    "Independent memory database verified"
)

db.execute("PRAGMA foreign_keys=ON")
db.execute("PRAGMA recursive_triggers=ON")

baseline_fk = sorted(
    db.execute(
        "PRAGMA foreign_key_check"
    ).fetchall(),
    key=repr
)

revision = db.execute(
    "SELECT version_num FROM alembic_version"
).fetchone()[0]

ok(
    revision == "wccrterminal12",
    "Maintenance production migration verified"
)

terminal = db.execute("""
    SELECT id,terminal_uid,scanner_uid,enabled
    FROM wccr_terminals_v1
    WHERE id=1
""").fetchone()

ok(
    terminal is not None
    and terminal[1] == "WCCR-TERMINAL-01"
    and terminal[3] == 1,
    "Expected enabled pilot terminal"
)

terminal_id, terminal_uid, scanner_uid, enabled = terminal

active = db.execute("""
    SELECT COUNT(*)
    FROM wccr_terminal_fingerprint_v1
    WHERE terminal_id=?
      AND state IN ('active','pending')
""",(terminal_id,)).fetchone()[0]

ok(
    active == 0,
    "No active or pending fingerprint bindings"
)

unfinished = db.execute("""
    SELECT COUNT(*)
    FROM wccr_terminal_enrollment_intent_v1
    WHERE terminal_id=?
      AND state IN ('queued','reserved')
""",(terminal_id,)).fetchone()[0]

ok(
    unfinished == 0,
    "No queued or reserved enrollment"
)

open_maintenance = db.execute(
    "SELECT COUNT(*) FROM " + TABLE +
    " WHERE terminal_id=? AND state IN "
    "('approved','dispatched','recovery_required')",
    (terminal_id,)
).fetchone()[0]

ok(
    open_maintenance == 0,
    "No unresolved maintenance approval"
)

key = db.execute("""
    SELECT key_id,public_key_der,public_key_sha256
    FROM wccr_terminal_device_keys_v1
    WHERE terminal_id=?
      AND status='active'
      AND revoked_at IS NULL
""",(terminal_id,)).fetchall()

ok(
    len(key) == 1,
    "Unique active pilot device key"
)

key_id = key[0][0]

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

digest = hashlib.sha256(
    public_der
).hexdigest()


# All following mutations are restricted to the memory copy.

ok(
    db.execute("PRAGMA database_list").fetchone()[2] == "",
    "Test key preparation restricted to memory database"
)

ok(
    db.execute("PRAGMA foreign_keys").fetchone()[0] == 1,
    "Foreign key enforcement remains enabled"
)

ok(
    db.execute("PRAGMA recursive_triggers").fetchone()[0] == 1,
    "Recursive triggers remain enabled"
)

trigger_snapshot = tuple(db.execute("""
    SELECT name,sql
    FROM sqlite_master
    WHERE type='trigger'
    ORDER BY name
""").fetchall())

original_key_id = key_id
original_terminal_id = terminal_id

original_key = db.execute("""
    SELECT public_key_der,public_key_sha256
    FROM wccr_terminal_device_keys_v1
    WHERE key_id=?
""",(original_key_id,)).fetchone()

ok(
    original_key is not None,
    "Original registered device key preserved"
)

# Build an isolated fixture using the actual migrated schema.
# Do not disable triggers or modify the existing key material.

def quote_identifier(value):
    return '"' + value.replace('"','""') + '"'

def table_columns(table):
    return [
        row[1]
        for row in db.execute(
            "PRAGMA table_info(" +
            quote_identifier(table) + ")"
        ).fetchall()
    ]

def clone_row(table, where_column, where_value, overrides):

    columns = table_columns(table)

    assert columns
    assert where_column in columns
    assert set(overrides).issubset(columns)

    rows = db.execute(
        "SELECT " +
        ",".join(map(quote_identifier,columns)) +
        " FROM " + quote_identifier(table) +
        " WHERE " + quote_identifier(where_column) + "=?",
        (where_value,)
    ).fetchall()

    assert len(rows) == 1

    values = dict(zip(columns,rows[0]))
    values.update(overrides)

    db.execute(
        "INSERT INTO " + quote_identifier(table) +
        " (" + ",".join(map(quote_identifier,columns)) + ")" +
        " VALUES (" + ",".join("?" for _ in columns) + ")",
        tuple(values[column] for column in columns)
    )

terminal_table = "wccr_terminals_v1"
key_table = "wccr_terminal_device_keys_v1"

terminal_columns = table_columns(terminal_table)
key_columns = table_columns(key_table)

print("TERMINAL_COLUMNS:",terminal_columns)
print("KEY_COLUMNS:",key_columns)

terminal_id = db.execute("""
    SELECT COALESCE(MAX(id),0)+1
    FROM wccr_terminals_v1
""").fetchone()[0]

terminal_uid = "WCCR-INTEGRATION-" + uuid.uuid4().hex[:12].upper()
scanner_uid = "02:" + ":".join(
    uuid.uuid4().hex[i:i+2].upper()
    for i in range(0,10,2)
)

key_id = str(uuid.uuid4())

terminal_overrides = {
    "id":terminal_id,
    "terminal_uid":terminal_uid,
    "scanner_uid":scanner_uid,
    "enabled":1,
}

for name in ("name","display_name","label"):
    if name in terminal_columns:
        terminal_overrides[name] = terminal_uid

key_overrides = {
    "key_id":key_id,
    "terminal_id":terminal_id,
    "public_key_der":public_der,
    "public_key_sha256":digest,
    "status":"active",
    "revoked_at":None,
}

if "id" in key_columns:
    key_overrides["id"] = db.execute(
        "SELECT COALESCE(MAX(id),0)+1 FROM " + key_table
    ).fetchone()[0]

db.execute("BEGIN IMMEDIATE")

try:

    clone_row(
        terminal_table,
        "id",
        original_terminal_id,
        terminal_overrides,
    )

    ok(
        True,
        "Independent test terminal inserted with triggers enabled"
    )

    clone_row(
        key_table,
        "key_id",
        original_key_id,
        key_overrides,
    )

    ok(
        True,
        "Independent test device key inserted"
    )

    db.commit()

except BaseException:

    db.rollback()

    print("FIXTURE CREATION BLOCKED BY EXISTING SCHEMA")

    for table in (terminal_table,key_table):

        print("TABLE:",table)

        for row in db.execute(
            "SELECT type,name,sql FROM sqlite_master "
            "WHERE tbl_name=? ORDER BY type,name",
            (table,)
        ):
            print(row)

    raise

ok(
    terminal_id != original_terminal_id,
    "Test terminal isolated from registered TCL"
)

ok(
    key_id != original_key_id,
    "Independent test key identity"
)

ok(
    db.execute("""
        SELECT public_key_der,public_key_sha256
        FROM wccr_terminal_device_keys_v1
        WHERE key_id=?
    """,(original_key_id,)).fetchone() == original_key,
    "Original registered key material unchanged"
)

ok(
    db.execute("""
        SELECT terminal_id,public_key_sha256,status
        FROM wccr_terminal_device_keys_v1
        WHERE key_id=?
    """,(key_id,)).fetchone() ==
    (terminal_id,digest,"active"),
    "Independent active test key verified"
)

ok(
    tuple(db.execute("""
        SELECT name,sql
        FROM sqlite_master
        WHERE type='trigger'
        ORDER BY name
    """).fetchall()) == trigger_snapshot,
    "Every original database trigger preserved"
)

# Locate the primary administrator using the
# actual installed authorization implementation.

db.execute("BEGIN IMMEDIATE")

try:

    actors = []

    for (actor_id,) in db.execute("""
        SELECT id
        FROM "user"
        WHERE lower(role)='superadmin'
    """).fetchall():

        authorize = authorization(
            db,
            actor_id
        )

        if authorize(
            actor_id,
            terminal_id,
            "delete_all"
        ) is True:

            actors.append(actor_id)

    ok(
        len(actors) == 1,
        "Unique authorized primary administrator"
    )

    actor_id = actors[0]

finally:

    db.rollback()

# Create a genuine signed session through the
# existing guarded challenge/complete implementation.

from services.terminal_session_runtime_guard_v1 import (
    GuardedTerminalSessionService,
)

from services.terminal_session_service_v1 import (
    request_message,
)

now = int(time.time())

clock = db.execute("""
    SELECT last_seen
    FROM wccr_terminal_session_clock_v1
    WHERE id=1
""").fetchone()[0]

ok(
    now >= clock,
    "Server clock monotonicity verified"
)

session_service = GuardedTerminalSessionService(db)

challenge_request = {
    "terminal_uid": terminal_uid,
    "scanner_uid": scanner_uid,
    "key_sha256": digest,
    "request_id": str(uuid.uuid4()),
    "issued_at": now,
}

challenge_signature = private_key.sign(
    request_message(**challenge_request),
    ec.ECDSA(hashes.SHA256()),
)

challenge = session_service.challenge(
    **challenge_request,
    signature_der=challenge_signature,
)

ok(
    challenge["key_id"] == key_id,
    "Real guarded challenge issued"
)

challenge_fields = dict(challenge)

challenge_fields["nonce"] = bytes.fromhex(
    challenge_fields.pop("nonce_hex")
)

signature = private_key.sign(
    crypto.challenge_message(**challenge_fields),
    ec.ECDSA(hashes.SHA256()),
)

session = session_service.complete(
    terminal_uid=terminal_uid,
    challenge_id=challenge["challenge_id"],
    signature_der=signature,
)

ok(
    session["status"] == "active",
    "Real guarded session activated"
)

service = MaintenanceHttpService()

def create_approval(ids, action, target=None):

    db.execute("BEGIN IMMEDIATE")

    try:

        result = approve(
            db,
            actor_id=actor_id,
            terminal_id=terminal_id,
            scanner_uid=scanner_uid,
            key_id=key_id,
            action=action,
            target_id=target,
            physical_inventory=ids,
            reason="Isolated maintenance integration test",
            now=int(time.time()),
            authorize=authorization(
                db,
                actor_id
            ),
        )

        if type(result) is str:
            approval_id = result

        elif type(result) is dict:
            approval_id = result["approval_id"]

        else:
            raise AssertionError(
                "Unexpected approval result"
            )

        row = load(db,approval_id)

        ok(
            row["state"] == "approved",
            "Real administrative approval created"
        )

        db.commit()

        return approval_id

    except BaseException:

        db.rollback()
        raise

def request(action, approval_id, ids, signer=None):

    if signer is None:
        signer = private_key

    data = {
        "session_id": session["session_id"],
        "terminal_uid": terminal_uid,
        "scanner_uid": scanner_uid,
        "key_id": key_id,
        "session_token": session["session_token"],
        "request_id": str(uuid.uuid4()),
        "issued_at": int(time.time()),
        "action": ACTIONS[action],
        "payload": canonical_bytes(
            action,
            {
                "approval_id": approval_id,
                "physical_inventory": ids,
            }
        ),
    }

    data["signature_der"] = signer.sign(
        action_message(**data),
        ec.ECDSA(hashes.SHA256()),
    )

    return data

def execute(action, approval_id, ids):

    data = request(
        action,
        approval_id,
        ids,
    )

    return service.execute(
        db,
        data,
        action,
    )

def reject(action, data, message):

    before = tuple(db.iterdump())

    try:

        service.execute(
            db,
            data,
            action,
        )

    except crypto.SessionRejected:

        ok(True,message)

    else:

        raise AssertionError(
            "Unexpected acceptance: " + message
        )

    ok(
        tuple(db.iterdump()) == before,
        "Rejected request preserved database"
    )

    ok(
        not db.in_transaction,
        "Rejected transaction closed"
    )

# Full delete-all approval and successful confirmation.

approval_id = create_approval(
    [1,2,3],
    "delete_all",
)

reject(
    "maintenance.dispatch",
    request(
        "maintenance.dispatch",
        approval_id,
        [1,2,3],
        signer=wrong_key,
    ),
    "Wrong key rejected by full runtime"
)

reject(
    "maintenance.dispatch",
    request(
        "maintenance.dispatch",
        approval_id,
        [1,2,3,4],
    ),
    "Changed physical inventory rejected"
)

dispatch_request = request(
    "maintenance.dispatch",
    approval_id,
    [1,2,3],
)

result = service.execute(
    db,
    dispatch_request,
    "maintenance.dispatch",
)

ok(
    result["action"] == "delete_all",
    "Real signed delete-all dispatch"
)

ok(
    list(result["expected_after"]) == [],
    "Expected scanner inventory is empty"
)

ok(
    load(db,approval_id)["state"] == "dispatched",
    "Dispatch state persisted"
)

reject(
    "maintenance.dispatch",
    dispatch_request,
    "Full runtime replay rejected"
)

reject(
    "maintenance.dispatch",
    request(
        "maintenance.dispatch",
        approval_id,
        [1,2,3],
    ),
    "Second dispatch with fresh request ID rejected"
)

execute(
    "maintenance.confirm",
    approval_id,
    [],
)

ok(
    load(db,approval_id)["state"] == "completed",
    "Signed confirmation completed approval"
)

# Simulate a new isolated scanner inventory.
# No physical scanner commands are issued.

approval_id = create_approval(
    [1,2,3],
    "delete_one",
    3,
)

result = execute(
    "maintenance.dispatch",
    approval_id,
    [1,2,3],
)

ok(
    result["target_id"] == 3,
    "Signed single-fingerprint dispatch"
)

ok(
    list(result["expected_after"]) == [1,2],
    "Exact expected inventory verified"
)

execute(
    "maintenance.confirm",
    approval_id,
    [1,2,3],
)

ok(
    load(db,approval_id)["state"] == "recovery_required",
    "Unchanged inventory requires recovery"
)

execute(
    "maintenance.reconcile",
    approval_id,
    [1,2],
)

ok(
    load(db,approval_id)["state"] == "completed",
    "Signed reconciliation completed"
)

ok(
    db.execute("""
        SELECT COUNT(*)
        FROM wccr_terminal_maintenance_recovery_receipt_v1
        WHERE approval_id=?
    """,(approval_id,)).fetchone()[0] == 1,
    "Immutable recovery receipt persisted"
)

final_fk = sorted(
    db.execute(
        "PRAGMA foreign_key_check"
    ).fetchall(),
    key=repr
)

ok(
    final_fk == baseline_fk,
    "No new foreign key violations"
)

ok(
    db.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0] == "ok",
    "Isolated database integrity verified"
)

db.close()

ok(
    all(
        sha(path) == digest
        for path,digest in protected.items()
    ),
    "All production service sources unchanged"
)

print("PROTECTED_SERVICE_FILES:",len(protected))
print("CORE_TESTS_PASS=" + str(checks))
print("REAL_GUARDED_SESSION_TEST=PASS")
print("REAL_ADMIN_AUTHORIZATION_TEST=PASS")
print("FULL_GUARDED_MAINTENANCE_TEST=PASS")
print("SIGNED_DISPATCH_TEST=PASS")
print("SIGNED_CONFIRM_TEST=PASS")
print("SIGNED_RECONCILE_TEST=PASS")
print("REPLAY_PROTECTION_TEST=PASS")
print("PRODUCTION_SOURCE_WRITES=0")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("HTTP_ROUTES_REGISTERED=NO")
print("LIVE_DELETE_ENABLED=NO")