import ast
import hashlib
import importlib.util
import pathlib
import sqlite3
import sys
import time
import os
import inspect

root = pathlib.Path(sys.argv[1]).resolve()
work = pathlib.Path(sys.argv[2]).resolve()

sys.path.insert(0, str(root))

services = root / "services"
checks = 0

def ok(value, label):
    global checks
    if not value:
        raise AssertionError(label)
    checks += 1
    print("PASS:", label, flush=True)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

expected = {
    services / "terminal_scanner_inventory_http_v1.py":
        "B0D46CD99F864AE322A8641E81BBCF26E8FE5429621976061299A19C3D98B390",

    services / "terminal_scanner_inventory_runtime_v1.py":
        "839D5A7E373D942068EDDD3B232C9750451F41CD1A92CB5878913597998853C1",

    services / "terminal_maintenance_approval_v1.py":
        "B80449CFBFD50250096DC085BDDDCBE5A2863BFB9E1F68645BCFB47BA08E459F",

    services / "terminal_maintenance_admin_v1.py":
        "64BA3D8EA66E2DCC9CEB84B1EDDB2FA376F9C9927CF1210A1C4040D860AA3248",

    services / "terminal_maintenance_policy_v1.py":
        "8AA1C68FFCFEB50EFD8C831676B455B0C27830FBE4CE682338E3068D4A5EE163",

    services / "terminal_maintenance_recovery_v1.py":
        "3F7CD4845158585CCE14019DC2F0A4A4CD71B4D896609D3045BBE6A6FDA4AE06",

    root / "mobile_api" / "enrollment_http_v27.py":
        "F9D400E0B44F74EA300DC8FE2A389BFBB7AC06BCBFE2942B046CB24D7EEFD8E0",

    root / "migrations" / "versions" /
    "wccrterminal13_scanner_inventory.py":
        "E409F96D7BA9FCD466BD80313B5608B25145AE3EE8332C65A882444A7D368BE9",
}

for path, digest in expected.items():
    ok(
        path.is_file() and sha(path) == digest,
        "Checkpoint: " + path.name
    )

target = (
    services /
    "terminal_scanner_management_v1.py"
)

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
    and path != target
}

module_source = r"""
import sqlite3
import time

from services.terminal_scanner_inventory_runtime_v1 import (
    read_snapshot,
    require_fresh_snapshot,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE,
    approve,
)

from services.terminal_maintenance_admin_v1 import (
    authorization,
)

from services.terminal_maintenance_policy_v1 import (
    plan_delete,
)

from services.terminal_maintenance_recovery_v1 import (
    housekeeping,
)


def _require_transaction(connection):

    if not isinstance(connection, sqlite3.Connection):
        raise TypeError("SQLite connection required")

    if not connection.in_transaction:
        raise RuntimeError("Active transaction required")

    if connection.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0] != 1:
        raise RuntimeError("Foreign keys required")

    if connection.execute(
        "PRAGMA recursive_triggers"
    ).fetchone()[0] != 1:
        raise RuntimeError("Recursive triggers required")


def _require_id(value):

    if type(value) is not int or value <= 0:
        raise ValueError("Invalid identifier")

    return value


def _authorize(connection, actor_id, terminal_id, action):

    _require_id(actor_id)
    _require_id(terminal_id)

    authorize = authorization(
        connection,
        actor_id,
    )

    if authorize(
        actor_id,
        terminal_id,
        action,
    ) is not True:

        raise PermissionError(
            "Scanner management permission denied"
        )

    return authorize


def _can(connection, actor_id, terminal_id, action):

    try:

        _authorize(
            connection,
            actor_id,
            terminal_id,
            action,
        )

        return True

    except PermissionError:

        return False


def _bindings(connection, terminal_id):

    rows = connection.execute(
        "SELECT fingerprint_id,user_id,state "
        "FROM wccr_terminal_fingerprint_v1 "
        "WHERE terminal_id=? "
        "ORDER BY fingerprint_id",
        (terminal_id,),
    ).fetchall()

    return [
        {
            "fingerprint_id": row[0],
            "user_id": row[1],
            "state": row[2],
        }
        for row in rows
    ]


def _pending(connection, terminal_id):

    rows = connection.execute(
        "SELECT approval_id,action,state,target_id,"
        "created_at,expires_at,dispatched_at "
        "FROM " + TABLE +
        " WHERE terminal_id=? "
        "AND state IN "
        "('approved','dispatched','recovery_required') "
        "ORDER BY created_at",
        (terminal_id,),
    ).fetchall()

    if len(rows) > 1:
        raise RuntimeError(
            "Multiple unresolved maintenance approvals"
        )

    if not rows:
        return None

    row = rows[0]

    return dict(zip(
        (
            "approval_id",
            "action",
            "state",
            "target_id",
            "created_at",
            "expires_at",
            "dispatched_at",
        ),
        row,
    ))


def _plan_allowed(
    connection,
    terminal_id,
    physical,
    action,
    target_id=None,
):

    try:

        plan_delete(
            connection,
            terminal_id=terminal_id,
            physical_inventory=physical,
            action=action,
            target_id=target_id,
        )

        return True

    except (ValueError, PermissionError):

        return False


def management_state(
    connection,
    *,
    actor_id,
    terminal_id,
):

    _require_transaction(connection)

    _require_id(actor_id)
    _require_id(terminal_id)

    can_delete = _can(
        connection,
        actor_id,
        terminal_id,
        "delete_one",
    )

    can_clear = _can(
        connection,
        actor_id,
        terminal_id,
        "delete_all",
    )

    if not (can_delete or can_clear):

        raise PermissionError(
            "Scanner management permission denied"
        )

    now = int(time.time())

    snapshot = read_snapshot(
        connection,
        terminal_id=terminal_id,
        now=now,
    )

    bindings = _bindings(
        connection,
        terminal_id,
    )

    pending = _pending(
        connection,
        terminal_id,
    )

    active = {
        item["fingerprint_id"]
        for item in bindings
        if item["state"] == "active"
    }

    reserved = {
        item["fingerprint_id"]
        for item in bindings
        if item["state"] == "pending"
    }

    recovery = {
        item["fingerprint_id"]
        for item in bindings
        if item["state"] == "recovery_required"
    }

    state = {
        "terminal_id": terminal_id,
        "snapshot_available": snapshot is not None,
        "snapshot_fresh": False,
        "snapshot_request_id": None,
        "captured_at": None,
        "physical_count": None,
        "physical_inventory": None,
        "active_ids": sorted(active),
        "pending_ids": sorted(reserved),
        "recovery_ids": sorted(recovery),
        "unassigned_ids": None,
        "missing_active_ids": None,
        "recovery_present_ids": None,
        "deletable_ids": [],
        "clear_all_allowed": False,
        "maintenance": pending,
        "bindings": bindings,
    }

    if snapshot is None:
        return state

    physical = list(
        snapshot["physical_inventory"]
    )

    physical_set = set(physical)

    state.update({
        "snapshot_fresh": bool(snapshot["fresh"]),
        "snapshot_request_id": snapshot["request_id"],
        "captured_at": snapshot["captured_at"],
        "physical_count": len(physical),
        "physical_inventory": physical,
        "unassigned_ids": sorted(
            physical_set - active - reserved - recovery
        ),
        "missing_active_ids": sorted(
            active - physical_set
        ),
        "recovery_present_ids": sorted(
            recovery & physical_set
        ),
    })

    unfinished = connection.execute(
        "SELECT COUNT(*) "
        "FROM wccr_terminal_enrollment_intent_v1 "
        "WHERE terminal_id=? "
        "AND state IN ('queued','reserved')",
        (terminal_id,),
    ).fetchone()[0]

    if (
        not state["snapshot_fresh"]
        or pending is not None
        or unfinished
        or reserved
        or state["missing_active_ids"]
    ):

        return state

    if can_delete:

        state["deletable_ids"] = [
            fingerprint_id
            for fingerprint_id in physical
            if fingerprint_id not in active
            and _plan_allowed(
                connection,
                terminal_id,
                physical,
                "delete_one",
                fingerprint_id,
            )
        ]

    if can_clear and physical and not active:

        state["clear_all_allowed"] = (
            _plan_allowed(
                connection,
                terminal_id,
                physical,
                "delete_all",
            )
        )

    return state


def approve_management(
    connection,
    *,
    actor_id,
    terminal_id,
    action,
    target_id,
    snapshot_request_id,
    reason,
):

    _require_transaction(connection)

    if action not in ("delete_one", "delete_all"):
        raise ValueError("Unsupported scanner action")

    if action == "delete_one":
        _require_id(target_id)

    elif target_id is not None:
        raise ValueError("Unexpected fingerprint target")

    if (
        type(reason) is not str
        or not reason.strip()
        or len(reason.strip()) > 256
    ):
        raise ValueError("Valid reason required")

    if (
        type(snapshot_request_id) is not str
        or not snapshot_request_id
    ):
        raise ValueError("Snapshot identity required")

    authorize = _authorize(
        connection,
        actor_id,
        terminal_id,
        action,
    )

    now = int(time.time())

    housekeeping(
        connection,
        terminal_id=terminal_id,
        now=now,
    )

    snapshot = require_fresh_snapshot(
        connection,
        terminal_id=terminal_id,
        now=now,
    )

    if snapshot["request_id"] != snapshot_request_id:

        raise ValueError(
            "Scanner inventory changed; refresh required"
        )

    if _pending(connection, terminal_id) is not None:

        raise ValueError(
            "Unresolved maintenance approval"
        )

    physical = list(
        snapshot["physical_inventory"]
    )

    # Never accept physical inventory supplied by
    # the browser. Use the authenticated server snapshot.

    plan_delete(
        connection,
        terminal_id=terminal_id,
        physical_inventory=physical,
        action=action,
        target_id=target_id,
    )

    result = approve(
        connection,
        actor_id=actor_id,
        terminal_id=terminal_id,
        scanner_uid=snapshot["scanner_uid"],
        key_id=snapshot["key_id"],
        action=action,
        target_id=target_id,
        physical_inventory=physical,
        reason=reason.strip(),
        now=now,
        authorize=authorize,
    )

    approval_id = (
        result
        if type(result) is str
        else result["approval_id"]
    )

    return {
        "approval_id": approval_id,
        "state": "approved",
        "terminal_id": terminal_id,
        "action": action,
        "target_id": target_id,
    }
"""

compile(
    module_source,
    str(target),
    "exec",
)

ok(True, "Management module syntax verified")

candidate = work / target.name

candidate.write_bytes(
    module_source.encode("utf-8")
)

if target.exists():

    ok(
        sha(target) == sha(candidate),
        "Existing management module matches exact candidate"
    )

spec = importlib.util.spec_from_file_location(
    "wccr_scanner_management_candidate",
    candidate,
)

management = importlib.util.module_from_spec(spec)

spec.loader.exec_module(management)

from services import (
    terminal_scanner_inventory_runtime_v1 as runtime,
)

from services import (
    terminal_scanner_inventory_payload_v1 as payload,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE,
    load,
)

from services.terminal_maintenance_admin_v1 import (
    authorization,
)

import uuid

db_path = root / "instance" / "inventory.db"

db = sqlite3.connect(":memory:")

with sqlite3.connect(
    db_path.as_uri() + "?mode=ro",
    uri=True,
    timeout=15,
) as production:

    production.execute("PRAGMA query_only=ON")
    production.backup(db)

production.close()

db.execute("PRAGMA foreign_keys=ON")
db.execute("PRAGMA recursive_triggers=ON")

ok(
    db.execute(
        "PRAGMA database_list"
    ).fetchone()[2] == "",
    "Independent memory database"
)

ok(
    db.execute(
        "SELECT version_num FROM alembic_version"
    ).fetchall() == [("wccrterminal13",)],
    "Production revision verified"
)

baseline_fk = sorted(
    db.execute(
        "PRAGMA foreign_key_check"
    ).fetchall(),
    key=repr,
)

terminal_id = 1

identity = db.execute("""
    SELECT t.terminal_uid,t.scanner_uid,k.key_id
    FROM wccr_terminals_v1 t
    JOIN wccr_terminal_device_keys_v1 k
        ON k.terminal_id=t.id
    WHERE t.id=?
      AND t.enabled=1
      AND k.status='active'
      AND k.revoked_at IS NULL
""",(terminal_id,)).fetchall()

ok(
    len(identity) == 1,
    "Unique active TCL identity"
)

terminal_uid, scanner_uid, key_id = identity[0]

db.execute("BEGIN IMMEDIATE")

try:

    actors = []

    for (actor_id,) in db.execute("""
        SELECT id FROM "user"
        WHERE lower(role)='superadmin'
    """).fetchall():

        if authorization(
            db,
            actor_id,
        )(
            actor_id,
            terminal_id,
            "delete_all",
        ) is True:

            actors.append(actor_id)

    ok(
        len(actors) == 1,
        "Actual authorized primary administrator"
    )

    actor_id = actors[0]

    state = management.management_state(
        db,
        actor_id=actor_id,
        terminal_id=terminal_id,
    )

    ok(
        state["clear_all_allowed"] is False,
        "Clear All blocked without fresh inventory"
    )

    ok(
        state["deletable_ids"] == [],
        "Individual deletion blocked without inventory"
    )

    try:

        management.management_state(
            db,
            actor_id=2147483647,
            terminal_id=terminal_id,
        )

    except PermissionError:

        ok(True, "Unauthorized management access rejected")

    else:

        raise AssertionError(
            "Unauthorized management access accepted"
        )

finally:

    db.rollback()

# Prepare a synthetic verified-snapshot fixture only
# on the isolated database.
# Actual cryptographic integration was already verified
# in STEP 12D.3E.3D and is not repeated here.

now = int(time.time())

request_id = str(uuid.uuid4())

context = {
    "terminal_id": terminal_id,
    "terminal_uid": terminal_uid,
    "scanner_uid": scanner_uid,
    "key_id": key_id,
    "session_id": str(uuid.uuid4()),
    "request_id": request_id,
    "action": payload.SIGNED_ACTION,
    "accepted_at": now,
}

db.execute("BEGIN IMMEDIATE")

try:

    runtime.store_verified(
        db,
        context=context,
        signed_payload=payload.canonical_bytes({
            "physical_inventory": [1,2,3],
            "physical_count": 3,
            "captured_at": now,
        }),
        issued_at=now,
    )

    db.commit()

except BaseException:

    db.rollback()
    raise

ok(
    True,
    "Isolated inventory fixture prepared"
)

db.execute("BEGIN IMMEDIATE")

try:

    state = management.management_state(
        db,
        actor_id=actor_id,
        terminal_id=terminal_id,
    )

    ok(
        state["snapshot_fresh"] is True,
        "Fresh inventory recognized"
    )

    ok(
        state["physical_count"] == 3,
        "Physical fingerprint count"
    )

    ok(
        state["physical_inventory"] == [1,2,3],
        "Physical fingerprint IDs"
    )

    ok(
        state["unassigned_ids"] == [1,2],
        "Revoked physical fingerprints identified"
    )

    ok(
        state["recovery_present_ids"] == [3],
        "Recovery fingerprint identified"
    )

    ok(
        state["active_ids"] == [],
        "No active employee fingerprint bindings"
    )

    ok(
        state["deletable_ids"] == [1,2,3],
        "Eligible individual deletion targets"
    )

    ok(
        state["clear_all_allowed"] is True,
        "Clear All permitted by existing maintenance policy"
    )

finally:

    db.rollback()

def reject(label, **overrides):

    arguments = {
        "actor_id": actor_id,
        "terminal_id": terminal_id,
        "action": "delete_all",
        "target_id": None,
        "snapshot_request_id": request_id,
        "reason": "Isolated scanner management test",
    }

    arguments.update(overrides)

    before = tuple(db.iterdump())

    db.execute("BEGIN IMMEDIATE")

    try:

        management.approve_management(
            db,
            **arguments,
        )

    except (ValueError, PermissionError):

        ok(True, label)

    else:

        raise AssertionError(
            "Unexpected approval: " + label
        )

    finally:

        db.rollback()

    ok(
        tuple(db.iterdump()) == before,
        "Rejected approval preserved database"
    )

reject(
    "Unauthorized approval rejected",
    actor_id=2147483647,
)

reject(
    "Outdated browser snapshot rejected",
    snapshot_request_id=str(uuid.uuid4()),
)

reject(
    "Missing reason rejected",
    reason=" ",
)

reject(
    "Unknown fingerprint rejected",
    action="delete_one",
    target_id=65534,
)

reject(
    "Invalid Clear All target rejected",
    target_id=1,
)

db.execute("BEGIN IMMEDIATE")

try:

    result = management.approve_management(
        db,
        actor_id=actor_id,
        terminal_id=terminal_id,
        action="delete_all",
        target_id=None,
        snapshot_request_id=request_id,
        reason="Isolated scanner management approval",
    )

    approval_id = result["approval_id"]

    ok(
        result["state"] == "approved",
        "Actual authorized management approval created"
    )

    row = load(db, approval_id)

    ok(
        row["state"] == "approved"
        and row["dispatched_at"] is None,
        "Approval did not dispatch physical deletion"
    )

    db.commit()

except BaseException:

    db.rollback()
    raise

reject(
    "Duplicate unresolved approval rejected"
)

db.execute("BEGIN IMMEDIATE")

try:

    state = management.management_state(
        db,
        actor_id=actor_id,
        terminal_id=terminal_id,
    )

    ok(
        state["maintenance"]["approval_id"] == approval_id,
        "Pending approval displayed"
    )

    ok(
        state["clear_all_allowed"] is False
        and state["deletable_ids"] == [],
        "Additional destructive approvals blocked"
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
    "Isolated database integrity"
)

db.close()

ok(
    all(
        sha(path) == digest
        for path, digest in protected.items()
    ),
    "All protected production files unchanged"
)

# Install only the new management service.

if not target.exists():

    temporary = target.with_name(
        target.name + ".wccr_install_tmp"
    )

    installed = False

    try:

        with temporary.open("xb") as stream:

            stream.write(candidate.read_bytes())
            stream.flush()
            os.fsync(stream.fileno())

        if target.exists():
            raise RuntimeError(
                "Unexpected target appeared"
            )

        os.replace(temporary,target)

        installed = True

        ok(
            sha(target) == sha(candidate),
            "Installed management module verified"
        )

        compile(
            target.read_bytes(),
            str(target),
            "exec",
        )

    except BaseException:

        if installed and target.exists():
            target.unlink()

        raise

    finally:

        if temporary.exists():
            temporary.unlink()

else:

    ok(
        sha(target) == sha(candidate),
        "Existing installation verified"
    )

ok(
    all(
        sha(path) == digest
        for path, digest in protected.items()
    ),
    "Protected production files preserved after installation"
)

print()
print("=" * 76)
print("FINAL SCANNER MANAGEMENT BACKEND")
print("=" * 76)

print("CORE_CHECKS_PASS:", checks)
print("PROTECTED_FILES:", len(protected))
print("MANAGEMENT_MODULE_SHA256:", sha(target))
print("SCANNER_MANAGEMENT_BACKEND=PASS")
print("SERVER_SNAPSHOT_REQUIRED=YES")
print("BROWSER_INVENTORY_TRUSTED=NO")
print("ACTUAL_ADMIN_AUTHORIZATION=PASS")
print("DUPLICATE_APPROVAL_PROTECTION=PASS")
print("APPROVAL_WITHOUT_DISPATCH=PASS")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("MANAGEMENT_HTTP_ROUTES_INSTALLED=NO")
print("MANAGEMENT_UI_INSTALLED=NO")
print("LIVE_DELETE_ENABLED=NO")