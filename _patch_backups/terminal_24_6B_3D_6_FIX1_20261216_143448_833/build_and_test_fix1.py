import ast
import sys
import time
import uuid
import sqlite3
import importlib.util

from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
backup = Path(sys.argv[2])
candidate = Path(sys.argv[3])

sys.path.insert(0, str(root))

INTENT = "terminal_employee_delete_intent_v1.py"
APPROVAL = "terminal_employee_delete_approval_v1.py"
PERSISTENCE = "terminal_employee_delete_persistence_v1.py"


def check(condition, label):
    if not condition:
        raise AssertionError(label)
    print("PASS:", label, flush=True)


def replace_once(source, old, new):
    check(
        source.count(old) == 1,
        "Unique anchor: " + old.strip()[:70],
    )
    return source.replace(old, new, 1)


def read(name):
    return (backup / name).read_text(
        encoding="utf-8-sig"
    )


def write(name, source):
    ast.parse(source)
    (candidate / name).write_text(
        source, encoding="utf-8"
    )
    check(True, "Candidate syntax: " + name)


# ============================================================
# APPROVAL PREPARATION
# ============================================================

source = read(APPROVAL)

check(
    "WCCR_NATIVE_APPROVAL_SCOPE_V1" not in source,
    "Approval patch not previously installed",
)

source = replace_once(
    source,
    """    snapshot_request_id,
    reason,
):
    transaction(db)""",
    """    snapshot_request_id,
    reason,
    native_intent_id=None,
):
    transaction(db)""",
)

source = replace_once(
    source,
    """    authorize = authorization(db, actor_id)

    authorize_actor(""",
    """    # WCCR_NATIVE_APPROVAL_SCOPE_V1

    native_scope = None

    if native_intent_id is None:

        authorize = authorization(db, actor_id)

    else:

        from services.terminal_employee_delete_scope_v1 import (
            load_scope,
            require_matching_intent,
            authorize_intent,
        )

        native_scope = load_scope(
            db, native_intent_id
        )

        require(
            native_scope is not None,
            "Native employee delete scope required"
        )

        native_intent = require_matching_intent(
            db, native_scope
        )

        expected = {
            "actor_id": actor_id,
            "terminal_id": terminal_id,
            "user_id": user_id,
            "finger_slot": finger_slot,
            "target_id": target_id,
        }

        for field, value in expected.items():

            require(
                type(native_scope[field]) is type(value)
                and native_scope[field] == value,
                "Native approval identity mismatch: " + field
            )

        current_time = int(time.time())

        require(
            native_intent["state"] == "waiting_inventory"
            and native_intent["approval_id"] is None
            and native_intent["created_at"]
                <= current_time < native_intent["expires_at"],
            "Native approval intent expired or consumed"
        )

        require(
            native_intent["reason"] == reason,
            "Native approval reason mismatch"
        )

        inventory_request = db.execute(
            '''
            SELECT completed_at,
                   snapshot_request_id,
                   actor_id,
                   terminal_id,
                   created_at
            FROM wccr_terminal_inventory_request_v1
            WHERE request_id=?
            ''',
            (native_scope["inventory_request_id"],)
        ).fetchone()

        require(
            inventory_request is not None
            and inventory_request[0] is not None
            and inventory_request[1] == snapshot_request_id
            and inventory_request[2] == actor_id
            and inventory_request[3] == terminal_id
            and inventory_request[4]
                == native_intent["created_at"]
            and native_intent["created_at"]
                <= inventory_request[0]
                < native_intent["expires_at"],
            "Native inventory request mismatch"
        )

        def account_active(uid):
            return db.execute(
                'SELECT 1 FROM "user" WHERE id=?',
                (uid,)
            ).fetchone() is not None

        authorize = authorize_intent(
            db,
            intent_id=native_intent_id,
            account_active=account_active,
        )

    authorize_actor(""",
)

source = replace_once(
    source,
    """    return {
        "approval_id": secrets.token_hex(32),""",
    """    if native_scope is not None:

        require(
            binding_id == native_scope["binding_id"]
            and verified_at
                == native_scope["binding_verified_at"],
            "Native approval binding changed"
        )

        require(
            int(time.time()) < native_intent["expires_at"],
            "Native approval intent expired"
        )

        authorize_actor(
            authorize,
            actor_id,
            terminal_id,
            "delete_one"
        )

    return {
        "approval_id": secrets.token_hex(32),""",
)

write(APPROVAL, source)


# ============================================================
# APPROVAL PERSISTENCE
# ============================================================

source = read(PERSISTENCE)

source = replace_once(
    source,
    """    snapshot_request_id,
    reason,
):
    transaction(db)""",
    """    snapshot_request_id,
    reason,
    native_intent_id=None,
):
    transaction(db)""",
)

source = replace_once(
    source,
    """            snapshot_request_id=snapshot_request_id,
            reason=reason,
        )""",
    """            snapshot_request_id=snapshot_request_id,
            reason=reason,
            native_intent_id=native_intent_id,
        )""",
)

# Native approval must be called only by trusted promotion.
# Existing ERP callers keep their original default behavior.

write(PERSISTENCE, source)


# ============================================================
# INVENTORY PROMOTION
# ============================================================

source = read(INTENT)

source = replace_once(
    source,
    """        require_authorized(
            db,intent["actor_id"],terminal_id
        )

        require_idle(db,terminal_id)""",
    """        # WCCR_NATIVE_INVENTORY_PROMOTION_V1

        native_intent_id = None

        scope_table_exists = db.execute(
            '''
            SELECT 1 FROM sqlite_master
            WHERE type='table'
              AND name='wccr_terminal_employee_delete_scope_v1'
            '''
        ).fetchone() is not None

        if scope_table_exists:

            from services.terminal_employee_delete_scope_v1 import (
                load_scope,
                authorize_intent,
            )

            native_scope = load_scope(
                db, intent["intent_id"]
            )

            if native_scope is not None:

                native_intent_id = intent["intent_id"]

                require(
                    intent["created_at"]
                        <= int(time.time())
                        < intent["expires_at"],
                    "Native delete intent expired"
                )

                def account_active(uid):
                    return db.execute(
                        'SELECT 1 FROM "user" WHERE id=?',
                        (uid,)
                    ).fetchone() is not None

                authorize = authorize_intent(
                    db,
                    intent_id=native_intent_id,
                    account_active=account_active,
                )

                require(
                    authorize(
                        intent["actor_id"],
                        terminal_id,
                        "delete_one"
                    ) is True,
                    "Native employee deletion denied"
                )

        if native_intent_id is None:

            require_authorized(
                db,intent["actor_id"],terminal_id
            )

        require_idle(db,terminal_id)""",
)

source = replace_once(
    source,
    """            snapshot_request_id=snapshot_request_id,
            reason=intent["reason"]
        )""",
    """            snapshot_request_id=snapshot_request_id,
            reason=intent["reason"],
            native_intent_id=native_intent_id,
        )""",
)

source = replace_once(
    source,
    """            and approval["target_id"]
                == intent["target_id"],
            "Approval identity mismatch"
        )""",
    """            and approval["target_id"]
                == intent["target_id"]
            and approval["user_id"]
                == intent["user_id"]
            and approval["finger_slot"]
                == intent["finger_slot"],
            "Approval identity mismatch"
        )""",
)

write(INTENT, source)


# ============================================================
# LOAD CANDIDATE MODULES
# ============================================================

def load(name):
    module_name = "services." + Path(name).stem

    spec = importlib.util.spec_from_file_location(
        module_name,
        candidate / name,
    )

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


approval = load(APPROVAL)
persistence = load(PERSISTENCE)
deletion = load(INTENT)

from services import terminal_employee_delete_scope_v1 as scope
from services import terminal_employee_delete_storage_v1 as storage
from services.terminal_permission_registry_v1 import required_permissions

check(
    persistence.prepare_employee_delete
        is approval.prepare_employee_delete,
    "Actual candidate approval preparation connected",
)

check(
    deletion.store_employee_delete
        is persistence.store_employee_delete,
    "Actual candidate approval persistence connected",
)

check(
    scope.get_intent is deletion.get_intent,
    "Actual candidate intent reader connected",
)


# ============================================================
# ISOLATED SQLITE FIXTURE
# ============================================================

db = sqlite3.connect(":memory:")

db.execute("PRAGMA foreign_keys=ON")
db.execute("PRAGMA recursive_triggers=ON")

db.executescript("""
CREATE TABLE "user" (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL,
    role TEXT NOT NULL,
    employee_time_tracking_enabled INTEGER NOT NULL
);

CREATE TABLE erp_access_override (
    user_id INTEGER NOT NULL,
    permission_code TEXT NOT NULL,
    effect TEXT NOT NULL,
    PRIMARY KEY(user_id,permission_code)
);

CREATE TABLE wccr_terminals_v1 (
    id INTEGER PRIMARY KEY,
    enabled INTEGER NOT NULL
);

CREATE TABLE wccr_terminal_employee_policy_v1 (
    user_id INTEGER PRIMARY KEY,
    enabled INTEGER NOT NULL,
    enrollment_allowed INTEGER NOT NULL,
    replacement_allowed INTEGER NOT NULL
);

CREATE TABLE wccr_terminal_fingerprint_v1 (
    id INTEGER PRIMARY KEY,
    terminal_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    finger_slot INTEGER NOT NULL,
    fingerprint_id INTEGER NOT NULL,
    state TEXT NOT NULL,
    verified_at TEXT
);

CREATE TABLE wccr_terminal_inventory_request_v1 (
    request_id TEXT PRIMARY KEY,
    actor_id INTEGER NOT NULL,
    terminal_id INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    completed_at INTEGER,
    snapshot_request_id TEXT
);

CREATE TABLE wccr_terminal_scanner_inventory_v1 (
    terminal_id INTEGER NOT NULL,
    request_id TEXT PRIMARY KEY,
    captured_at INTEGER NOT NULL,
    accepted_at INTEGER NOT NULL
);

CREATE TABLE wccr_terminal_maintenance_approval_v1 (
    approval_id TEXT PRIMARY KEY,
    terminal_id INTEGER NOT NULL,
    scanner_uid TEXT NOT NULL,
    key_id TEXT NOT NULL,
    actor_id INTEGER NOT NULL,
    action TEXT NOT NULL,
    target_id INTEGER,
    before_json TEXT NOT NULL,
    after_json TEXT NOT NULL,
    reason TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    state TEXT NOT NULL,
    completed_at INTEGER
);

CREATE TABLE wccr_terminal_enrollment_intent_v1 (
    terminal_id INTEGER NOT NULL,
    state TEXT NOT NULL
);
""")

db.execute("BEGIN")

deletion.install_schema(db)
scope.install_schema(db)
storage.install_schema(db)

db.executemany(
    'INSERT INTO "user" VALUES (?,?,?,?)',
    [
        (101,"DELEGATED","user",1),
        (102,"OTHER_ACTOR","user",1),
        (201,"EMPLOYEE","user",1),
        (202,"OTHER_EMPLOYEE","user",1),
    ],
)

db.execute(
    "INSERT INTO wccr_terminals_v1 VALUES (1,1)"
)

db.executemany(
    """
    INSERT INTO wccr_terminal_employee_policy_v1
    VALUES (?,1,1,1)
    """,
    [(201,), (202,)],
)

db.executemany(
    """
    INSERT INTO wccr_terminal_fingerprint_v1
    VALUES (?,?,?,?,?,'active',?)
    """,
    [
        (301,1,201,1,10,"2026-12-16T12:00:00"),
        (302,1,201,2,11,"2026-12-16T12:00:00"),
        (303,1,202,1,12,"2026-12-16T12:00:00"),
    ],
)


def grant(action, effect="ALLOW"):

    rights = required_permissions(action)

    check(bool(rights), "Permission: " + action)

    for code in rights:
        db.execute(
            """
            INSERT OR REPLACE INTO erp_access_override
            VALUES (101,?,?)
            """,
            (code,effect),
        )


grant("terminal_admin_access")
grant("revoke")
grant("enroll")
grant("replace")

db.commit()


def counts():

    return tuple(
        db.execute(
            "SELECT COUNT(*) FROM " + table
        ).fetchone()[0]
        for table in (
            deletion.TABLE,
            scope.TABLE,
            storage.TABLE,
            approval.TABLE,
        )
    )


def rejected(operation, label):

    before = counts()

    try:
        operation()

    except (
        PermissionError,
        ValueError,
        RuntimeError,
        sqlite3.IntegrityError,
    ):

        check(
            counts() == before,
            label + " - no partial writes",
        )

        return

    raise AssertionError(label)


# Controlled clock and inventory transport.
# Real approval policy, storage and scope are exercised.

now = int(time.time())

scanner_uid = "02:00:00:00:00:01"
key_id = str(uuid.uuid4())


def make_intent(
    operation="delete",
    native=True,
    expired=False,
):

    intent_id = str(uuid.uuid4())
    request_id = str(uuid.uuid4())
    snapshot_id = str(uuid.uuid4())

    # WCCR_FIXTURE_TTL_FIX1
    created = now - 121 if expired else now - 5
    expires = created + 120

    inventory_completed = (
        created + 3 if expired else now - 2
    )

    snapshot_captured = inventory_completed - 1

    db.execute(
        """
        INSERT INTO wccr_terminal_inventory_request_v1
        VALUES (?,?,?,?,?,?)
        """,
        (
            request_id,
            101,
            1,
            created,
            inventory_completed,
            snapshot_id,
        ),
    )

    db.execute(
        """
        INSERT INTO wccr_terminal_scanner_inventory_v1
        VALUES (?,?,?,?)
        """,
        (
            1,
            snapshot_id,
            snapshot_captured,
            inventory_completed,
        ),
    )

    reason = (
        "Fingerprint replacement requested from terminal administration"
        if operation == "reregister"
        else "Employee fingerprint deletion requested from terminal administration"
    )

    db.execute(
        f"""
        INSERT INTO {deletion.TABLE} (
            intent_id,
            terminal_id,
            actor_id,
            user_id,
            binding_id,
            binding_verified_at,
            finger_slot,
            target_id,
            inventory_request_id,
            reason,
            created_at,
            expires_at,
            state
        )
        VALUES (
            ?,1,101,201,301,
            '2026-12-16T12:00:00',
            1,10,?,?,?,?,
            'waiting_inventory'
        )
        """,
        (
            intent_id,
            request_id,
            reason,
            created,
            expires,
        ),
    )

    if native:

        scope.bind_intent(
            db,
            intent_id=intent_id,
            authenticated_actor_id=101,
            terminal_id=1,
            user_id=201,
            finger_slot=1,
            binding_id=301,
            target_id=10,
            operation=operation,
            account_active=lambda uid: True,
        )

    return intent_id, snapshot_id


def snapshot_provider(snapshot_id):

    def provider(connection, *, terminal_id, now):

        check(
            connection is db and terminal_id == 1,
            "Expected snapshot terminal",
        )

        return {
            "request_id": snapshot_id,
            "scanner_uid": scanner_uid,
            "key_id": key_id,
            "physical_inventory": (10,11,12,99),
        }

    return provider


def promote(snapshot_id):

    with patch.object(
        approval,
        "require_fresh_snapshot",
        snapshot_provider(snapshot_id),
    ):

        return deletion.promote_verified_inventory(
            db,
            terminal_id=1,
            snapshot_request_id=snapshot_id,
        )


def prepare(intent_id, snapshot_id, **changes):

    intent = deletion.get_intent(db,intent_id)

    args = {
        "actor_id": 101,
        "terminal_id": 1,
        "user_id": 201,
        "finger_slot": 1,
        "target_id": 10,
        "snapshot_request_id": snapshot_id,
        "reason": intent["reason"],
        "native_intent_id": intent_id,
    }

    args.update(changes)

    with patch.object(
        approval,
        "require_fresh_snapshot",
        snapshot_provider(snapshot_id),
    ):

        return approval.prepare_employee_delete(
            db, **args
        )


# ============================================================
# CORE 1: EXACT NATIVE AUTHORIZATION
# ============================================================

db.execute("BEGIN")

intent_id, snapshot_id = make_intent()

for field, value in (
    ("actor_id",102),
    ("terminal_id",2),
    ("user_id",202),
    ("finger_slot",2),
    ("target_id",11),
    ("snapshot_request_id",str(uuid.uuid4())),
    ("reason","Different reason"),
):

    rejected(
        lambda f=field,v=value: prepare(
            intent_id,
            snapshot_id,
            **{f:v},
        ),
        "Approval substitution denied: " + field,
    )

grant("revoke","DENY")

rejected(
    lambda: promote(snapshot_id),
    "Permission revoked before approval",
)

grant("revoke")

check(
    counts() == (1,1,0,0),
    "Denied promotion created no approval",
)

result = promote(snapshot_id)

check(
    result["state"] == "approved",
    "Delegated native promotion approved",
)

check(
    result["binding_id"] == 301
    and result["target_id"] == 10
    and result["user_id"] == 201
    and result["finger_slot"] == 1,
    "Exact employee approval identity",
)

check(
    counts() == (1,1,1,1),
    "Intent, scope, approval and sidecar linked",
)

saved = deletion.get_intent(db,intent_id)

check(
    saved["state"] == "approved"
    and saved["approval_id"] == result["approval_id"],
    "Intent consumed by exact approval",
)

row = db.execute(
    f"""
    SELECT binding_id,user_id,finger_slot,fingerprint_id
    FROM {storage.TABLE}
    WHERE approval_id=?
    """,
    (result["approval_id"],),
).fetchone()

check(
    row == (301,201,1,10),
    "Actual immutable employee sidecar persisted",
)

check(
    promote(snapshot_id) is None,
    "Consumed intent cannot create another approval",
)

check(
    db.execute(
        """
        SELECT COUNT(*)
        FROM wccr_terminal_fingerprint_v1
        WHERE state='active'
        """
    ).fetchone()[0] == 3,
    "Approval does not revoke fingerprints",
)

db.rollback()


# ============================================================
# CORE 2: ROLLBACK AFTER APPROVAL STORAGE
# ============================================================

db.execute("BEGIN")

intent_id, snapshot_id = make_intent()

real_store = deletion.store_employee_delete


def fail_after_store(connection, **kwargs):

    real_store(connection, **kwargs)

    check(
        counts() == (1,1,1,1),
        "Injected failure after actual approval storage",
    )

    raise RuntimeError("Injected approval failure")


with patch.object(
    deletion,
    "store_employee_delete",
    fail_after_store,
):

    rejected(
        lambda: promote(snapshot_id),
        "Approval storage rollback",
    )

check(
    deletion.get_intent(db,intent_id)["state"]
        == "waiting_inventory",
    "Rollback preserves original waiting intent",
)

check(
    counts() == (1,1,0,0),
    "No orphan approval or sidecar",
)

db.rollback()


# ============================================================
# CORE 3: REPLACEMENT PERMISSIONS
# ============================================================

db.execute("BEGIN")

intent_id, snapshot_id = make_intent(
    operation="reregister"
)

grant("replace","DENY")

rejected(
    lambda: promote(snapshot_id),
    "Replacement permission revoked before promotion",
)

grant("replace")

result = promote(snapshot_id)

check(
    result["state"] == "approved"
    and scope.load_scope(
        db,intent_id
    )["operation"] == "reregister",
    "Replacement approval preserves explicit scope",
)

db.rollback()


# ============================================================
# CORE 4: LEGACY AUTHORIZATION IS NOT BYPASSED
# ============================================================

db.execute("BEGIN")

intent_id, snapshot_id = make_intent(
    operation="reregister",
    native=False,
)

rejected(
    lambda: promote(snapshot_id),
    "Legacy reason cannot grant delegated authorization",
)

# Controlled successful technical authorization.
# Native code must not be required for existing ERP callers.

def technical_authorization(connection, actor_id):

    return lambda actor, terminal, action: (
        actor == actor_id
        and terminal == 1
        and action == "delete_one"
    )


with patch.object(
    deletion,
    "authorization",
    technical_authorization,
), patch.object(
    approval,
    "authorization",
    technical_authorization,
):

    result = promote(snapshot_id)

    check(
        result["state"] == "approved",
        "Original ERP promotion path preserved",
    )

    check(
        scope.load_scope(db,intent_id) is None,
        "Legacy approval did not acquire native scope",
    )

db.rollback()


# ============================================================
# CORE 5: EXPIRED NATIVE INTENT
# ============================================================

db.execute("BEGIN")

intent_id, snapshot_id = make_intent(
    expired=True,
)

rejected(
    lambda: prepare(intent_id,snapshot_id),
    "Expired native approval rejected",
)

check(
    promote(snapshot_id) is None,
    "Expired intent cannot be promoted",
)

check(
    counts()[2:] == (0,0),
    "Expired intent created no approval",
)

db.rollback()


# ============================================================
# CORE 6: DATABASE INTEGRITY
# ============================================================

db.execute("BEGIN")

check(
    db.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0] == "ok",
    "SQLite integrity",
)

check(
    db.execute(
        "PRAGMA foreign_key_check"
    ).fetchall() == [],
    "SQLite foreign keys",
)

db.rollback()
db.close()

print("=" * 76)
print("ACTUAL PROMOTION: VERIFIED")
print("ACTUAL APPROVAL PREPARATION: VERIFIED")
print("ACTUAL APPROVAL PERSISTENCE: VERIFIED")
print("ACTUAL EMPLOYEE SIDECAR SCHEMA: VERIFIED")
print("ACTUAL EMPLOYEE AUTHORIZATION: VERIFIED")
print("INVENTORY SNAPSHOT PROVIDER: CONTROLLED FIXTURE")
print("MAINTENANCE APPROVAL TABLE: CONTROLLED FIXTURE")
print("LEGACY SUCCESS AUTHORIZATION: CONTROLLED FIXTURE")
print("DATABASE: ISOLATED MEMORY ONLY")
print("NATIVE INVENTORY APPROVAL CORE TESTS: PASS")
print("=" * 76)