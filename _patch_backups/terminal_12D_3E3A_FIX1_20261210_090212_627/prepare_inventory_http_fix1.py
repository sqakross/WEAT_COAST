import ast
import hashlib
import importlib.util
import inspect
import pathlib
import sqlite3
import sys
import time
import uuid

root = pathlib.Path(sys.argv[1]).resolve()
work = pathlib.Path(sys.argv[2]).resolve()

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

expected = {
    services / "terminal_scanner_inventory_runtime_v1.py":
        "839D5A7E373D942068EDDD3B232C9750451F41CD1A92CB5878913597998853C1",

    services / "terminal_scanner_inventory_payload_v1.py":
        "8109BBF53F28C0726A3D6A07E0DD92D6D4576641ACEC6E9926D105B71F356BFD",

    services / "terminal_maintenance_http_v1.py":
        "0C3D75D75227136B2EB246FA644E9AA5BD45BDD11E83F52599430A15FCDF3AE8",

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

from services import terminal_session_http_v1 as session_http

from services import terminal_maintenance_http_v1 as maintenance

from services import terminal_scanner_inventory_runtime_v1 as runtime

from services import terminal_scanner_inventory_payload_v1 as payload

from services import terminal_session_crypto_v1 as crypto

from services.terminal_session_runtime_guard_v1 import (
    GuardedTerminalSessionAuthorization,
)

from services.terminal_maintenance_recovery_v1 import (
    housekeeping,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE as APPROVAL_TABLE,
)

print()
print("ACTUAL MAINTENANCE REQUEST PARSER")
print(inspect.getsource(maintenance.parse_request))

print()
print("ACTUAL SESSION HTTP DISPATCH")
print(inspect.getsource(session_http.dispatch))

# Reuse the existing verified request parser.
# Only its action and canonical payload encoder
# are replaced in the staged inventory parser.

parser_source = inspect.getsource(
    maintenance.parse_request
)

parser_tree = ast.parse(parser_source)

parser_node = parser_tree.body[0]

ok(
    isinstance(parser_node, ast.FunctionDef),
    "Existing request parser located"
)

ok(
    [arg.arg for arg in parser_node.args.args]
        == ["raw", "action"],
    "Existing parser argument contract"
)

parser_node.name = "_parse_inventory_request"

parser_node.decorator_list = []

# The cloned parser keeps the original envelope
# validation and session signature parsing.

parser_node.args.args = [
    parser_node.args.args[0]
]

parser_node.body.insert(
    0,
    ast.Assign(
        targets=[
            ast.Name(
                id="action",
                ctx=ast.Store(),
            )
        ],
        value=ast.Constant(
            value="inventory.snapshot"
        ),
    )
)

class ParserTransformer(ast.NodeTransformer):

    def __init__(self):
        self.canonical_replacements = 0

    def visit_Call(self, node):

        self.generic_visit(node)

        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "canonical_bytes"
        ):

            if (
                len(node.args) == 2
                and not node.keywords
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "action"
            ):

                node.args = [node.args[1]]

                self.canonical_replacements += 1

            else:

                raise AssertionError(
                    "Unexpected canonical encoder contract"
                )

        return node

transformer = ParserTransformer()

parser_node = transformer.visit(parser_node)

ast.fix_missing_locations(parser_node)

ok(
    transformer.canonical_replacements == 1,
    "Canonical inventory encoder connected"
)

generated_parser = ast.unparse(parser_node)

print()
print("GENERATED INVENTORY PARSER")
print(generated_parser)

http_source = '''
import json

from services.terminal_maintenance_http_v1 import SESSION_FIELDS

from services import terminal_session_http_v1 as session_http

from services import terminal_session_crypto_v1 as crypto

from services.terminal_scanner_inventory_payload_v1 import (
    ACTION,
    SIGNED_ACTION,
    canonical_bytes,
)

from services.terminal_scanner_inventory_runtime_v1 import (
    store_verified,
)

from services.terminal_session_runtime_guard_v1 import (
    GuardedTerminalSessionAuthorization,
)

from services.terminal_maintenance_recovery_v1 import (
    housekeeping,
)

from services.terminal_maintenance_approval_v1 import (
    TABLE as APPROVAL_TABLE,
)

import sqlite3

ACTIONS = {
    ACTION: SIGNED_ACTION,
}

''' + generated_parser + '''

def pending_maintenance(connection, context):

    crypto.require(connection.in_transaction)

    terminal_id = context["terminal_id"]

    now = context["accepted_at"]

    housekeeping(
        connection,
        terminal_id=terminal_id,
        now=now,
    )

    cursor = connection.execute(
        "SELECT approval_id, action, state, target_id, "
        "created_at, expires_at "
        "FROM " + APPROVAL_TABLE +
        " WHERE terminal_id=? "
        "AND scanner_uid=? "
        "AND key_id=? "
        "AND state IN "
        "('approved','dispatched','recovery_required') "
        "ORDER BY created_at",
        (
            terminal_id,
            context["scanner_uid"],
            context["key_id"],
        ),
    )

    rows = cursor.fetchall()

    crypto.require(len(rows) <= 1)

    if not rows:
        return None

    row = dict(
        zip(
            [item[0] for item in cursor.description],
            rows[0],
        )
    )

    # This is a notification only.
    # It never authorizes a scanner command.

    return row


class ScannerInventoryHttpService:

    def execute(self, conn, data):

        crypto.require(type(data) is dict)

        request = dict(data)

        crypto.require(
            request.get("action") == SIGNED_ACTION
        )

        issued_at = request["issued_at"]

        def operation(connection, context, signed_payload):

            crypto.require(connection is conn)

            try:

                result = store_verified(
                    connection,
                    context=context,
                    signed_payload=signed_payload,
                    issued_at=issued_at,
                )

                result["maintenance"] = pending_maintenance(
                    connection,
                    context,
                )

                return result

            except (
                ValueError,
                TypeError,
                KeyError,
                sqlite3.IntegrityError,
            ) as exc:

                raise crypto.SessionRejected(
                    "Scanner inventory rejected"
                ) from exc

        return GuardedTerminalSessionAuthorization(
            conn
        ).execute(
            **request,
            expected_action=SIGNED_ACTION,
            operation=operation,
        )

    def inventory_http(self):

        return session_http.dispatch(
            _parse_inventory_request,
            self.execute,
        )
'''

ast.parse(http_source)

compile(
    http_source,
    "<inventory-http>",
    "exec",
)

ok(True, "Complete inventory HTTP syntax")

http_stage = work / "terminal_scanner_inventory_http_v1.py"

http_stage.write_bytes(
    http_source.encode("utf-8")
)

spec = importlib.util.spec_from_file_location(
    "wccr_inventory_http_staged",
    http_stage,
)

http = importlib.util.module_from_spec(spec)

spec.loader.exec_module(http)

# Test the actual parser using a canonical
# inventory request envelope.

now = int(time.time())

request_id = str(uuid.uuid4())

body = {
    "session_id": str(uuid.uuid4()),
    "terminal_uid": "WCCR-TERMINAL-01",
    "scanner_uid": "CC:35:5A:00:4B:FB",
    "key_id": str(uuid.uuid4()),
    "session_token": "a" * 64,
    "request_id": request_id,
    "issued_at": now,
    "signature_hex": "3006020101020101",
    "payload": {
        "physical_inventory": [1, 2, 3],
        "physical_count": 3,
        "captured_at": now,
    },
}

import json

def encode_request(document):

    return json.dumps(
        document,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")

parsed = http._parse_inventory_request(
    encode_request(body)
)

ok(
    parsed["action"] == payload.SIGNED_ACTION,
    "Inventory parser binds dedicated signed action"
)

ok(
    parsed["payload"] ==
        payload.canonical_bytes(body["payload"]),
    "Inventory parser produces canonical signed bytes"
)

ok(
    parsed["request_id"] == request_id,
    "Inventory parser preserves request identity"
)

ok(
    isinstance(parsed["signature_der"], bytes),
    "Existing signature parser reused"
)

def rejected(callback, message):

    try:
        callback()

    except (
        ValueError,
        TypeError,
        KeyError,
        PermissionError,
        crypto.SessionRejected,
    ):

        ok(True, message)

    else:

        raise AssertionError(
            "Unexpected acceptance: " + message
        )

rejected(
    lambda: http._parse_inventory_request(
        encode_request(
            dict(body, unexpected=True)
        )
    ),
    "Unexpected envelope field rejected"
)

rejected(
    lambda: http._parse_inventory_request(
        encode_request(
            dict(
                body,
                payload={
                    "physical_inventory": [1, 2, 3],
                    "physical_count": 2,
                    "captured_at": now,
                },
            )
        )
    ),
    "Invalid scanner inventory rejected"
)

# Stage migration without changing production.

migration_source = '''
"""WCCR terminal scanner inventory storage."""

from alembic import op

from services.terminal_scanner_inventory_runtime_v1 import (
    STATEMENTS,
)

revision = "wccrterminal13"

down_revision = "wccrterminal12"

branch_labels = None

depends_on = None


def upgrade():

    for statement in STATEMENTS:

        op.execute(statement)


def downgrade():

    raise RuntimeError(
        "Automatic downgrade of verified scanner inventory "
        "is disabled; use the verified database backup."
    )
'''

compile(
    migration_source,
    "<inventory-migration>",
    "exec",
)

migration_stage = (
    work /
    "wccrterminal13_scanner_inventory.py"
)

migration_stage.write_bytes(
    migration_source.encode("utf-8")
)

ok(True, "Migration wccrterminal13 staged")

migration_target = (
    root /
    "migrations" /
    "versions" /
    migration_stage.name
)

http_target = services / http_stage.name

ok(
    not migration_target.exists()
    and not http_target.exists(),
    "Production installation targets absent"
)

# Verify actual Alembic migration on memory copy.

from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine

db_path = root / "instance" / "inventory.db"

ok(
    db_path.is_file(),
    "Production database located"
)

source = sqlite3.connect(
    db_path.as_uri() + "?mode=ro",
    uri=True,
    timeout=15,
)

source.execute("PRAGMA query_only=ON")

memory = sqlite3.connect(":memory:")

try:
    source.backup(memory)
finally:
    source.close()

memory.execute("PRAGMA foreign_keys=ON")
memory.execute("PRAGMA recursive_triggers=ON")

ok(
    memory.execute(
        "PRAGMA database_list"
    ).fetchone()[2] == "",
    "Independent memory database"
)

ok(
    memory.execute(
        "SELECT version_num FROM alembic_version"
    ).fetchall() == [("wccrterminal12",)],
    "Production revision checkpoint"
)

baseline_fk = sorted(
    memory.execute(
        "PRAGMA foreign_key_check"
    ).fetchall(),
    key=repr,
)

original_schema = memory.execute(
    """
    SELECT type,name,tbl_name,sql
    FROM sqlite_master
    ORDER BY type,name
    """
).fetchall()

migration_spec = importlib.util.spec_from_file_location(
    "wccr_inventory_migration_staged",
    migration_stage,
)

migration = importlib.util.module_from_spec(
    migration_spec
)

migration_spec.loader.exec_module(migration)

engine = create_engine(
    "sqlite://",
    creator=lambda: memory,
)

with engine.begin() as connection:

    context = MigrationContext.configure(
        connection
    )

    with Operations.context(context):

        migration.upgrade()

ok(
    memory.execute(
        """
        SELECT COUNT(*)
        FROM sqlite_master
        WHERE type='table'
          AND name=?
        """,
        (runtime.TABLE,),
    ).fetchone()[0] == 1,
    "Actual Alembic upgrade creates inventory table"
)

new_schema = memory.execute(
    """
    SELECT type,name,tbl_name,sql
    FROM sqlite_master
    ORDER BY type,name
    """
).fetchall()

ok(
    all(
        row in new_schema
        for row in original_schema
    ),
    "Original database schema preserved"
)

# Test approval discovery with real ERP schema.

identity = memory.execute(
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
    "Actual pilot terminal identity resolved"
)

terminal_id, terminal_uid, scanner_uid, key_id = identity[0]

context = {
    "terminal_id": terminal_id,
    "terminal_uid": terminal_uid,
    "scanner_uid": scanner_uid,
    "key_id": key_id,
    "accepted_at": now,
}

memory.execute("BEGIN IMMEDIATE")

try:

    pending = http.pending_maintenance(
        memory,
        context,
    )

    print("PENDING_MAINTENANCE:", pending)

    ok(
        pending is None
        or pending["state"] in (
            "approved",
            "dispatched",
            "recovery_required",
        ),
        "Pending approval discovery compatible with ERP"
    )

finally:

    memory.rollback()

ok(
    sorted(
        memory.execute(
            "PRAGMA foreign_key_check"
        ).fetchall(),
        key=repr,
    ) == baseline_fk,
    "No new foreign key violations"
)

ok(
    memory.execute(
        "PRAGMA integrity_check"
    ).fetchall() == [("ok",)],
    "Database integrity preserved"
)

engine.dispose()

ok(
    all(
        sha(path) == digest
        for path, digest in protected.items()
    ),
    "All protected production files unchanged"
)

print()
print("=" * 76)
print("FINAL STAGING RESULT")
print("=" * 76)

print("CORE_TESTS_PASS=" + str(checks))
print("HTTP_CANDIDATE:", http_stage)
print("HTTP_SHA256:", sha(http_stage))
print("MIGRATION_CANDIDATE:", migration_stage)
print("MIGRATION_SHA256:", sha(migration_stage))
print("INVENTORY_HTTP_PARSER_TEST=PASS")
print("PENDING_APPROVAL_QUERY_TEST=PASS")
print("ALEMBIC_UPGRADE_ON_COPY=PASS")
print("PRODUCTION_SOURCE_WRITES=0")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("REAL_SIGNED_INVENTORY_INTEGRATION=PENDING")
print("HTTP_ROUTE_INSTALLED=NO")
print("PRODUCTION_MIGRATION_APPLIED=NO")
print("LIVE_DELETE_ENABLED=NO")