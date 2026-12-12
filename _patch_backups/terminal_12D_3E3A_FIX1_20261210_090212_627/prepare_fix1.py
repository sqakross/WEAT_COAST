import ast
import hashlib
import inspect
import pathlib
import symtable
import sys

root = pathlib.Path(sys.argv[1]).resolve()
previous = pathlib.Path(sys.argv[2]).resolve()
runner = pathlib.Path(sys.argv[3]).resolve()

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

ok(
    previous.is_file(),
    "Previous staging installer exists"
)

previous_hash = sha(previous)

services = root / "services"

maintenance_path = (
    services / "terminal_maintenance_http_v1.py"
)

ok(
    sha(maintenance_path) ==
    "0C3D75D75227136B2EB246FA644E9AA5BD45BDD11E83F52599430A15FCDF3AE8",
    "Verified Maintenance HTTP checkpoint"
)

ok(
    sha(
        services /
        "terminal_scanner_inventory_runtime_v1.py"
    ) ==
    "839D5A7E373D942068EDDD3B232C9750451F41CD1A92CB5878913597998853C1",
    "Verified Inventory Runtime checkpoint"
)

ok(
    sha(
        services /
        "terminal_scanner_inventory_payload_v1.py"
    ) ==
    "8109BBF53F28C0726A3D6A07E0DD92D6D4576641ACEC6E9926D105B71F356BFD",
    "Verified Inventory Payload checkpoint"
)

http_target = (
    services /
    "terminal_scanner_inventory_http_v1.py"
)

migration_target = (
    root /
    "migrations" /
    "versions" /
    "wccrterminal13_scanner_inventory.py"
)

ok(
    not http_target.exists(),
    "Failed staging did not install HTTP module"
)

ok(
    not migration_target.exists(),
    "Failed staging did not install migration"
)

from services import terminal_maintenance_http_v1 as maintenance

from services import terminal_session_http_v1 as session_http

from services import terminal_session_crypto_v1 as crypto

from services import terminal_scanner_inventory_payload_v1 as payload

import json
import builtins

fields = maintenance.SESSION_FIELDS

ok(
    isinstance(fields, (set, frozenset)),
    "Original session field contract located"
)

expected_fields = {
    "session_id",
    "terminal_uid",
    "scanner_uid",
    "key_id",
    "session_token",
    "request_id",
    "issued_at",
    "signature_hex",
}

ok(
    set(fields) == expected_fields,
    "Original session envelope verified"
)

print(
    "SESSION_FIELDS:",
    sorted(fields)
)

source = previous.read_text(
    encoding="utf-8-sig"
)

ast.parse(source)

ok(
    True,
    "Previous installer syntax verified"
)

marker = (
    "http_source = '''\n"
    "from services import "
    "terminal_session_http_v1 as session_http\n"
)

replacement = (
    "http_source = '''\n"
    "import json\n\n"
    "from services.terminal_maintenance_http_v1 "
    "import SESSION_FIELDS\n\n"
    "from services import "
    "terminal_session_http_v1 as session_http\n"
)

ok(
    source.count(marker) == 1,
    "Unique staged HTTP module header located"
)

fixed = source.replace(
    marker,
    replacement,
    1
)

# Verify every global dependency of the
# generated parser before running the installer.

parser_source = inspect.getsource(
    maintenance.parse_request
)

parser_tree = ast.parse(parser_source)

parser_node = parser_tree.body[0]

parser_node.name = "_parse_inventory_request"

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

class Transformer(ast.NodeTransformer):

    def __init__(self):
        self.replacements = 0

    def visit_Call(self, node):

        self.generic_visit(node)

        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "canonical_bytes"
        ):

            ok(
                len(node.args) == 2
                and not node.keywords,
                "Original canonical encoder contract"
            )

            node.args = [node.args[1]]

            self.replacements += 1

        return node

transformer = Transformer()

parser_node = transformer.visit(
    parser_node
)

ast.fix_missing_locations(
    parser_node
)

ok(
    transformer.replacements == 1,
    "Canonical inventory encoder retained"
)

generated = ast.unparse(
    parser_node
)

namespace = {
    "json": json,
    "SESSION_FIELDS": fields,
    "session_http": session_http,
    "crypto": crypto,
    "canonical_bytes": payload.canonical_bytes,
    "ACTIONS": {
        payload.ACTION: payload.SIGNED_ACTION,
    },
}

symbols = symtable.symtable(
    generated,
    "<inventory-parser>",
    "exec",
)

dependencies = set()

def collect(table):

    for symbol in table.get_symbols():

        if (
            symbol.is_global()
            and symbol.is_referenced()
        ):

            dependencies.add(
                symbol.get_name()
            )

    for child in table.get_children():

        collect(child)

for child in symbols.get_children():

    collect(child)

missing = dependencies - (
    set(namespace)
    | set(vars(builtins))
)

print(
    "PARSER_GLOBAL_DEPENDENCIES:",
    sorted(dependencies)
)

ok(
    not missing,
    "All parser global dependencies resolved: "
    + repr(sorted(missing))
)

exec(
    compile(
        generated,
        "<inventory-parser>",
        "exec",
    ),
    namespace,
)

ok(
    callable(
        namespace["_parse_inventory_request"]
    ),
    "Generated parser compiled with complete dependencies"
)

# Execute the parser against the actual session
# envelope before starting the full staging tests.

import uuid
import time

now = int(time.time())

request = {
    "session_id": str(uuid.uuid4()),
    "terminal_uid": "WCCR-TERMINAL-01",
    "scanner_uid": "CC:35:5A:00:4B:FB",
    "key_id": str(uuid.uuid4()),
    "session_token": "a" * 64,
    "request_id": str(uuid.uuid4()),
    "issued_at": now,
    "signature_hex": "3006020101020101",
    "payload": {
        "physical_inventory": [1, 2, 3],
        "physical_count": 3,
        "captured_at": now,
    },
}

parsed = namespace[
    "_parse_inventory_request"
](
    json.dumps(
        request,
        separators=(",", ":"),
    ).encode("utf-8")
)

ok(
    parsed["action"] ==
    payload.SIGNED_ACTION,
    "Actual inventory parser execution"
)

ok(
    parsed["payload"] ==
    payload.canonical_bytes(
        request["payload"]
    ),
    "Canonical signed inventory preserved"
)

ok(
    parsed["request_id"] ==
    request["request_id"],
    "Original request identity preserved"
)

ok(
    isinstance(
        parsed["signature_der"],
        bytes,
    ),
    "Existing signature parser preserved"
)

ok(
    fixed.replace(
        replacement,
        marker,
        1,
    ) == source,
    "All original staging logic and tests preserved"
)

ast.parse(fixed)

compile(
    fixed,
    str(runner),
    "exec",
)

ok(
    True,
    "Complete FIX 1 installer syntax verified"
)

ok(
    sha(previous) == previous_hash,
    "Original installer unchanged"
)

runner.write_bytes(
    fixed.encode("utf-8")
)

ok(
    runner.is_file(),
    "Fixed staging installer prepared"
)

print("FIXED_INSTALLER_SHA256:", sha(runner))
print("FIX_CORE_TESTS_PASS=" + str(checks))
print("SESSION_FIELDS_DEPENDENCY_FIX=PASS")
print("JSON_DEPENDENCY_FIX=PASS")
print("PARSER_GLOBAL_DEPENDENCIES_TEST=PASS")
print("ACTUAL_PARSER_EXECUTION_TEST=PASS")
print("ORIGINAL_STAGING_TESTS_PRESERVED=YES")
print("FIX1_PREPARED=YES")