import ast
import copy
import hashlib
import pathlib
import sqlite3
import sys

original = pathlib.Path(sys.argv[1])
candidate = pathlib.Path(sys.argv[2])

raw = original.read_bytes()
source = raw.decode("utf-8-sig")

count = 0

def check(condition, message):
    global count

    if not condition:
        raise AssertionError(message)

    count += 1
    print("PASS:", message)

tree = ast.parse(source)

check(
    "WCCR_TRUSTED_TERMINAL_ID_V1" not in source,
    "Patch not previously installed"
)

functions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "status_operation"
]

check(
    len(functions) == 1,
    "Unique status operation"
)

outer = functions[0]

callbacks = [
    node for node in outer.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "operation"
]

check(
    len(callbacks) == 1,
    "Unique authorized callback"
)

callback = callbacks[0]

returns = [
    node for node in callback.body
    if isinstance(node, ast.Return)
    and isinstance(node.value, ast.Dict)
]

check(
    len(returns) == 1,
    "Unique status response"
)

response = returns[0]

keys = [
    key.value
    for key in response.value.keys
    if isinstance(key, ast.Constant)
]

check(
    keys == [
        "status",
        "terminal_uid",
        "session_id",
        "expires_at",
        "server_time"
    ],
    "Original response contract verified"
)

lines = source.splitlines(keepends=True)

newline = "\r\n" if "\r\n" in source else "\n"

position = response.lineno - 1

indent = " " * response.col_offset

check(
    lines[position].strip() == "return {",
    "Exact response insertion point"
)

addition = [
    indent + "# WCCR_TRUSTED_TERMINAL_ID_V1" + newline,
    indent + 'terminal_id = context["terminal_id"]' + newline,
    indent + "require(" + newline,
    indent + "    type(terminal_id) is int" + newline,
    indent + "    and 0 < terminal_id <= 9223372036854775807" + newline,
    indent + ")" + newline
]

lines[position:position] = addition

field_position = position + len(addition) + 1

lines.insert(
    field_position,
    indent + '    "terminal_id": terminal_id,' + newline
)

patched = "".join(lines)

compile(
    patched,
    str(candidate),
    "exec"
)

check(True, "Candidate Python syntax")

patched_tree = ast.parse(patched)

def find_status(module):
    return next(
        node for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "status_operation"
    )

def find_callback(function):
    return next(
        node for node in function.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "operation"
    )

patched_outer = find_status(patched_tree)

normalized = copy.deepcopy(patched_tree)

normalized_callback = find_callback(
    find_status(normalized)
)

normalized_callback.body = [
    node for node in normalized_callback.body
    if not (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "terminal_id"
    )
    and not (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "require"
        and any(
            isinstance(item, ast.Name)
            and item.id == "terminal_id"
            for item in ast.walk(node)
        )
    )
]

normalized_response = next(
    node for node in normalized_callback.body
    if isinstance(node, ast.Return)
)

for index, key in enumerate(
    normalized_response.value.keys
):
    if (
        isinstance(key, ast.Constant)
        and key.value == "terminal_id"
    ):
        del normalized_response.value.keys[index]
        del normalized_response.value.values[index]
        break
else:
    raise AssertionError("New identity field missing")

check(
    ast.dump(
        normalized,
        include_attributes=False
    )
    ==
    ast.dump(
        tree,
        include_attributes=False
    ),
    "All unrelated Python logic preserved"
)

def require(condition):
    if not condition:
        raise PermissionError("Rejected")

class Authorization:

    def __init__(self, connection):
        self.connection = connection

    def execute(
        self,
        *,
        expected_action,
        operation,
        **data
    ):
        require(
            expected_action == "SESSION_STATUS"
        )

        require(
            data["action"] == expected_action
        )

        return operation(
            self.connection,
            data["context"],
            data["payload"]
        )

def load_function(node):

    namespace = {
        "require": require,
        "GuardedTerminalSessionAuthorization":
            Authorization
    }

    module = ast.Module(
        body=[copy.deepcopy(node)],
        type_ignores=[]
    )

    exec(
        compile(
            ast.fix_missing_locations(module),
            "<isolated-status>",
            "exec"
        ),
        namespace
    )

    return namespace["status_operation"]

old_status = load_function(outer)
new_status = load_function(patched_outer)

def expect_rejected(function, error, message):

    try:
        function()
    except error:
        check(True, message)
    else:
        raise AssertionError(message)

db = sqlite3.connect(":memory:")

try:

    db.execute("""
        CREATE TABLE wccr_terminal_sessions_v1 (
            session_id TEXT PRIMARY KEY,
            expires_at INTEGER NOT NULL,
            revoked_at INTEGER
        )
    """)

    db.execute("""
        INSERT INTO wccr_terminal_sessions_v1
        VALUES ('test-session', 1800000900, NULL)
    """)

    context = {
        "terminal_id": 73,
        "terminal_uid": "WCCR-TEST-TERMINAL",
        "session_id": "test-session",
        "accepted_at": 1800000000
    }

    data = {
        "action": "SESSION_STATUS",
        "payload": b"{}",
        "context": context
    }

    baseline = old_status(db, data)
    result = new_status(db, data)

    check(
        result["terminal_id"] == 73,
        "Identity returned from authorized context"
    )

    remaining = dict(result)
    remaining.pop("terminal_id")

    check(
        remaining == baseline,
        "All existing response fields preserved"
    )

    context["terminal_id"] = 194

    check(
        new_status(db, data)["terminal_id"] == 194,
        "No hardcoded terminal identity"
    )

    context["terminal_id"] = 9223372036854775807

    check(
        new_status(db, data)["terminal_id"]
        == 9223372036854775807,
        "Maximum signed 64-bit identity accepted"
    )

    for invalid in (
        None,
        True,
        False,
        0,
        -1,
        "73",
        73.0,
        9223372036854775808
    ):

        context["terminal_id"] = invalid

        expect_rejected(
            lambda: new_status(db, data),
            PermissionError,
            "Invalid terminal identity rejected: "
            + repr(invalid)
        )

    context.pop("terminal_id")

    expect_rejected(
        lambda: new_status(db, data),
        KeyError,
        "Missing terminal identity rejected"
    )

    context["terminal_id"] = 73

    data["payload"] = b'{"terminal_id":999}'

    expect_rejected(
        lambda: new_status(db, data),
        PermissionError,
        "Client payload cannot override identity"
    )

    data["payload"] = b"{}"
    data["action"] = "WRONG_ACTION"

    expect_rejected(
        lambda: new_status(db, data),
        PermissionError,
        "Wrong action rejected"
    )

    data["action"] = "SESSION_STATUS"

    context["session_id"] = "unknown-session"

    expect_rejected(
        lambda: new_status(db, data),
        PermissionError,
        "Unknown session rejected"
    )

    context["session_id"] = "test-session"

    db.execute("""
        UPDATE wccr_terminal_sessions_v1
        SET revoked_at=1800000001
    """)

    expect_rejected(
        lambda: new_status(db, data),
        PermissionError,
        "Revoked session rejected"
    )

finally:
    db.close()

check(True, "Isolated SQLite closed")

encoded = patched.encode("utf-8")

if raw.startswith(b"\xef\xbb\xbf"):
    encoded = b"\xef\xbb\xbf" + encoded

candidate.write_bytes(encoded)

check(
    candidate.read_bytes() == encoded,
    "Candidate saved and verified"
)

print(
    "CANDIDATE SHA256:",
    hashlib.sha256(encoded).hexdigest().upper()
)

print("CORE TESTS PASSED:", count)
print("CORE TESTS: PASS")