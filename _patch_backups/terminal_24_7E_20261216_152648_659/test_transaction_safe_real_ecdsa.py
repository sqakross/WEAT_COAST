import ast
import hashlib
import importlib.util
import inspect
import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch

root = Path(sys.argv[1])
candidate = Path(sys.argv[2])
previous_test = Path(sys.argv[3])

sys.path.insert(0, str(root))

def check(condition, label):

    if not condition:
        raise AssertionError(label)

    print("PASS:", label, flush=True)

def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

expected = (
    "56B4C9D5BD6A163D9BA6EDEBCF168D3E2"
    "3C0C8A26CE6DBF7507D8A93CA461EED"
)

check(
    sha(candidate) == expected,
    "Exact B7A HTTP candidate",
)

protected = {
    path: sha(path)
    for path in (root / "services").glob("terminal_*.py")
}

qualified = "services.terminal_admin_http_v1"

spec = importlib.util.spec_from_file_location(
    qualified,
    candidate,
)

admin = importlib.util.module_from_spec(spec)

sys.modules[qualified] = admin

spec.loader.exec_module(admin)

check(
    Path(admin.__file__).resolve()
    == candidate.resolve(),
    "Actual staged HTTP candidate loaded",
)

source = previous_test.read_text(
    encoding="utf-8-sig"
)

check(
    "admin = WCCR_CANDIDATE" in source,
    "Existing ECDSA candidate injection",
)

source = source.replace(
    "admin.AdminHttpService(",
    "admin.TransactionSafeAdminHttpService(",
)

check(
    "admin.TransactionSafeAdminHttpService(" in source,
    "Native HTTP service selected",
)

# Reuse the previously verified ECDSA fixture.
# Capture actual signed requests and verified guard calls.

tree = ast.parse(source)

check(
    issubclass(
        admin.TransactionSafeAdminHttpService,
        admin.NativeAdminHttpService,
    ),
    "Transaction-safe HTTP inheritance",
)

service_calls = [
    node for node in ast.walk(tree)
    if isinstance(node, ast.Call)
    and isinstance(node.func, ast.Attribute)
    and node.func.attr
        == "TransactionSafeAdminHttpService"
]

check(
    len(service_calls) > 0,
    "Actual ECDSA fixture uses transaction-safe service",
)

from services.terminal_session_runtime_guard_v1 import (
    GuardedTerminalSessionAuthorization as ActualGuard,
)

check(
    admin.GuardedTerminalSessionAuthorization
    is ActualGuard,
    "Actual production transaction guard selected",
)

safe_execute = (
    admin.TransactionSafeAdminHttpService.execute
)

safe_calls = []

def tracked_execute(self, conn, data, action):

    check(
        isinstance(
            self,
            admin.TransactionSafeAdminHttpService,
        ),
        "Actual transaction-safe service invoked",
    )

    check(
        isinstance(conn, sqlite3.Connection),
        "Actual SQLite connection",
    )

    check(
        conn.execute(
            "PRAGMA database_list"
        ).fetchone()[2] == "",
        "Isolated database only",
    )

    safe_calls.append(action)

    try:

        return safe_execute(
            self,
            conn,
            data,
            action,
        )

    finally:

        check(
            not conn.in_transaction,
            "Signed request leaves no open transaction",
        )

admin.TransactionSafeAdminHttpService.execute = (
    tracked_execute
)

calls = []

native_actions = {
    "admin.catalog": "employee_catalog",
    "admin.register": "register_fingerprint",
    "admin.delete": "delete_fingerprint",
    "admin.reregister": "reregister_fingerprint",
}

def handler(name):

    def invoke(connection, **kwargs):

        check(
            isinstance(connection, sqlite3.Connection),
            "Actual SQLite connection",
        )

        check(
            connection.in_transaction,
            "Native operation inside signed transaction",
        )

        check(
            connection.execute(
                "PRAGMA database_list"
            ).fetchone()[2] == "",
            "Native operation uses memory database",
        )

        identity = kwargs["sessions"].authorize(
            connection,
            context=kwargs["context"],
            session_token=kwargs["session_token"],
            account_active=kwargs["account_active"],
            activity=False,
        )

        check(
            type(identity["user_id"]) is int,
            "Actual bound admin session authorized",
        )

        check(
            identity["terminal_id"]
            == kwargs["context"]["terminal_id"],
            "Exact signed terminal identity",
        )

        if name != "admin.catalog":

            check(
                kwargs["user_id"] == 201,
                "Exact signed employee target",
            )

            check(
                kwargs["finger_slot"] == 2,
                "Exact signed fingerprint slot",
            )

        calls.append(name)

        return {"native_test_action": name}

    return invoke

# Insert native action checks immediately before
# the original fixture closes a valid admin session.
# AST inspection avoids guessing local variable names.

matches = []

for node in ast.walk(tree):

    if not isinstance(node, ast.Call):
        continue

    if any(
        isinstance(arg, ast.Constant)
        and arg.value == "admin.close"
        for arg in node.args
    ):

        matches.append(node)

check(
    bool(matches),
    "Existing signed ADMIN_CLOSE call located",
)

parents = {}

for node in ast.walk(tree):

    for child in ast.iter_child_nodes(node):

        parents[child] = node

selected = None

for call in matches:

    if len(call.args) < 2:
        continue

    action_indexes = [
        i for i, arg in enumerate(call.args)
        if isinstance(arg, ast.Constant)
        and arg.value == "admin.close"
    ]

    if len(action_indexes) != 1:
        continue

    payload_indexes = [
        i for i, arg in enumerate(call.args)
        if isinstance(arg, ast.Dict)
        and any(
            isinstance(key, ast.Constant)
            and key.value == "session_token"
            for key in arg.keys
        )
    ]

    if len(payload_indexes) != 1:
        continue

    statement = call

    while (
        statement in parents
        and not isinstance(statement, ast.stmt)
    ):

        statement = parents[statement]

    if not isinstance(statement, ast.stmt):
        continue

    selected = (
        call,
        statement,
        action_indexes[0],
        payload_indexes[0],
    )

    break

check(
    selected is not None,
    "Reusable signed close request contract",
)

call, statement, action_index, payload_index = selected

import copy

native_statements = []

for action in native_actions:

    native_call = copy.deepcopy(call)

    native_call.args[action_index] = ast.Constant(
        value=action
    )

    payload = copy.deepcopy(
        call.args[payload_index]
    )

    if action != "admin.catalog":

        payload.keys.extend([
            ast.Constant(value="user_id"),
            ast.Constant(value="finger_slot"),
        ])

        payload.values.extend([
            ast.Constant(value=201),
            ast.Constant(value=2),
        ])

    native_call.args[payload_index] = payload

    native_statements.append(
        ast.Expr(value=native_call)
    )

class InsertNativeTests(ast.NodeTransformer):

    def generic_visit(self, node):

        for field, value in ast.iter_fields(node):

            if isinstance(value, list):

                result = []

                for item in value:

                    if item is statement:

                        result.extend(
                            native_statements
                        )

                    if isinstance(item, ast.AST):

                        item = self.visit(item)

                    result.append(item)

                setattr(node, field, result)

            elif isinstance(value, ast.AST):

                setattr(
                    node,
                    field,
                    self.visit(value),
                )

        return node

tree = InsertNativeTests().visit(tree)

ast.fix_missing_locations(tree)

test_path = Path(sys.argv[4]) / (
    "native_ecdsa_fixture.py"
)

test_path.write_text(
    ast.unparse(tree),
    encoding="utf-8",
)

print("GENERATED TEST:", test_path)

from contextlib import ExitStack

with ExitStack() as stack:

    for action, handler_name in native_actions.items():

        stack.enter_context(
            patch.object(
                admin,
                handler_name,
                handler(action),
            )
        )

    old_argv = sys.argv[:]

    try:

        sys.argv = [
            str(previous_test),
            str(root),
        ]

        exec(
            compile(
                tree,
                str(test_path),
                "exec",
            ),
            {
                "__name__": "__main__",
                "__file__": str(previous_test),
                "WCCR_CANDIDATE": admin,
            },
        )

    finally:

        sys.argv = old_argv

check(
    calls == list(native_actions),
    "All four signed native actions reached",
)

for path, expected_hash in protected.items():

    check(
        sha(path) == expected_hash,
        "Production unchanged: " + path.name,
    )

check(
    sha(candidate) == expected,
    "HTTP candidate unchanged",
)

print("=" * 76)
check(
    set(admin.ACTIONS) <= set(safe_calls),
    "All seven actions reached transaction-safe service",
)

check(
    admin.GuardedTerminalSessionAuthorization
    is ActualGuard,
    "Actual transaction guard preserved",
)

print("TRANSACTION SAFE SERVICE: PASS")
print("REAL ECDSA NATIVE ACTIONS: PASS")
print("ACTUAL BOUND ADMIN SESSION: PASS")
print("NATIVE HANDLERS: CONTROLLED FIXTURES")
print("SIGNED TRANSACTION REGRESSION: PASS")
print("HTTP ROUTE ACTIVATION: PENDING")
print("RESULT: STEP 24.7E PASS")
print("=" * 76)