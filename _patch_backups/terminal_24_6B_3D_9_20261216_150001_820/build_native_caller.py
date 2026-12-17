import ast
import hashlib
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1])
stage = Path(sys.argv[2])
services = root / "services"

def check(condition, label):
    if not condition:
        raise RuntimeError(label)
    print("PASS:", label, flush=True)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()

protected = {
    "terminal_admin_employee_operations_v1.py":
        "93EAF05C62CE18BB3541A5B8767B3CC0047154C626FD9B95242BD6207992CAD8",
    "terminal_employee_delete_intent_v1.py":
        "A187563895EB0859AD16315F38B062D485136C0D0F5173B6C0CAA2BCD4420887",
    "terminal_admin_replacement_continuation_v1.py":
        "F2594B48DF69BD88CCF4F64048E0EF776285DD07391EF1FBEBB1D0D4CEB465F7",
    "terminal_employee_delete_router_v1.py":
        "C8C2E548185D9D1FD82A590543DCACB36E8486EE6A3A26EFCCA2C170E315BEB8",
    "terminal_employee_delete_dispatch_v1.py":
        "93E944C5EF9508D252B31DECE00323851346AD2DDFFAFD6AB1665866A93EB1E4",
    "terminal_employee_delete_scope_v1.py":
        "BB58217CCCDAED0E19DF9461770A441865EB7FE4773A6FFF91C2AA697382CE6A",
    "terminal_employee_maintenance_authorization_v1.py":
        "A42176C71252C32241B0364AE52AF98FE1897576407B395AC6F67084E86AF858",
    "terminal_admin_http_v1.py":
        "EE2D3D1120CADA2D84DA12C826FA754F245F42E59D11D36ACC9930E7C3F7158E",
}

for name, expected in protected.items():
    check(digest(services / name) == expected,
          "Checkpoint: " + name)

name = "terminal_admin_employee_operations_v1.py"
target = services / name

original_dir = stage / "original"
candidate_dir = stage / "candidate"

original_dir.mkdir()
candidate_dir.mkdir()

shutil.copy2(target, original_dir / name)

check(
    digest(original_dir / name) == protected[name],
    "Original backup verified",
)

source = target.read_text(encoding="utf-8-sig")
tree = ast.parse(source)

intent_source = (
    services / "terminal_employee_delete_intent_v1.py"
).read_text(encoding="utf-8-sig")

intent_tree = ast.parse(intent_source)

native_functions = [
    n for n in intent_tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "queue_native_delete"
]

check(
    len(native_functions) == 1,
    "Actual native queue function",
)

native_args = {
    a.arg for a in native_functions[0].args.kwonlyargs
}

check(
    native_args == {
        "actor_id",
        "terminal_id",
        "user_id",
        "finger_slot",
        "target_id",
        "binding_id",
        "operation",
        "account_active",
    },
    "Exact native queue contract",
)

lines = source.splitlines(keepends=True)

def offset(line, column):
    prefix = lines[line - 1].encode("utf-8")[:column]
    return (
        sum(len(x) for x in lines[:line - 1])
        + len(prefix.decode("utf-8"))
    )

def bounds(node):
    return (
        offset(node.lineno, node.col_offset),
        offset(node.end_lineno, node.end_col_offset),
    )

edits = []

operations = {
    "delete_fingerprint": "delete",
    "reregister_fingerprint": "reregister",
}

for function_name, operation in operations.items():

    functions = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == function_name
    ]

    check(len(functions) == 1,
          "Unique operation: " + function_name)

    fn = functions[0]

    auth = [
        n for n in ast.walk(fn)
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Name)
        and n.value.func.id == "require_delete_authorized"
    ]

    check(
        len(auth) == 1,
        "Unique legacy technical guard: " + function_name,
    )

    auth_call = auth[0].value

    check(
        [ast.unparse(a) for a in auth_call.args]
        == ["connection", "actor_id", "terminal_id"]
        and not auth_call.keywords,
        "Exact legacy guard contract",
    )

    start, end = bounds(auth[0])

    replacement = (
        "require(native_employee_authorization("
        "connection, "
        "authenticated_actor_id=actor_id, "
        "terminal_id=terminal_id, "
        "user_id=user_id, "
        "account_active=account_active, "
        f"replacement={operation == 'reregister'}"
        ")(actor_id, terminal_id, 'delete_one') is True)"
    )

    edits.append((start, end, replacement))

    calls = [
        n for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "queue_delete"
    ]

    check(
        len(calls) == 1,
        "Unique legacy queue: " + function_name,
    )

    call = calls[0]

    check(
        len(call.args) == 1
        and ast.unparse(call.args[0]) == "connection",
        "Original connection preserved",
    )

    keywords = {
        kw.arg: kw.value for kw in call.keywords
    }

    check(
        set(keywords) == {
            "actor_id",
            "terminal_id",
            "user_id",
            "finger_slot",
            "target_id",
            "binding_id",
            "reason",
        },
        "Exact legacy queue arguments",
    )

    new_call = (
        "queue_native_delete(connection, "
        + ", ".join(
            key + "=" + ast.unparse(keywords[key])
            for key in (
                "actor_id",
                "terminal_id",
                "user_id",
                "finger_slot",
                "target_id",
                "binding_id",
            )
        )
        + ", operation=" + repr(operation)
        + ", account_active=account_active)"
    )

    start, end = bounds(call)
    edits.append((start, end, new_call))

imports = [
    n for n in tree.body
    if isinstance(n, ast.ImportFrom)
    and n.module == "services.terminal_employee_delete_intent_v1"
    and any(a.name == "queue_delete" for a in n.names)
]

check(len(imports) == 1, "Unique legacy queue import")

old_import = imports[0]

check(
    {(a.name, a.asname) for a in old_import.names}
    == {
        ("queue_delete", None),
        ("require_authorized", "require_delete_authorized"),
    },
    "Exact legacy import contract",
)

start, end = bounds(old_import)

edits.append((
    start,
    end,
    "from services.terminal_employee_delete_intent_v1 "
    "import queue_native_delete\n"
    "from services.terminal_employee_maintenance_authorization_v1 "
    "import authorization as native_employee_authorization"
))

candidate = source

for start, end, replacement in sorted(
    edits, key=lambda x: x[0], reverse=True
):
    candidate = (
        candidate[:start]
        + replacement
        + candidate[end:]
    )

candidate_tree = ast.parse(candidate)
compile(candidate, name, "exec")

check(True, "Candidate Python syntax")

def functions(module):
    return {
        n.name: n
        for n in module.body
        if isinstance(n, ast.FunctionDef)
    }

before = functions(tree)
after = functions(candidate_tree)

check(
    set(before) == set(after),
    "Original function inventory preserved",
)

for function_name in before:
    if function_name not in operations:
        check(
            ast.dump(before[function_name])
            == ast.dump(after[function_name]),
            "Unchanged function: " + function_name,
        )

for function_name, operation in operations.items():

    fn = after[function_name]

    calls = [
        n for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
    ]

    check(
        not any(
            n.func.id in (
                "queue_delete",
                "require_delete_authorized",
            )
            for n in calls
        ),
        "No technical authorization in " + function_name,
    )

    queues = [
        n for n in calls
        if n.func.id == "queue_native_delete"
    ]

    check(
        len(queues) == 1,
        "Native queue connected: " + function_name,
    )

    kw = {
        n.arg: n.value
        for n in queues[0].keywords
    }

    check(
        ast.literal_eval(kw["operation"]) == operation,
        "Exact native operation: " + operation,
    )

    check(
        ast.unparse(kw["account_active"])
        == "account_active",
        "Account activity callback preserved",
    )

    check(
        sum(
            n.func.id == "native_employee_authorization"
            for n in calls
        ) == 1,
        "Delegated authorization connected",
    )

candidate_path = candidate_dir / name
candidate_path.write_bytes(candidate.encode("utf-8"))

print("=" * 76)
print("CANDIDATE:", candidate_path)
print("SHA256:", digest(candidate_path))
print("=" * 76)

for i, line in enumerate(candidate.splitlines(), 1):
    print(f"{i:06d}: {line}")

for name, expected in protected.items():
    check(
        digest(services / name) == expected,
        "Production unchanged: " + name,
    )

print("=" * 76)
print("NATIVE DELETE CANDIDATE: PASS")
print("NATIVE REREGISTER CANDIDATE: PASS")
print("OTHER FUNCTIONS PRESERVED: PASS")
print("CORE RUNTIME TEST: PENDING")
print("PRODUCTION INSTALLATION: PENDING")
print("RESULT: D9 CANDIDATE PREPARATION PASS")