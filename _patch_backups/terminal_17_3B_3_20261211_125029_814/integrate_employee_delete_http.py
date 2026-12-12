import sys
import ast
import hashlib
import re
import os
from pathlib import Path

root = Path(sys.argv[1])
backup = Path(sys.argv[2])

sys.path.insert(0, str(root))
sys.dont_write_bytecode = True

target = root / "services/terminal_maintenance_http_v1.py"

expected_target = (
    "0C3D75D75227136B2EB246FA644E9AA5BD45BDD11E83F52599430A15FCDF3AE8"
)

protected = {
    "services/terminal_employee_delete_router_v1.py":
        "32A4835147D70C1696B59F7BE452BB6F5D0B212A674C0EF9CEDD8D12FE0BBEF3",
    "services/terminal_employee_delete_storage_v1.py":
        "7FAFDF722865E43668A83190DB1C9D84FF718C08DB0382D4C6FD4A666DA2E2CE",
    "services/terminal_employee_delete_persistence_v1.py":
        "B385E432434307F628EFCBDF3E569F2830C7E7C1D61C44B437F16C8B43AC9E9A",
    "services/terminal_employee_delete_dispatch_v1.py":
        "1A69019AD502FEB8C514C9B5C0D3B09BE9434E9911A88A73BAC5FF697CD7ABE5",
    "services/terminal_employee_delete_confirmation_v1.py":
        "3595FAF8AD08292E96D676B2AD6588D15300734F213832310613ED4E0D5106D0",
    "services/terminal_employee_delete_recovery_v1.py":
        "916CD8DC90B11F0FFB27E18BB0DCD895AE462C6DCF2898430E6FEDCEA295BB11",
    "services/terminal_employee_delete_attendance_v1.py":
        "55CE7F5E506C073E541FE2D0B3D5C2CD7160E38D7F86FBD80B13399C4D2C68EF",
    "services/terminal_maintenance_approval_v1.py":
        "B80449CFBFD50250096DC085BDDDCBE5A2863BFB9E1F68645BCFB47BA08E459F",
    "services/terminal_maintenance_recovery_v1.py":
        "3F7CD4845158585CCE14019DC2F0A4A4CD71B4D896609D3045BBE6A6FDA4AE06",
    "services/terminal_maintenance_payload_v1.py":
        "D5326D45B3D58BBD9746056014500250DF7BDA85E06A80C2A07B289E6FA3EE61",
    "services/terminal_maintenance_admin_v1.py":
        "64BA3D8EA66E2DCC9CEB84B1EDDB2FA376F9C9927CF1210A1C4040D860AA3248",
    "services/terminal_session_http_v1.py":
        "50C8264BC33100CF905FCDD3D033947E13345F649534ADA8CF5C04B6B1C98CE4",
    "mobile_api/enrollment_http_v27.py":
        "01FC46F6A970225CEBE852A8B30E4E6D40AE80184E9599ACD1B47832E6BE328A",
    "migrations/versions/wccrterminal14_employee_delete_storage.py":
        "8455D278C51240CFAB0D252B91C44AF3E0E36AFE5F53608F37665C402A42B530",
}

def sha_bytes(value):
    return hashlib.sha256(value).hexdigest().upper()

def sha(path):
    return sha_bytes(path.read_bytes())

def check(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

def dump(node):
    return ast.dump(node, include_attributes=False)

def atomic_write(path, data):
    temporary = path.with_name(
        path.name + ".wccr_173b3.tmp"
    )

    try:
        with temporary.open("xb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())

        os.replace(temporary, path)

    finally:
        if temporary.exists():
            temporary.unlink()

installed = False
original = None

print("=" * 80)
print("WCCR TERMINAL - STEP 17.3B.3")
print("MAINTENANCE HTTP INTEGRATION")
print("MODE: SOURCE PATCH + CONTRACT TEST")
print("PRODUCTION DATABASE MODIFIED: NO")
print("ERP RESTART: NO")
print("=" * 80)

try:
    check(
        target.is_file(),
        "Maintenance HTTP source exists"
    )

    check(
        sha(target) == expected_target,
        "Original HTTP checkpoint verified"
    )

    for relative, expected in protected.items():
        check(
            sha(root / relative) == expected,
            "Checkpoint: " + relative
        )

    original = target.read_bytes()

    bom = original.startswith(b"\xef\xbb\xbf")

    text = original.decode("utf-8-sig")

    newline = "\r\n" if "\r\n" in text else "\n"

    marker = "WCCR_EMPLOYEE_DELETE_HTTP_ROUTER_V1"

    check(
        marker not in text,
        "Patch not previously installed"
    )

    old_approval = newline.join((
        "from services.terminal_maintenance_approval_v1 import (",
        "    load,",
        "    dispatch,",
        "    complete,",
        "    match_context,",
        "    transaction,",
        ")",
    ))

    new_approval = newline.join((
        "from services.terminal_maintenance_approval_v1 import (",
        "    load,",
        "    match_context,",
        "    transaction,",
        ")",
    ))

    old_recovery = newline.join((
        "from services.terminal_maintenance_recovery_v1 import (",
        "    reconcile,",
        "    housekeeping,",
        ")",
    ))

    new_recovery = newline.join((
        "from services.terminal_maintenance_recovery_v1 import (",
        "    housekeeping,",
        ")",
        "",
        "# " + marker,
        "from services.terminal_employee_delete_router_v1 import (",
        "    dispatch,",
        "    complete,",
        "    reconcile,",
        ")",
    ))

    check(
        text.count(old_approval) == 1,
        "Unique original approval import block"
    )

    check(
        text.count(old_recovery) == 1,
        "Unique original recovery import block"
    )

    candidate = text.replace(
        old_approval,new_approval,1
    ).replace(
        old_recovery,new_recovery,1
    )

    restored = candidate.replace(
        new_recovery,old_recovery,1
    ).replace(
        new_approval,old_approval,1
    )

    check(
        restored == text,
        "Only two import blocks changed"
    )

    old_tree = ast.parse(text)
    new_tree = ast.parse(candidate)

    old_runtime = [
        dump(node)
        for node in old_tree.body
        if not isinstance(
            node,(ast.Import,ast.ImportFrom)
        )
    ]

    new_runtime = [
        dump(node)
        for node in new_tree.body
        if not isinstance(
            node,(ast.Import,ast.ImportFrom)
        )
    ]

    check(
        old_runtime == new_runtime,
        "Complete original HTTP runtime logic unchanged"
    )

    def imports(tree):
        result = {}

        for node in tree.body:

            if isinstance(node,ast.ImportFrom):

                for item in node.names:

                    name = item.asname or item.name

                    if name in result:
                        raise RuntimeError(
                            "Duplicate imported name: " + name
                        )

                    result[name] = (
                        node.module,item.name
                    )

        return result

    old_imports = imports(old_tree)
    new_imports = imports(new_tree)

    changed_imports = {
        name
        for name in set(old_imports) | set(new_imports)
        if old_imports.get(name)
        != new_imports.get(name)
    }

    check(
        changed_imports == {
            "dispatch","complete","reconcile"
        },
        "Exactly three maintenance handlers redirected"
    )

    for name in (
        "dispatch","complete","reconcile"
    ):

        check(
            new_imports[name] == (
                "services.terminal_employee_delete_router_v1",
                name
            ),
            "Router import: " + name
        )

    for name in (
        "load",
        "match_context",
        "transaction",
        "housekeeping",
        "authorization",
        "GuardedTerminalSessionAuthorization",
        "decode_signed",
        "canonical_bytes",
        "ACTIONS",
    ):

        check(
            old_imports[name] == new_imports[name],
            "Original security dependency preserved: " + name
        )

    compile(candidate,str(target),"exec")

    check(True,"Candidate Python syntax")

    # Import only the three installed routing handlers.
    # Do not initialize Flask or open production SQLite.

    from services import terminal_employee_delete_router_v1 as router

    from services import terminal_employee_delete_dispatch_v1 as employee_dispatch

    from services import terminal_employee_delete_confirmation_v1 as employee_confirmation

    from services import terminal_employee_delete_recovery_v1 as employee_recovery

    from services import terminal_maintenance_approval_v1 as technical_approval

    from services import terminal_maintenance_recovery_v1 as technical_recovery

    check(
        router.dispatch_employee_delete
        is employee_dispatch.dispatch_employee_delete,
        "Real employee dispatch dependency"
    )

    check(
        router.complete_employee_delete
        is employee_confirmation.complete_employee_delete,
        "Real employee confirmation dependency"
    )

    check(
        router.reconcile_employee_delete
        is employee_recovery.reconcile_employee_delete,
        "Real employee recovery dependency"
    )

    check(
        router.technical_dispatch
        is technical_approval.dispatch,
        "Original technical dispatch dependency"
    )

    check(
        router.technical_complete
        is technical_approval.complete,
        "Original technical confirmation dependency"
    )

    check(
        router.technical_reconcile
        is technical_recovery.reconcile,
        "Original technical recovery dependency"
    )

    import inspect

    for name, expected in (
        (
            "dispatch",
            (
                "db","approval_id","context",
                "physical_inventory","authorize"
            )
        ),
        (
            "complete",
            (
                "db","approval_id","context",
                "physical_inventory"
            )
        ),
        (
            "reconcile",
            (
                "db","approval_id","context",
                "physical_inventory"
            )
        ),
    ):

        signature = inspect.signature(
            getattr(router,name)
        )

        check(
            tuple(signature.parameters) == expected,
            "Compatible router signature: " + name
        )

        check(
            all(
                parameter.kind
                == inspect.Parameter.KEYWORD_ONLY
                for parameter in list(
                    signature.parameters.values()
                )[1:]
            ),
            "Keyword-only contract preserved: " + name
        )

    # Verify the unchanged HTTP operation invokes
    # the correct three handler contracts.

    classes = [
        node for node in new_tree.body
        if isinstance(node,ast.ClassDef)
        and node.name == "MaintenanceHttpService"
    ]

    check(
        len(classes) == 1,
        "Unique MaintenanceHttpService"
    )

    methods = [
        node for node in classes[0].body
        if isinstance(node,ast.FunctionDef)
        and node.name == "execute"
    ]

    check(
        len(methods) == 1,
        "Unique guarded HTTP execute method"
    )

    execute_method = methods[0]

    expected_keywords = {
        "dispatch": {
            "approval_id",
            "context",
            "physical_inventory",
            "authorize",
        },
        "complete": {
            "approval_id",
            "context",
            "physical_inventory",
        },
        "reconcile": {
            "approval_id",
            "context",
            "physical_inventory",
        },
    }

    for name, expected in expected_keywords.items():

        calls = [
            node
            for node in ast.walk(execute_method)
            if isinstance(node,ast.Call)
            and isinstance(node.func,ast.Name)
            and node.func.id == name
        ]

        check(
            len(calls) == 1,
            "Unique HTTP handler call: " + name
        )

        call = calls[0]

        check(
            len(call.args) == 1
            and isinstance(call.args[0],ast.Name)
            and call.args[0].id == "connection",
            "Original guarded transaction forwarded: " + name
        )

        check(
            {item.arg for item in call.keywords}
            == expected,
            "HTTP handler arguments compatible: " + name
        )

        if name == "reconcile":

            context_node = next(
                item.value
                for item in call.keywords
                if item.arg == "context"
            )

            check(
                isinstance(context_node,ast.Call)
                and isinstance(context_node.func,ast.Name)
                and context_node.func.id == "dict"
                and any(
                    item.arg == "issued_at"
                    for item in context_node.keywords
                ),
                "Signed reconciliation issued_at preserved"
            )

    payload = candidate.encode("utf-8")

    if bom:
        payload = b"\xef\xbb\xbf" + payload

    original_backup = backup / target.name

    original_backup.write_bytes(original)

    check(
        sha(original_backup) == expected_target,
        "Original HTTP backup verified"
    )

    staged = backup / (
        "candidate_" + target.name
    )

    staged.write_bytes(payload)

    check(
        staged.read_bytes() == payload,
        "Staged HTTP candidate verified"
    )

    for relative, expected in protected.items():
        check(
            sha(root / relative) == expected,
            "Protected source unchanged: " + relative
        )

    check(
        target.read_bytes() == original,
        "Production source unchanged before installation"
    )

    atomic_write(target,payload)

    installed = True

    check(
        target.read_bytes() == payload,
        "Installed HTTP source verified"
    )

    compile(
        target.read_bytes(),
        str(target),
        "exec"
    )

    check(
        True,
        "Installed HTTP syntax"
    )

    print("BACKUP:", original_backup)
    print("SHA256 BEFORE:", expected_target)
    print("SHA256 AFTER:", sha(target))
    print("HTTP SOURCE INTEGRATED: YES")
    print("PRODUCTION DATABASE MODIFIED: NO")
    print("PRODUCTION MIGRATION APPLIED: NO")
    print("ERP RESTART PERFORMED: NO")
    print("LIVE DISPATCH VERIFIED: NO")
    print("RESULT: PASS")

except BaseException as error:

    if installed and original is not None:

        atomic_write(target,original)

        if sha(target) != expected_target:
            print("CRITICAL: Rollback verification failed")
        else:
            print("ROLLBACK: Original HTTP source restored")

    print("FAIL:",repr(error))
    print("RESULT: FAIL")
    sys.exit(1)
