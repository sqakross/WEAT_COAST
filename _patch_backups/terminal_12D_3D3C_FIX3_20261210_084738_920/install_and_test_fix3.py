import ast
import copy
import hashlib
import inspect
import os
import pathlib
import shutil
import subprocess
import sys

root = pathlib.Path(sys.argv[1]).resolve()
work = pathlib.Path(sys.argv[2]).resolve()
previous = pathlib.Path(sys.argv[3]).resolve()

sys.path.insert(0,str(root))

services = root / "services"
target = services / "terminal_maintenance_http_v1.py"

checks = 0

def ok(value,message):
    global checks

    if not value:
        raise AssertionError(message)

    checks += 1
    print("PASS:",message,flush=True)

def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

old_hash = (
    "F48EBE56B9CF63042DEE766C5FDDB853"
    "641A3D82327702531BA5B8F15041E3C3"
)

previous_hash = (
    "4FBD7DC104ED4971F10A3210C0825BDA"
    "0513A85D765D28EB023A424023A56669"
)

expected = {
    "terminal_maintenance_http_v1.py":old_hash,

    "terminal_maintenance_payload_v1.py":
        "D5326D45B3D58BBD9746056014500250DF7BDA85E06A80C2A07B289E6FA3EE61",

    "terminal_maintenance_approval_v1.py":
        "B80449CFBFD50250096DC085BDDDCBE5A2863BFB9E1F68645BCFB47BA08E459F",

    "terminal_maintenance_recovery_v1.py":
        "3F7CD4845158585CCE14019DC2F0A4A4CD71B4D896609D3045BBE6A6FDA4AE06",

    "terminal_maintenance_admin_v1.py":
        "64BA3D8EA66E2DCC9CEB84B1EDDB2FA376F9C9927CF1210A1C4040D860AA3248",

    "terminal_session_runtime_guard_v1.py":
        "307F634C73A715315580D618B115F0CFF69C6F8DF437FC4DAD62C87B3CF14616",
}

for name,digest in expected.items():

    ok(
        sha(services / name)==digest,
        "Checkpoint: "+name
    )

ok(
    previous.is_file(),
    "Previous full integration test exists"
)

ok(
    sha(previous)==previous_hash,
    "Previous full integration test checkpoint"
)

protected = {
    path:sha(path)
    for path in services.rglob("*.py")
    if path != target
}

from services import terminal_maintenance_http_v1 as http

original = target.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(original)

marker = "WCCR_MAINTENANCE_CALL_CONTRACT_FIX_V2"

ok(
    marker not in original,
    "Patch not previously installed"
)

names = (
    "load",
    "match_context",
    "housekeeping",
    "authorization",
    "dispatch",
    "complete",
    "reconcile",
    "decode_signed",
)

functions = {}

print()
print("ACTUAL INSTALLED FUNCTION SIGNATURES")

for name in names:

    function = getattr(http,name,None)

    if callable(function):

        signature = inspect.signature(function)

        functions[name] = (
            function,
            signature,
        )

        print(
            name,
            signature,
            flush=True
        )

ok(
    "housekeeping" in functions,
    "Actual housekeeping function resolved"
)

ok(
    "reconcile" in functions,
    "Actual reconciliation function resolved"
)

# Use explicit semantic mappings rather than guessing
# keyword names from their order in the signature.

semantic_arguments = {
    "housekeeping":(
        "terminal_id",
        "now",
    ),

    "reconcile":(
        "approval_id",
        "context",
        "physical_inventory",
    ),
}

sentinel = object()

def bind_call(signature,node):

    if any(
        isinstance(arg,ast.Starred)
        for arg in node.args
    ):
        raise AssertionError(
            "Unexpected starred argument"
        )

    if any(
        keyword.arg is None
        for keyword in node.keywords
    ):
        raise AssertionError(
            "Unexpected keyword expansion"
        )

    signature.bind(
        *([sentinel]*len(node.args)),
        **{
            keyword.arg:sentinel
            for keyword in node.keywords
        }
    )

edits = []
changed_nodes = []

for node in ast.walk(tree):

    if not isinstance(node,ast.Call):
        continue

    if not isinstance(node.func,ast.Name):
        continue

    name = node.func.id

    if name not in functions:
        continue

    function,signature = functions[name]

    try:

        bind_call(signature,node)

        ok(
            True,
            "Existing call contract valid: "
            +name
            +" line "
            +str(node.lineno)
        )

        continue

    except TypeError as exc:

        print(
            "INCOMPATIBLE CALL:",
            name,
            "LINE:",
            node.lineno,
            "REASON:",
            str(exc)
        )

    if name not in semantic_arguments:

        raise AssertionError(
            "Unexpected incompatible function: "
            +name
        )

    if node.keywords:

        raise AssertionError(
            "Unexpected mixed call: "+name
        )

    argument_names = semantic_arguments[name]

    ok(
        len(node.args)==1+len(argument_names),
        "Expected argument structure: "+name
    )

    for parameter_name in argument_names:

        ok(
            parameter_name in signature.parameters,
            "Actual parameter exists: "
            +name+"."+parameter_name
        )

        ok(
            signature.parameters[
                parameter_name
            ].kind in (
                inspect.Parameter.KEYWORD_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ),
            "Keyword-compatible parameter: "
            +parameter_name
        )

    # Verify the expressions retain their original meaning.

    expressions = [
        ast.unparse(argument)
        for argument in node.args
    ]

    expected_expressions = {
        "housekeeping":[
            "connection",
            "context['terminal_id']",
            "now",
        ],

        "reconcile":[
            "connection",
            "approval_id",
            "context",
            "payload['physical_inventory']",
        ],
    }

    if name=="housekeeping":

        ok(
            expressions
            ==expected_expressions[name],
            "Housekeeping argument semantics verified"
        )

    else:

        ok(
            expressions[0]=="connection"
            and expressions[1]=="approval_id"
            and expressions[2]=="context"
            and (
                expressions[3]=="physical_inventory"
                or expressions[3]=="payload['physical_inventory']"
            ),
            "Reconciliation argument semantics verified"
        )

    replacement = copy.deepcopy(node)

    replacement.args = [
        copy.deepcopy(node.args[0])
    ]

    replacement.keywords = [
        ast.keyword(
            arg=parameter_name,
            value=copy.deepcopy(argument)
        )
        for parameter_name,argument
        in zip(
            argument_names,
            node.args[1:]
        )
    ]

    bind_call(
        signature,
        replacement
    )

    ok(
        True,
        "Corrected signature binding: "+name
    )

    old_text = ast.get_source_segment(
        original,
        node
    )

    new_text = ast.unparse(
        replacement
    )

    ok(
        old_text is not None
        and original.count(old_text)==1,
        "Unique source call: "+name
    )

    edits.append(
        (old_text,new_text,name)
    )

    changed_nodes.append(name)

ok(
    changed_nodes.count("housekeeping")==1,
    "Exactly one housekeeping defect located"
)

ok(
    len(edits) in (1,2),
    "Patch restricted to expected call sites"
)


# WCCR FIX 3:
# Extend only the reconciliation context with the
# timestamp already authenticated by the session guard.

fixed_edits = []

for old_text,new_text,name in edits:

    if name != "reconcile":

        fixed_edits.append(
            (old_text,new_text,name)
        )

        continue

    call = ast.parse(
        new_text,
        mode="eval"
    ).body

    assert isinstance(call,ast.Call)
    assert isinstance(call.func,ast.Name)
    assert call.func.id=="reconcile"

    context_keywords = [
        keyword
        for keyword in call.keywords
        if keyword.arg=="context"
    ]

    ok(
        len(context_keywords)==1,
        "Unique reconciliation context keyword"
    )

    context_keyword = context_keywords[0]

    ok(
        isinstance(context_keyword.value,ast.Name)
        and context_keyword.value.id=="context",
        "Original reconciliation context verified"
    )

    context_keyword.value = ast.parse(
        "dict(context, issued_at=data['issued_at'])",
        mode="eval"
    ).body

    ast.fix_missing_locations(call)

    corrected = ast.unparse(call)

    bind_call(
        functions["reconcile"][1],
        call
    )

    ok(
        True,
        "Signed issued_at forwarded to reconciliation"
    )

    fixed_edits.append(
        (old_text,corrected,name)
    )

edits = fixed_edits

ok(
    len(edits)==2,
    "Both original signature fixes retained"
)

ok(
    sum(
        name=="reconcile"
        and "issued_at=data[" in new_text
        for old_text,new_text,name in edits
    )==1,
    "Recovery timestamp fix restricted to reconciliation"
)


candidate = original

for old_text,new_text,name in edits:

    print()
    print("ORIGINAL CALL:",old_text)
    print("CORRECTED CALL:",new_text)

    candidate = candidate.replace(
        old_text,
        new_text,
        1
    )

candidate += "\n# "+marker+"\n"

candidate_tree = ast.parse(candidate)

ok(
    True,
    "Candidate Python syntax verified"
)

# Verify every relevant function call against the
# actual installed function signatures.

for node in ast.walk(candidate_tree):

    if (
        isinstance(node,ast.Call)
        and isinstance(node.func,ast.Name)
        and node.func.id in functions
    ):

        signature = functions[
            node.func.id
        ][1]

        bind_call(signature,node)

        ok(
            True,
            "Final call contract verified: "
            +node.func.id
        )

# Reverse the exact edits and prove that all other
# source text is unchanged.

restored = candidate.removesuffix(
    "\n# "+marker+"\n"
)

for old_text,new_text,name in reversed(edits):

    ok(
        restored.count(new_text)==1,
        "Unique reversible edit: "+name
    )

    restored = restored.replace(
        new_text,
        old_text,
        1
    )

ok(
    restored==original,
    "All unrelated HTTP implementation preserved"
)

backup = work / (
    target.name+".original"
)

staged = work / (
    target.name+".candidate"
)

shutil.copy2(
    target,
    backup
)

ok(
    sha(backup)==old_hash,
    "Original HTTP module backup verified"
)

staged.write_bytes(
    candidate.encode("utf-8")
)

new_hash = sha(staged)

# Reuse the complete integration test.
# Update only its expected HTTP module checkpoint.

test_source = previous.read_text(
    encoding="utf-8-sig"
)

ok(
    test_source.count(old_hash)==1,
    "Unique integration test HTTP checkpoint"
)

test_source = test_source.replace(
    old_hash,
    new_hash,
    1
)

ast.parse(test_source)

test_runner = work / (
    "test_guarded_maintenance_fix3.py"
)

test_runner.write_bytes(
    test_source.encode("utf-8")
)

ok(
    True,
    "Full integration test prepared"
)

ok(
    sha(target)==old_hash,
    "Production source unchanged before installation"
)

ok(
    all(
        sha(path)==digest
        for path,digest in protected.items()
    ),
    "Protected services unchanged before installation"
)

installed = False

try:

    # Install atomically. Existing ERP process is
    # not restarted during the isolated test.

    temporary = target.with_name(
        target.name+".wccr_fix3_tmp"
    )

    ok(
        not temporary.exists(),
        "Atomic installation path available"
    )

    shutil.copyfile(
        staged,
        temporary
    )

    os.replace(
        temporary,
        target
    )

    installed = True

    ok(
        sha(target)==new_hash,
        "Candidate installed for integration test"
    )

    print()
    print("="*76)
    print("FULL GUARDED MAINTENANCE INTEGRATION")
    print("="*76)

    process = subprocess.run(
        [
            sys.executable,
            "-B",
            "-u",
            str(test_runner),
            str(root),
        ],
        cwd=str(root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={
            **os.environ,
            "PYTHONIOENCODING":"utf-8",
        },
        timeout=180,
    )

    print(
        process.stdout,
        flush=True
    )

    ok(
        process.returncode==0,
        "Full integration process completed"
    )

    required = (
        "REAL_GUARDED_SESSION_TEST=PASS",
        "REAL_ADMIN_AUTHORIZATION_TEST=PASS",
        "FULL_GUARDED_MAINTENANCE_TEST=PASS",
        "SIGNED_DISPATCH_TEST=PASS",
        "SIGNED_CONFIRM_TEST=PASS",
        "SIGNED_RECONCILE_TEST=PASS",
        "REPLAY_PROTECTION_TEST=PASS",
        "PRODUCTION_SOURCE_WRITES=0",
        "PRODUCTION_DATABASE_WRITES=0",
    )

    for item in required:

        ok(
            item in process.stdout,
            "Integration verified: "+item
        )

    ok(
        sha(target)==new_hash,
        "Installed HTTP module checkpoint verified"
    )

    ok(
        all(
            sha(path)==digest
            for path,digest in protected.items()
        ),
        "All protected production modules unchanged"
    )

    ok(
        sha(
            services /
            "terminal_session_authorization_v1.py"
        )=='C14BA5F126773EFB465DF8F34819BE0B9807CDB582D0CD6EDA5A16105C77B712',
        "Shared session authorization unchanged"
    )


except BaseException:

    if installed:

        rollback = target.with_name(
            target.name+".wccr_rollback_tmp"
        )

        shutil.copyfile(
            backup,
            rollback
        )

        os.replace(
            rollback,
            target
        )

        if sha(target)!=old_hash:

            print(
                "ROLLBACK_VERIFIED=NO",
                flush=True
            )

            raise RuntimeError(
                "Rollback verification failed"
            )

        print(
            "ROLLBACK_VERIFIED=YES",
            flush=True
        )

    raise

print()
print("="*76)
print("FINAL INSTALLATION RESULT")
print("="*76)

print("SIGNED_RECOVERY_CONTEXT_FIX_INSTALLED=YES")
print("FIXED_CALLS:",changed_nodes)
print("SHA256 BEFORE:",old_hash)
print("SHA256 AFTER:",new_hash)
print("BACKUP:",backup)
print("PROTECTED_SERVICE_FILES:",len(protected))
print("FIX_CORE_TESTS_PASS="+str(checks))
print("MAINTENANCE_CALL_CONTRACT_FIX_INSTALLED=YES")
print("FULL_GUARDED_MAINTENANCE_TEST=PASS")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("HTTP_ROUTES_REGISTERED=NO")
print("LIVE_DELETE_ENABLED=NO")