import ast
import hashlib
import pathlib
import sys

root = pathlib.Path(sys.argv[1]).resolve()
previous = pathlib.Path(sys.argv[2]).resolve()
previous_test = pathlib.Path(sys.argv[3]).resolve()
runner = pathlib.Path(sys.argv[4]).resolve()

services = root / "services"

def ok(value,message):

    if not value:
        raise AssertionError(message)

    print("PASS:",message,flush=True)

def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

ok(
    previous.is_file(),
    "Previous FIX 2 builder exists"
)

ok(
    previous_test.is_file(),
    "Previous full integration test exists"
)

ok(
    sha(previous_test)==
    "4FBD7DC104ED4971F10A3210C0825BDA0513A85D765D28EB023A424023A56669",
    "Full integration test checkpoint verified"
)

http_path = services / "terminal_maintenance_http_v1.py"

ok(
    sha(http_path)==
    "F48EBE56B9CF63042DEE766C5FDDB853641A3D82327702531BA5B8F15041E3C3",
    "Previous rollback verified against original production hash"
)

auth_path = services / (
    "terminal_session_authorization_v1.py"
)

auth_source = auth_path.read_text(
    encoding="utf-8-sig"
)

auth_tree = ast.parse(auth_source)

contexts = []

for node in ast.walk(auth_tree):

    if not isinstance(node,ast.Assign):
        continue

    if not any(
        isinstance(target,ast.Name)
        and target.id=="context"
        for target in node.targets
    ):
        continue

    if not isinstance(node.value,ast.Dict):
        continue

    keys = {
        key.value
        for key in node.value.keys
        if isinstance(key,ast.Constant)
        and isinstance(key.value,str)
    }

    if {
        "terminal_id",
        "session_id",
        "request_id",
        "accepted_at",
        "action",
    }.issubset(keys):

        contexts.append(
            (node,keys)
        )

ok(
    len(contexts)==1,
    "Unique authorized operation context located"
)

context_node,context_keys = contexts[0]

print(
    "AUTHORIZATION_CONTEXT_FIELDS:",
    sorted(context_keys)
)

ok(
    "issued_at" not in context_keys,
    "Missing signed issued_at confirmed"
)

auth_hash = sha(auth_path)

print(
    "PROTECTED_AUTHORIZATION_SHA256:",
    auth_hash
)

http_source = http_path.read_text(
    encoding="utf-8-sig"
)

http_tree = ast.parse(http_source)

operations = [
    node
    for node in ast.walk(http_tree)
    if isinstance(node,ast.FunctionDef)
    and node.name=="operation"
]

ok(
    len(operations)==1,
    "Unique guarded maintenance operation located"
)

operation = operations[0]

ok(
    [arg.arg for arg in operation.args.args]
    ==[
        "connection",
        "context",
        "signed_payload",
    ],
    "Guarded operation argument contract verified"
)

reconcile_calls = [
    node
    for node in ast.walk(operation)
    if isinstance(node,ast.Call)
    and isinstance(node.func,ast.Name)
    and node.func.id=="reconcile"
]

ok(
    len(reconcile_calls)==1,
    "Unique reconciliation call located"
)

guard_calls = []

for node in ast.walk(http_tree):

    if not isinstance(node,ast.Call):
        continue

    if not isinstance(node.func,ast.Attribute):
        continue

    if node.func.attr!="execute":
        continue

    constructor = node.func.value

    if not isinstance(constructor,ast.Call):
        continue

    if not isinstance(constructor.func,ast.Name):
        continue

    if constructor.func.id != (
        "GuardedTerminalSessionAuthorization"
    ):
        continue

    guard_calls.append(node)

ok(
    len(guard_calls)==1,
    "Actual guarded session authorization call located"
)

guard = guard_calls[0]

ok(
    any(
        keyword.arg is None
        and isinstance(keyword.value,ast.Name)
        and keyword.value.id=="data"
        for keyword in guard.keywords
    ),
    "Request data passed into real session authorization"
)

ok(
    any(
        keyword.arg=="operation"
        and isinstance(keyword.value,ast.Name)
        and keyword.value.id=="operation"
        for keyword in guard.keywords
    ),
    "Recovery callback executed inside authorized transaction"
)

# Verify that issued_at is included in the actual
# cryptographically authenticated action message.

message_functions = [
    node
    for node in ast.walk(auth_tree)
    if isinstance(node,ast.FunctionDef)
    and node.name=="action_message"
]

ok(
    len(message_functions)==1,
    "Actual signed action message located"
)

message_function = message_functions[0]

ok(
    any(
        isinstance(node,ast.Name)
        and node.id=="issued_at"
        and isinstance(node.ctx,ast.Load)
        for node in ast.walk(message_function)
    ),
    "Signed action message includes issued_at"
)

# Verify the actual authorization implementation
# forwards issued_at into action_message.

signed_calls = [
    node
    for node in ast.walk(auth_tree)
    if isinstance(node,ast.Call)
    and isinstance(node.func,ast.Name)
    and node.func.id=="action_message"
]

ok(
    any(
        any(
            keyword.arg=="issued_at"
            and isinstance(keyword.value,ast.Name)
            and keyword.value.id=="issued_at"
            for keyword in node.keywords
        )
        for node in signed_calls
    ),
    "Authorization signs and verifies request issued_at"
)

# Reuse the verified FIX 2 builder.
# Preserve both already proven keyword-call fixes.

source = previous.read_text(
    encoding="utf-8-sig"
)

ast.parse(source)

ok(
    True,
    "Previous FIX 2 builder syntax verified"
)

anchor = "candidate = original"

ok(
    source.count(anchor)==1,
    "Unique candidate preparation location"
)

addition = '''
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

'''

source = source.replace(
    anchor,
    addition+"\n"+anchor,
    1
)

source = source.replace(
    "WCCR_MAINTENANCE_CALL_CONTRACT_FIX_V1",
    "WCCR_MAINTENANCE_CALL_CONTRACT_FIX_V2"
)

source = source.replace(
    "test_guarded_maintenance_fix2.py",
    "test_guarded_maintenance_fix3.py"
)

source = source.replace(
    ".wccr_fix2_tmp",
    ".wccr_fix3_tmp"
)

# Add explicit verification that the shared
# authorization implementation remains unchanged.

final_anchor = 'print("FIXED_CALLS:",changed_nodes)'

ok(
    source.count(final_anchor)==1,
    "Unique final verification location"
)

final_check = '''
ok(
    sha(
        services /
        "terminal_session_authorization_v1.py"
    )==AUTH_HASH_PLACEHOLDER,
    "Shared session authorization unchanged"
)

print("SIGNED_RECOVERY_CONTEXT_FIX_INSTALLED=YES")
'''

final_check = final_check.replace(
    "AUTH_HASH_PLACEHOLDER",
    repr(auth_hash)
)

# Place the authorization hash verification inside
# the existing rollback-protected installation block.

protected_anchor = '''        "All protected production modules unchanged"
    )'''

ok(
    source.count(protected_anchor)==1,
    "Unique rollback-protected verification location"
)

protected_check = '''

    ok(
        sha(
            services /
            "terminal_session_authorization_v1.py"
        )==AUTH_HASH_PLACEHOLDER,
        "Shared session authorization unchanged"
    )
'''

protected_check = protected_check.replace(
    "AUTH_HASH_PLACEHOLDER",
    repr(auth_hash)
)

source = source.replace(
    protected_anchor,
    protected_anchor+protected_check,
    1
)

source = source.replace(
    final_anchor,
    'print("SIGNED_RECOVERY_CONTEXT_FIX_INSTALLED=YES")\n'
    +final_anchor,
    1
)

ast.parse(source)

runner.write_bytes(
    source.encode("utf-8")
)

ok(
    True,
    "Complete FIX 3 installer syntax verified"
)

print(
    "FIX3_INSTALLER_SHA256:",
    sha(runner)
)

print("FIX3_PREPARED=YES")