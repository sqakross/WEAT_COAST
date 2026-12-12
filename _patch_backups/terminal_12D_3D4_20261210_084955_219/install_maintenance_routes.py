import ast
import copy
import hashlib
import inspect
import os
import pathlib
import shutil
import sys

root = pathlib.Path(sys.argv[1]).resolve()
work = pathlib.Path(sys.argv[2]).resolve()

sys.path.insert(0,str(root))

services = root / "services"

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

expected = {

    "terminal_maintenance_http_v1.py":
        "0C3D75D75227136B2EB246FA644E9AA5BD45BDD11E83F52599430A15FCDF3AE8",

    "terminal_maintenance_payload_v1.py":
        "D5326D45B3D58BBD9746056014500250DF7BDA85E06A80C2A07B289E6FA3EE61",

    "terminal_maintenance_admin_v1.py":
        "64BA3D8EA66E2DCC9CEB84B1EDDB2FA376F9C9927CF1210A1C4040D860AA3248",

    "terminal_session_authorization_v1.py":
        "C14BA5F126773EFB465DF8F34819BE0B9807CDB582D0CD6EDA5A16105C77B712",

    "terminal_session_runtime_guard_v1.py":
        "307F634C73A715315580D618B115F0CFF69C6F8DF437FC4DAD62C87B3CF14616",

    "terminal_enrollment_http_v2.py":
        "1D131F97AD7F1F82F25F29F53F2350C02CD217EF54318401AD6815D84B6FE512",
}

for name,digest in expected.items():

    ok(
        sha(services/name)==digest,
        "Checkpoint: "+name
    )

from flask import Flask, Blueprint
from services import terminal_maintenance_http_v1 as maintenance

actions = (
    "dispatch",
    "confirm",
    "reconcile",
)

marker = "WCCR_TERMINAL_MAINTENANCE_ROUTES_V1"

route_paths = {
    action:
        "/api/mobile/v2/terminal/maintenance/"+action
    for action in actions
}

# Discover the actual existing ERP route registration.
# Do not import or start the production Flask application.

files = []

for directory in (
    root/"mobile_api",
    root/"inventory",
    root/"services",
):

    if directory.is_dir():

        files.extend(
            directory.rglob("*.py")
        )

files = sorted(set(files))

sources = {}
candidates = []

for path in files:

    source = path.read_text(
        encoding="utf-8-sig"
    )

    sources[path] = source

    if "enrollment" not in source.lower():
        continue

    try:
        tree = ast.parse(source)

    except SyntaxError:
        continue

    for node in ast.walk(tree):

        if not isinstance(node,ast.FunctionDef):
            continue

        for decorator in node.decorator_list:

            if not isinstance(decorator,ast.Call):
                continue

            if not isinstance(decorator.func,ast.Attribute):
                continue

            if decorator.func.attr not in (
                "route",
                "post",
            ):
                continue

            if not decorator.args:
                continue

            path_node = decorator.args[0]

            if not isinstance(path_node,ast.Constant):
                continue

            route = path_node.value

            if not isinstance(route,str):
                continue

            if route.endswith(
                "/terminal/enrollment/get"
            ):

                candidates.append(
                    (
                        path,
                        tree,
                        node,
                        decorator,
                        route,
                    )
                )

print()
print("ENROLLMENT ROUTE CANDIDATES:")

for path,tree,node,decorator,route in candidates:

    print(
        path.relative_to(root),
        node.name,
        route
    )

ok(
    len(candidates)==1,
    "Unique existing enrollment GET route"
)

target,tree,template,decorator,old_route = (
    candidates[0]
)

original = sources[target]

old_hash = sha(target)

print("ROUTE MODULE:",target)
print("ORIGINAL SHA256:",old_hash)
print("ROUTE TEMPLATE:")
print(ast.get_source_segment(original,template))

ok(
    marker not in original,
    "Maintenance routes not previously installed"
)

for action in actions:

    route = route_paths[action]

    for path,source in sources.items():

        if path == services/"terminal_maintenance_http_v1.py":
            continue

        ok(
            route not in source,
            "No duplicate route: "+
            action+" in "+str(path.relative_to(root))
        )

protected = {
    path:sha(path)
    for path in files
    if path != target
}

# Resolve the actual maintenance handler exports.

handlers = {}

for action in actions:

    name = "maintenance_"+action+"_http"

    handler = getattr(
        maintenance,
        name,
        None
    )

    ok(
        callable(handler),
        "Actual handler available: "+name
    )

    handlers[action] = handler

    print(
        "HANDLER:",
        name,
        inspect.signature(handler)
    )

# Accept only a simple existing route adapter:
# one POST route and one returned HTTP handler call.
# Stop rather than guess if the ERP adapter differs.

ok(
    len(template.decorator_list)==1,
    "Existing route has a single decorator"
)

ok(
    not template.args.args
    and not template.args.posonlyargs
    and not template.args.kwonlyargs
    and template.args.vararg is None
    and template.args.kwarg is None,
    "Existing route takes no URL arguments"
)

body = list(template.body)

if (
    body
    and isinstance(body[0],ast.Expr)
    and isinstance(body[0].value,ast.Constant)
    and isinstance(body[0].value.value,str)
):

    body = body[1:]

ok(
    len(body)==1
    and isinstance(body[0],ast.Return)
    and isinstance(body[0].value,ast.Call),
    "Existing route is a direct HTTP adapter"
)

original_call = body[0].value

ok(
    not any(
        isinstance(arg,ast.Starred)
        for arg in original_call.args
    ),
    "No ambiguous positional argument expansion"
)

ok(
    all(
        keyword.arg is not None
        for keyword in original_call.keywords
    ),
    "No ambiguous keyword argument expansion"
)

blueprint_expression = decorator.func.value

ok(
    isinstance(blueprint_expression,ast.Name),
    "Existing Blueprint identity verified"
)

blueprint_name = blueprint_expression.id

if decorator.func.attr=="route":

    methods = [
        keyword.value
        for keyword in decorator.keywords
        if keyword.arg=="methods"
    ]

    ok(
        len(methods)==1,
        "Existing route declares HTTP methods"
    )

    ok(
        ast.literal_eval(methods[0])==["POST"]
        or ast.literal_eval(methods[0])==("POST",),
        "Existing enrollment route is POST-only"
    )

else:

    ok(
        decorator.func.attr=="post",
        "Existing route uses Blueprint POST"
    )

ok(
    len(decorator.args)==1,
    "Existing route has one path argument"
)

ok(
    all(
        keyword.arg=="methods"
        for keyword in decorator.keywords
    ),
    "No unsupported route decorator options"
)

prefix = old_route.removesuffix(
    "/enrollment/get"
)

ok(
    prefix.endswith("/terminal"),
    "Existing terminal API prefix verified"
)

generated = []
new_names = []

for action in actions:

    handler = handlers[action]

    signature = inspect.signature(handler)

    # Reuse the existing request/connection arguments
    # only if they bind to the actual handler signature.

    sentinel = object()

    signature.bind(
        *(
            [sentinel] *
            len(original_call.args)
        ),
        **{
            keyword.arg:sentinel
            for keyword in original_call.keywords
        }
    )

    ok(
        True,
        "HTTP adapter signature compatible: "+action
    )

    node = copy.deepcopy(template)

    node.name = (
        "wccr_terminal_maintenance_"+
        action+"_v1"
    )

    new_names.append(node.name)

    node.decorator_list[0].args[0] = (
        ast.Constant(
            value=prefix+"/maintenance/"+action
        )
    )

    call = copy.deepcopy(original_call)

    call.func = ast.Name(
        id="_wccr_maintenance_"+action+"_http",
        ctx=ast.Load()
    )

    node.body = [
        ast.Return(value=call)
    ]

    ast.fix_missing_locations(node)

    generated.append(
        ast.unparse(node)
    )

    ok(
        True,
        "Generated POST route: "+action
    )

imports = [
    "from services.terminal_maintenance_http_v1 import ("
]

for action in actions:

    imports.append(
        "    maintenance_"+action+"_http"
        +" as _wccr_maintenance_"+action+"_http,"
    )

imports.append(")")

addition = (
    "\n\n# "+marker+"\n"
    +"\n".join(imports)
    +"\n\n"
    +"\n\n".join(generated)
    +"\n"
)

candidate = original + addition

candidate_tree = ast.parse(candidate)

ok(
    True,
    "Complete candidate Python syntax"
)

ok(
    candidate.removesuffix(addition)==original,
    "Every original route and source line preserved"
)

for name in new_names:

    ok(
        sum(
            isinstance(node,ast.FunctionDef)
            and node.name==name
            for node in ast.walk(candidate_tree)
        )==1,
        "Unique route function: "+name
    )

# Test the exact generated decorators in a separate
# Flask app without importing production ERP.

test_app = Flask(
    "wccr_maintenance_routes_isolated"
)

test_app.config["TESTING"] = True

test_bp = Blueprint(
    "wccr_isolated_terminal",
    __name__
)

test_namespace = {
    blueprint_name:test_bp,
}

# Test only routing and method restrictions here.
# Actual cryptographic runtime was verified in FIX 3.

calls = []

for action in actions:

    def make_handler(current_action):

        def handler():

            calls.append(current_action)

            return {
                "test_action":current_action
            },200

        return handler

    test_namespace[
        "_wccr_maintenance_"+action+"_http"
    ] = make_handler(action)

for action,source in zip(actions,generated):

    route_tree = ast.parse(source)

    route_function = route_tree.body[0]

    # Preserve the actual generated decorator.
    # Replace only the body for the isolated route test.

    route_function.body = [
        ast.Return(
            value=ast.Call(
                func=ast.Name(
                    id="_wccr_maintenance_"+action+"_http",
                    ctx=ast.Load()
                ),
                args=[],
                keywords=[]
            )
        )
    ]

    ast.fix_missing_locations(route_tree)

    exec(
        compile(
            route_tree,
            "<isolated-maintenance-route>",
            "exec"
        ),
        test_namespace
    )

test_app.register_blueprint(test_bp)

client = test_app.test_client()

for action in actions:

    route = prefix+"/maintenance/"+action

    response = client.post(route)

    ok(
        response.status_code==200,
        "POST route registered: "+action
    )

    ok(
        response.get_json()=={
            "test_action":action
        },
        "Correct handler selected: "+action
    )

    for method in (
        "GET",
        "PUT",
        "PATCH",
        "DELETE",
        "HEAD",
    ):

        response = client.open(
            route,
            method=method
        )

        ok(
            response.status_code==405,
            method+" rejected: "+action
        )

ok(
    calls==list(actions),
    "Only POST invoked maintenance handlers"
)

ok(
    sha(target)==old_hash,
    "Production route source unchanged during tests"
)

ok(
    all(
        sha(path)==digest
        for path,digest in protected.items()
    ),
    "Protected modules unchanged"
)

backup = work/(target.name+".original")
staged = work/(target.name+".candidate")

shutil.copy2(target,backup)

ok(
    sha(backup)==old_hash,
    "Original route module backup verified"
)

staged.write_bytes(
    candidate.encode("utf-8")
)

new_hash = sha(staged)

temporary = target.with_name(
    target.name+".wccr_maintenance_routes_tmp"
)

ok(
    not temporary.exists(),
    "Atomic installation path available"
)

installed = False

try:

    shutil.copyfile(
        staged,
        temporary
    )

    ok(
        sha(temporary)==new_hash,
        "Staged installation verified"
    )

    os.replace(
        temporary,
        target
    )

    installed = True

    ok(
        sha(target)==new_hash,
        "Installed route module verified"
    )

    ast.parse(
        target.read_text(
            encoding="utf-8-sig"
        )
    )

    ok(
        True,
        "Installed route module syntax"
    )

    ok(
        all(
            sha(path)==digest
            for path,digest in protected.items()
        ),
        "All protected modules unchanged after installation"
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
            raise RuntimeError(
                "Rollback verification failed"
            )

        print("ROLLBACK_VERIFIED=YES")

    raise

finally:

    if temporary.exists():
        temporary.unlink()

print()
print("="*76)
print("FINAL ROUTE INSTALLATION")
print("="*76)

for action in actions:

    print(
        "POST",
        prefix+"/maintenance/"+action
    )

print("TARGET:",target)
print("SHA256 BEFORE:",old_hash)
print("SHA256 AFTER:",new_hash)
print("BACKUP:",backup)
print("PROTECTED_FILES:",len(protected))
print("CORE_TESTS_PASS="+str(checks))
print("MAINTENANCE_ROUTES_INSTALLED=YES")
print("ISOLATED_FLASK_ROUTE_TEST=PASS")
print("POST_ONLY_TEST=PASS")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("LIVE_HTTP_VERIFICATION=PENDING")
print("LIVE_DELETE_ENABLED=NO")