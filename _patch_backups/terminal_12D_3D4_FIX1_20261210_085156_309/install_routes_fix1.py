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

target = root / "mobile_api" / "enrollment_http_v27.py"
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

old_hash = (
    "F0AB869E5E725D4D1E37B0B2772D755D"
    "EA397A944F6712E782B0481E2D329FE4"
)

ok(
    sha(target)==old_hash,
    "Original ERP route module checkpoint"
)

expected = {
    "terminal_maintenance_http_v1.py":
        "0C3D75D75227136B2EB246FA644E9AA5BD45BDD11E83F52599430A15FCDF3AE8",

    "terminal_enrollment_http_v2.py":
        "1D131F97AD7F1F82F25F29F53F2350C02CD217EF54318401AD6815D84B6FE512",

    "terminal_session_authorization_v1.py":
        "C14BA5F126773EFB465DF8F34819BE0B9807CDB582D0CD6EDA5A16105C77B712",

    "terminal_session_runtime_guard_v1.py":
        "307F634C73A715315580D618B115F0CFF69C6F8DF437FC4DAD62C87B3CF14616",
}

for name,digest in expected.items():
    ok(
        sha(services/name)==digest,
        "Checkpoint: "+name
    )

from flask import Flask,Blueprint
from services import terminal_maintenance_http_v1 as maintenance

cls = maintenance.MaintenanceHttpService

print("MAINTENANCE_CONSTRUCTOR:",inspect.signature(cls))

original = target.read_text(encoding="utf-8-sig")
tree = ast.parse(original)

marker = "WCCR_TERMINAL_MAINTENANCE_ROUTES_V1"

ok(
    marker not in original,
    "Maintenance routes not previously installed"
)

protected = {
    path:sha(path)
    for directory in (
        services,
        root/"mobile_api",
        root/"inventory",
    )
    for path in directory.rglob("*.py")
    if path != target
}

def unique_function(name):

    nodes = [
        node
        for node in tree.body
        if isinstance(node,ast.FunctionDef)
        and node.name==name
    ]

    ok(
        len(nodes)==1,
        "Unique function: "+name
    )

    return nodes[0]

template = unique_function(
    "wccr_terminal_enrollment_get_v2"
)

factory = unique_function(
    "_wccr_terminal_enrollment_service_v2"
)

print()
print("ACTUAL ERP SERVICE FACTORY")
print(ast.get_source_segment(original,factory))

print()
print("ACTUAL MAINTENANCE SERVICE")
print(inspect.getsource(cls))

ok(
    len(template.decorator_list)==1,
    "Unique enrollment route decorator"
)

decorator = template.decorator_list[0]

ok(
    isinstance(decorator,ast.Call)
    and isinstance(decorator.func,ast.Attribute)
    and isinstance(decorator.func.value,ast.Name),
    "Existing Blueprint decorator verified"
)

blueprint_name = decorator.func.value.id

ok(
    len(decorator.args)==1
    and isinstance(decorator.args[0],ast.Constant)
    and decorator.args[0].value==
        "/api/mobile/v2/terminal/enrollment/get",
    "Existing terminal API path verified"
)

if decorator.func.attr=="route":

    methods = [
        item.value
        for item in decorator.keywords
        if item.arg=="methods"
    ]

    ok(
        len(methods)==1
        and list(ast.literal_eval(methods[0]))==["POST"],
        "Existing enrollment route POST-only"
    )

else:

    ok(
        decorator.func.attr=="post",
        "Existing Blueprint POST decorator"
    )

ok(
    not factory.args.args
    and not factory.args.posonlyargs
    and not factory.args.kwonlyargs
    and factory.args.vararg is None
    and factory.args.kwarg is None,
    "Existing factory requires no caller arguments"
)

actions = (
    "dispatch",
    "confirm",
    "reconcile",
)

method_names = {}

for action in actions:

    name = "maintenance_"+action+"_http"

    method = getattr(cls,name,None)

    ok(
        callable(method),
        "Actual service method: "+name
    )

    signature = inspect.signature(method)

    print(
        "METHOD:",
        name,
        signature
    )

    signature.bind(object())

    ok(
        True,
        "HTTP method requires no external arguments: "+action
    )

    method_names[action] = name

# Locate the real constructor in the existing
# enrollment factory and verify its argument contract.

returns = [
    node
    for node in ast.walk(factory)
    if isinstance(node,ast.Return)
]

ok(
    len(returns)==1
    and isinstance(returns[0].value,ast.Call),
    "Existing factory has a unique constructor return"
)

constructor = returns[0].value

ok(
    not any(
        isinstance(arg,ast.Starred)
        for arg in constructor.args
    )
    and all(
        item.arg is not None
        for item in constructor.keywords
    ),
    "Factory constructor arguments are explicit"
)

print(
    "EXISTING CONSTRUCTOR:",
    ast.unparse(constructor)
)

signature = inspect.signature(cls)

# Reuse the same ERP dependencies only when
# their names and constructor contracts agree.

from services import terminal_enrollment_http_v2 as enrollment

enrollment_classes = []

for name,value in vars(enrollment).items():

    if (
        inspect.isclass(value)
        and value.__module__==enrollment.__name__
        and callable(getattr(value,"get_http",None))
    ):

        enrollment_classes.append(value)

ok(
    len(enrollment_classes)==1,
    "Unique actual enrollment HTTP service class"
)

enrollment_signature = inspect.signature(
    enrollment_classes[0]
)

print(
    "ENROLLMENT_CONSTRUCTOR:",
    enrollment_signature
)

sentinel = object()

bound = enrollment_signature.bind(
    *([sentinel]*len(constructor.args)),
    **{
        item.arg:sentinel
        for item in constructor.keywords
    }
)

# Convert existing constructor expressions into
# named dependencies without inventing values.

positional_names = [
    name
    for name,parameter in
        enrollment_signature.parameters.items()
    if parameter.kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )
]

expressions = {
    name:copy.deepcopy(value)
    for name,value in zip(
        positional_names,
        constructor.args
    )
}

expressions.update({
    item.arg:copy.deepcopy(item.value)
    for item in constructor.keywords
})

new_keywords = []

for name,parameter in signature.parameters.items():

    ok(
        parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ),
        "Explicit maintenance constructor parameter: "+name
    )

    if name in expressions:

        new_keywords.append(
            ast.keyword(
                arg=name,
                value=expressions[name]
            )
        )

    elif parameter.default is inspect.Parameter.empty:

        raise AssertionError(
            "Missing verified ERP dependency: "+name
        )

signature.bind(
    **{
        item.arg:sentinel
        for item in new_keywords
    }
)

ok(
    True,
    "Maintenance constructor dependencies verified"
)

new_factory = copy.deepcopy(factory)

new_factory.name = (
    "_wccr_terminal_maintenance_service_v1"
)

new_factory.decorator_list = []

# Replace only the constructor return.
# Preserve all existing factory setup and guards.

new_returns = [
    node
    for node in ast.walk(new_factory)
    if isinstance(node,ast.Return)
]

new_returns[0].value = ast.Call(
    func=ast.Name(
        id="_WccrMaintenanceHttpServiceV1",
        ctx=ast.Load()
    ),
    args=[],
    keywords=new_keywords,
)

ast.fix_missing_locations(new_factory)

factory_source = ast.unparse(new_factory)

print()
print("GENERATED MAINTENANCE FACTORY")
print(factory_source)

generated = []

for action in actions:

    node = copy.deepcopy(template)

    node.name = (
        "wccr_terminal_maintenance_"+
        action+"_v1"
    )

    route = (
        "/api/mobile/v2/terminal/maintenance/"
        +action
    )

    node.decorator_list[0].args[0] = (
        ast.Constant(value=route)
    )

    node.body = [
        ast.Return(
            value=ast.Call(
                func=ast.Attribute(
                    value=ast.Call(
                        func=ast.Name(
                            id=new_factory.name,
                            ctx=ast.Load()
                        ),
                        args=[],
                        keywords=[]
                    ),
                    attr=method_names[action],
                    ctx=ast.Load()
                ),
                args=[],
                keywords=[]
            )
        )
    ]

    ast.fix_missing_locations(node)

    generated.append(ast.unparse(node))

    ok(
        True,
        "Generated service route: "+action
    )

# Isolated Flask test uses the exact generated
# route functions, with a test service factory.

app = Flask("wccr_maintenance_routes_fix1")
app.config["TESTING"] = True

bp = Blueprint(
    "wccr_maintenance_isolated",
    __name__
)

calls = []

class TestService:
    pass

def make_method(action):

    def method(self):

        calls.append(action)

        return {
            "action":action
        },200

    return method

for action in actions:

    setattr(
        TestService,
        method_names[action],
        make_method(action)
    )

namespace = {
    blueprint_name:bp,
    new_factory.name:TestService,
}

for source in generated:

    exec(
        compile(
            source,
            "<isolated-route>",
            "exec"
        ),
        namespace
    )

app.register_blueprint(bp)

client = app.test_client()

for action in actions:

    route = (
        "/api/mobile/v2/terminal/maintenance/"
        +action
    )

    response = client.post(route)

    ok(
        response.status_code==200
        and response.get_json()=={
            "action":action
        },
        "POST reaches correct service method: "+action
    )

    for method in (
        "GET",
        "PUT",
        "PATCH",
        "DELETE",
        "HEAD",
    ):

        ok(
            client.open(
                route,
                method=method
            ).status_code==405,
            method+" rejected: "+action
        )

ok(
    calls==list(actions),
    "Only POST invokes service methods"
)

addition = (
    "\n\n# "+marker+"\n"
    "from services.terminal_maintenance_http_v1 import "
    "MaintenanceHttpService as _WccrMaintenanceHttpServiceV1\n\n"
    +factory_source
    +"\n\n"
    +"\n\n".join(generated)
    +"\n"
)

candidate = original+addition

candidate_tree = ast.parse(candidate)

ok(
    candidate.removesuffix(addition)==original,
    "Original ERP source preserved"
)

for action in actions:

    route = (
        "/api/mobile/v2/terminal/maintenance/"
        +action
    )

    ok(
        candidate.count(route)==1,
        "Unique new route: "+action
    )

    duplicates = []

    for path in protected:

        if path==services/"terminal_maintenance_http_v1.py":
            continue

        if route in path.read_text(
            encoding="utf-8-sig"
        ):

            duplicates.append(str(path))

    ok(
        not duplicates,
        "No existing route conflict: "+action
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
    "All protected files unchanged"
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
    target.name+".wccr_routes_fix1_tmp"
)

ok(
    not temporary.exists(),
    "Atomic installation path available"
)

installed = False

try:

    shutil.copyfile(staged,temporary)

    ok(
        sha(temporary)==new_hash,
        "Staged route module verified"
    )

    os.replace(temporary,target)

    installed = True

    ok(
        sha(target)==new_hash,
        "Installed route module verified"
    )

    ast.parse(
        target.read_text(encoding="utf-8-sig")
    )

    ok(
        True,
        "Installed Python syntax verified"
    )

    ok(
        all(
            sha(path)==digest
            for path,digest in protected.items()
        ),
        "All protected files unchanged after installation"
    )

except BaseException:

    if installed:

        rollback = target.with_name(
            target.name+".wccr_rollback_tmp"
        )

        shutil.copyfile(backup,rollback)
        os.replace(rollback,target)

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
print("FINAL INSTALLATION RESULT")
print("TARGET:",target)
print("SHA256 BEFORE:",old_hash)
print("SHA256 AFTER:",new_hash)
print("BACKUP:",backup)
print("PROTECTED_FILES:",len(protected))
print("CORE_TESTS_PASS="+str(checks))
print("MAINTENANCE_SERVICE_FACTORY_INSTALLED=YES")
print("MAINTENANCE_ROUTES_INSTALLED=YES")
print("ISOLATED_FLASK_ROUTE_TEST=PASS")
print("POST_ONLY_TEST=PASS")
print("PRODUCTION_DATABASE_WRITES=0")
print("SCANNER_COMMANDS_SENT=0")
print("LIVE_HTTP_VERIFICATION=PENDING")
print("LIVE_DELETE_ENABLED=NO")