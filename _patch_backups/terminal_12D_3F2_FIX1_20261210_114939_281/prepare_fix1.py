import ast
import hashlib
import pathlib
import sys

root = pathlib.Path(sys.argv[1]).resolve()
previous = pathlib.Path(sys.argv[2]).resolve()
runner = pathlib.Path(sys.argv[3]).resolve()

def ok(value, label):

    if not value:
        raise AssertionError(label)

    print("PASS:", label, flush=True)

def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

ok(
    previous.is_file(),
    "Previous complete installer exists"
)

route = (
    root / "mobile_api" /
    "enrollment_http_v27.py"
)

management = (
    root / "services" /
    "terminal_scanner_management_v1.py"
)

http = (
    root / "services" /
    "terminal_scanner_management_http_v1.py"
)

ok(
    sha(route) ==
    "F9D400E0B44F74EA300DC8FE2A389BFBB7AC06BCBFE2942B046CB24D7EEFD8E0",
    "Original production route unchanged"
)

ok(
    sha(management) ==
    "1D5D3FC9119076E86C0C303FA16E295AFA5EF7780A9263EF3932B514EAA3627D",
    "Verified management backend unchanged"
)

ok(
    not http.exists(),
    "Failed attempt did not install HTTP module"
)

original_hash = sha(previous)

source = previous.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

# Locate the exact unnecessary test context processor.
# It returns an empty dictionary and has no runtime effect.

matches = []

for node in ast.walk(tree):

    if not isinstance(node, ast.FunctionDef):
        continue

    if node.name != "test_context":
        continue

    if len(node.decorator_list) != 1:
        continue

    decorator = node.decorator_list[0]

    if not (
        isinstance(decorator, ast.Attribute)
        and isinstance(decorator.value, ast.Name)
        and decorator.value.id == "app"
        and decorator.attr == "context_processor"
    ):
        continue

    if not (
        len(node.body) == 1
        and isinstance(node.body[0], ast.Return)
        and isinstance(node.body[0].value, ast.Dict)
        and not node.body[0].value.keys
    ):
        continue

    matches.append(node)

ok(
    len(matches) == 1,
    "Unique unnecessary Flask test context processor located"
)

node = matches[0]

lines = source.splitlines(
    keepends=True
)

start = node.decorator_list[0].lineno - 1
end = node.end_lineno

removed = "".join(
    lines[start:end]
)

print()
print("REMOVED TEST-ONLY BLOCK:")
print(removed)

fixed = "".join(
    lines[:start] + lines[end:]
)

fixed_tree = ast.parse(fixed)

compile(
    fixed,
    str(runner),
    "exec",
)

ok(
    True,
    "Fixed installer syntax verified"
)

# Prove the only AST modification is removal
# of the empty test context processor.

class RemoveEmptyProcessor(ast.NodeTransformer):

    def visit_FunctionDef(self, item):

        if item is node:
            return None

        return self.generic_visit(item)

expected_tree = RemoveEmptyProcessor().visit(tree)

ok(
    ast.dump(
        expected_tree,
        include_attributes=False,
    )
    ==
    ast.dump(
        fixed_tree,
        include_attributes=False,
    ),
    "All other installer logic preserved"
)

# Independently verify that production HTTP
# module source is byte-for-byte unchanged.

def module_source_value(parsed):

    values = []

    for item in parsed.body:

        if not isinstance(item, ast.Assign):
            continue

        if any(
            isinstance(target, ast.Name)
            and target.id == "module_source"
            for target in item.targets
        ):

            values.append(
                ast.literal_eval(item.value)
            )

    if len(values) != 1:
        raise AssertionError(
            "Unexpected module source contract"
        )

    return values[0]

original_module = module_source_value(
    ast.parse(source)
)

fixed_module = module_source_value(
    fixed_tree
)

ok(
    original_module == fixed_module,
    "Production HTTP, CSRF and UI source unchanged"
)

ok(
    sha(previous) == original_hash,
    "Previous installer preserved"
)

runner.write_bytes(
    fixed.encode("utf-8")
)

ok(
    runner.read_text(
        encoding="utf-8"
    ) == fixed,
    "Fixed standalone installer verified"
)

print("ORIGINAL_INSTALLER_SHA256:", original_hash)
print("FIXED_INSTALLER_SHA256:", sha(runner))

print("FLASK_TEST_LIFECYCLE_FIX=PASS")
print("PRODUCTION_HTTP_SOURCE_UNCHANGED=YES")
print("ORIGINAL_INSTALLATION_GUARDS_PRESERVED=YES")
print("PREFLIGHT_PRODUCTION_WRITES=0")
print("FIXED_INSTALLER_READY=YES")