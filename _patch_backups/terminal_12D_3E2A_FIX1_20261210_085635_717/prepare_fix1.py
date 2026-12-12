import ast
import hashlib
import pathlib
import sys

root = pathlib.Path(sys.argv[1]).resolve()
previous = pathlib.Path(sys.argv[2]).resolve()
runner = pathlib.Path(sys.argv[3]).resolve()

def ok(value, message):

    if not value:
        raise AssertionError(message)

    print("PASS:", message, flush=True)

def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

ok(
    previous.is_file(),
    "Previous installer exists"
)

original_hash = sha(previous)

source = previous.read_text(
    encoding="utf-8-sig"
)

target = (
    root / "services" /
    "terminal_scanner_inventory_runtime_v1.py"
)

ok(
    not target.exists(),
    "Failed installer did not modify production"
)

start_marker = 'module_source = r"""'

end_marker = '\n"""\n\nast.parse(module_source)'

ok(
    source.count(start_marker) == 1,
    "Unique embedded module start"
)

ok(
    source.count(end_marker) == 1,
    "Unique embedded module end"
)

start = (
    source.index(start_marker)
    + len(start_marker)
)

end = source.index(
    end_marker,
    start
)

module_source = source[start:end] + "\n"

ok(
    end > start,
    "Complete embedded module extracted"
)

ok(
    'class ScannerInventoryRuntime:' in module_source,
    "Original runtime class retained"
)

ok(
    'def store_verified(' in module_source,
    "Original storage implementation retained"
)

ok(
    'def read_snapshot(' in module_source,
    "Original snapshot reader retained"
)

ok(
    'def require_fresh_snapshot(' in module_source,
    "Original freshness enforcement retained"
)

ok(
    'GuardedTerminalSessionAuthorization(' in module_source,
    "Original guarded authorization retained"
)

ast.parse(module_source)

ok(
    True,
    "Embedded runtime Python syntax verified"
)

# Replace the unsafe nested triple-quoted literal
# with a Python-generated escaped string literal.
# The actual runtime source remains identical.

old_block = (
    start_marker
    + source[start:end]
    + '\n"""'
)

new_block = (
    "module_source = "
    + repr(module_source)
)

ok(
    source.count(old_block) == 1,
    "Unique unsafe string literal located"
)

fixed = source.replace(
    old_block,
    new_block,
    1
)

tree = ast.parse(fixed)

compile(
    fixed,
    str(runner),
    "exec"
)

ok(
    True,
    "Complete fixed installer syntax verified"
)

assignments = [
    node
    for node in tree.body
    if isinstance(node, ast.Assign)
    and any(
        isinstance(item, ast.Name)
        and item.id == "module_source"
        for item in node.targets
    )
]

ok(
    len(assignments) == 1,
    "Unique fixed module assignment"
)

reconstructed = ast.literal_eval(
    assignments[0].value
)

ok(
    reconstructed == module_source,
    "Embedded runtime source preserved exactly"
)

ast.parse(reconstructed)

compile(
    reconstructed,
    str(target),
    "exec"
)

ok(
    True,
    "Reconstructed runtime compilation verified"
)

ok(
    fixed.replace(
        new_block,
        old_block,
        1
    ) == source,
    "All original installer tests preserved"
)

ok(
    sha(previous) == original_hash,
    "Previous installer unchanged"
)

runner.write_bytes(
    fixed.encode("utf-8")
)

ok(
    runner.is_file(),
    "Fixed installer prepared"
)

print("ORIGINAL_INSTALLER_SHA256:", original_hash)

print("FIXED_INSTALLER_SHA256:", sha(runner))

print(
    "EMBEDDED_RUNTIME_SHA256:",
    hashlib.sha256(
        module_source.encode("utf-8")
    ).hexdigest().upper()
)

print("STRING_DELIMITER_FIX=PASS")
print("ORIGINAL_RUNTIME_PRESERVED=YES")
print("ORIGINAL_CORE_TESTS_PRESERVED=YES")
print("FIX1_PREPARED=YES")