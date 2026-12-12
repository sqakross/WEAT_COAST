import ast
import pathlib
import re
import sys

previous = pathlib.Path(sys.argv[1])
output = pathlib.Path(sys.argv[2])
root = pathlib.Path(sys.argv[3])

def require(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

source = previous.read_bytes().decode("utf-8-sig")

users = (
    root / "templates" / "users.html"
).read_bytes().decode("utf-8-sig")

fingerprints = (
    root / "mobile_api" / "enrollment_http_v27.py"
).read_bytes().decode("utf-8-sig")

marker = "WCCR_USER_FINGERPRINT_INTEGRATION_V1"

require(
    marker not in users and marker not in fingerprints,
    "Previous installation did not modify production files"
)

require(
    marker in source,
    "Previous installer verified"
)

# Use the exact original bytes, including Windows CRLF.

pattern = (
    r'<a\b[^>]*?'
    r'href\s*=\s*["\']'
    r'\{\{\s*url_for\(\s*'
    r'["\']inventory\.user_access["\']'
    r'\s*,\s*user_id\s*=\s*u\.id\s*'
    r'\)\s*\}\}'
    r'["\'][^>]*>'
    r'[\s\S]*?</a>'
)

matches = list(re.finditer(pattern, users))

require(
    len(matches) == 1,
    "Unique employee Access action"
)

access = matches[0].group(0)

require(
    users.count(access) == 1,
    "Exact raw HTML anchor verified"
)

tree = ast.parse(source)

anchors = [
    node.value
    for node in ast.walk(tree)
    if isinstance(node, ast.Assign)
    and isinstance(node.value, ast.Constant)
    and isinstance(node.value.value, str)
    and any(
        isinstance(target, ast.Name)
        and target.id == "anchor"
        for target in node.targets
    )
]

require(
    len(anchors) == 1,
    "Unique installer anchor"
)

node = anchors[0]

old_anchor = node.value

def normalize(value):
    return value.replace("\r\n", "\n").replace("\r", "\n")

require(
    normalize(old_anchor) == normalize(access),
    "Previous anchor matches after newline normalization"
)

print("OLD ANCHOR CRLF:", old_anchor.count("\r\n"))
print("ACTUAL ANCHOR CRLF:", access.count("\r\n"))

data = source.encode("utf-8")
lines = data.splitlines(keepends=True)

start = (
    sum(map(len, lines[:node.lineno - 1]))
    + node.col_offset
)

end = (
    sum(map(len, lines[:node.end_lineno - 1]))
    + node.end_col_offset
)

fixed = (
    data[:start]
    + repr(access).encode("utf-8")
    + data[end:]
).decode("utf-8")

# Make subsequent exact replacements newline-aware.
# Existing uniqueness requirements remain mandatory.

tree = ast.parse(fixed)

helpers = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name == "replace_one"
]

require(
    len(helpers) == 1,
    "Unique replacement helper"
)

helper = helpers[0]

new_helper = '''def replace_one(source, old, new, label):

    if source.count(old) == 1:
        return source.replace(old, new, 1)

    old_lf = old.replace("\\r\\n", "\\n").replace("\\r", "\\n")
    new_lf = new.replace("\\r\\n", "\\n").replace("\\r", "\\n")

    pattern = r"\\r?\\n".join(
        re.escape(line)
        for line in old_lf.split("\\n")
    )

    matches = list(re.finditer(pattern, source))

    require(
        len(matches) == 1,
        label + " - newline-aware anchor"
    )

    match = matches[0]

    replacement = (
        new_lf.replace("\\n", "\\r\\n")
        if "\\r\\n" in match.group(0)
        else new_lf
    )

    return (
        source[:match.start()]
        + replacement
        + source[match.end():]
    )'''

data = fixed.encode("utf-8")
lines = data.splitlines(keepends=True)

start = (
    sum(map(len, lines[:helper.lineno - 1]))
    + helper.col_offset
)

end = (
    sum(map(len, lines[:helper.end_lineno - 1]))
    + helper.end_col_offset
)

fixed = (
    data[:start]
    + new_helper.encode("utf-8")
    + data[end:]
).decode("utf-8")

# Test the actual production HTML anchor before installation.

tree = ast.parse(fixed)

anchors = [
    item.value.value
    for item in ast.walk(tree)
    if isinstance(item, ast.Assign)
    and isinstance(item.value, ast.Constant)
    and any(
        isinstance(target, ast.Name)
        and target.id == "anchor"
        for target in item.targets
    )
]

require(
    len(anchors) == 1
    and users.count(anchors[0]) == 1,
    "Corrected installer anchor matches production HTML"
)

test = users.replace(
    anchors[0],
    anchors[0] + "<!-- WCCR_TEST -->",
    1
)

require(
    test.replace("<!-- WCCR_TEST -->", "", 1) == users,
    "Exact insertion and reversal verified"
)

compile(fixed, str(output), "exec")

output.write_bytes(fixed.encode("utf-8"))

require(
    output.read_bytes().decode("utf-8") == fixed,
    "Corrected installer verified"
)

print("PREPARATION: PASS")
