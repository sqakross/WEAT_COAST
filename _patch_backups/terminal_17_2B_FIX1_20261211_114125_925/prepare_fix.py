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

source = previous.read_text(encoding="utf-8-sig")

require(
    "WCCR_USER_FINGERPRINT_INTEGRATION_V1" in source,
    "Previous installer verified"
)

users = (
    root / "templates" / "users.html"
).read_text(encoding="utf-8-sig")

require(
    "WCCR_USER_FINGERPRINT_INTEGRATION_V1" not in users,
    "Previous patch not installed"
)

# Locate the existing Access action by its actual route,
# independently of indentation and HTML comments.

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
    "Unique existing employee Access action"
)

access = matches[0].group(0)

require(
    "Access" in access,
    "Original Access button verified"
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
    "Unique previous installer anchor"
)

node = anchors[0]

require(
    "<!-- Edit -->" in node.value,
    "Failed Edit anchor identified"
)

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

old = "        button + anchor,"
new = "        anchor + button,"

require(
    fixed.count(old) == 1,
    "Original insertion operation verified"
)

fixed = fixed.replace(old, new, 1)

compile(fixed, str(output), "exec")

output.write_text(fixed, encoding="utf-8")

require(
    output.read_text(encoding="utf-8") == fixed,
    "Corrected standalone installer verified"
)

print("PREPARATION: PASS")
