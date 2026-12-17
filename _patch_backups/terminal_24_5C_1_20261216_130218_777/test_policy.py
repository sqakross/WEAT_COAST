import ast
import sys
from pathlib import Path

before = Path(sys.argv[1]).read_text(
    encoding="utf-8-sig"
)

after = Path(sys.argv[2]).read_text(
    encoding="utf-8-sig"
)

ast.parse(after)

old = {}
new = {}

exec(compile(before, "<original>", "exec"), old)
exec(compile(after, "<candidate>", "exec"), new)

action = "terminal_admin_access"
permission = "erp.attendance.terminal.admin_access"

assert action not in old["ACTION_REQUIREMENTS"]

assert new["required_permissions"](action) == (
    permission,
)

print("PASS: Dedicated admin action")

assert permission in new["PERMISSION_CODES"]

print("PASS: Registered permission")

assert old["PERMISSION_CODES"] == new["PERMISSION_CODES"]

print("PASS: No additional permission grants")

expected = dict(old["ACTION_REQUIREMENTS"])
expected[action] = (permission,)

assert new["ACTION_REQUIREMENTS"] == expected

print("PASS: Existing actions unchanged")

for name, requirements in new["ACTION_REQUIREMENTS"].items():
    if name != action:
        assert permission not in requirements

print("PASS: Admin access does not grant other actions")

assert new["required_permissions"](
    "maintenance_delete_all"
) == (
    "erp.attendance.terminal.clear_scanner",
)

print("PASS: Clear scanner remains separately protected")

assert new["required_permissions"](
    "unknown_admin_action"
) is None

print("PASS: Unknown actions rejected by registry")

print("CORE POLICY TESTS: PASS")