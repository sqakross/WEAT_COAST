import ast
import pathlib
import sys

target = pathlib.Path(sys.argv[1])
candidate = pathlib.Path(sys.argv[2])

raw = target.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
source = raw.decode("utf-8-sig")
newline = "\r\n" if "\r\n" in source else "\n"
source = source.replace("\r\n", "\n")

old = """        except ValueError:
            connection.rollback()
            return _response(
                "Approval rejected. Refresh inventory and verify the request.",
                409,
            )"""

new = """        except ValueError as exc:
            connection.rollback()

            # WCCR_TERMINAL_14C_FIX2
            import logging as _wccr_approval_logging

            _wccr_approval_logging.getLogger(__name__).warning(
                "WCCR_SCANNER_APPROVAL_REJECTED: %s",
                str(exc)[:512],
            )

            return _response(
                "Approval rejected. "
                "See ERP log: WCCR_SCANNER_APPROVAL_REJECTED. "
                "Return to Scanner Management and refresh inventory.",
                409,
            )"""

if source.count(old) != 1:
    raise RuntimeError("Original error handler is not unique")

print("PASS: Unique original error handler")

original_tree = ast.parse(source)
patched = source.replace(old, new, 1)

if patched.replace(new, old, 1) != source:
    raise RuntimeError("Unexpected source modification")

print("PASS: All unrelated source preserved")

ast.parse(patched)
compile(patched, str(target), "exec")

print("PASS: Candidate Python AST")
print("PASS: Candidate Python compilation")

# Exercise the replacement handler in isolation.
# No ERP import, production connection or database access.

import logging
from unittest.mock import Mock

connection = Mock()
records = []

class Capture(logging.Handler):
    def emit(self, record):
        records.append(record.getMessage())

logger = logging.getLogger("wccr_approval_test")
handler = Capture()
logger.addHandler(handler)
logger.setLevel(logging.WARNING)

def response(message, status):
    return message, status

namespace = {
    "__name__": "wccr_approval_test",
    "connection": connection,
    "_response": response,
}

test_source = (
    "def test_handler():\n"
    "    try:\n"
    "        try:\n"
    "            raise ValueError('Synthetic validation failure')\n"
    + new + "\n"
    "    finally:\n"
    "        pass\n"
)

try:
    exec(compile(test_source, "<isolated_test>", "exec"), namespace)
    message, status = namespace["test_handler"]()

    assert status == 409
    assert connection.rollback.call_count == 1
    assert "Synthetic validation failure" not in message
    assert any(
        "WCCR_SCANNER_APPROVAL_REJECTED: Synthetic validation failure"
        in record
        for record in records
    )
finally:
    logger.removeHandler(handler)

print("PASS: Isolated approval rejection")
print("PASS: Transaction rollback preserved")
print("PASS: Exact validation error logged")
print("PASS: Internal error not exposed to browser")

result = patched.replace("\n", newline).encode("utf-8")

if bom:
    result = b"\xef\xbb\xbf" + result

candidate.write_bytes(result)

print("PASS: Candidate staged")