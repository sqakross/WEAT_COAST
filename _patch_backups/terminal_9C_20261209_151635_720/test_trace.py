import ast
import sys
import logging
import io
from pathlib import Path

path = Path(sys.argv[1])
source = path.read_text(encoding="utf-8-sig")
tree = ast.parse(source)
compile(tree, str(path), "exec")

print("PASS: Complete Python syntax")

names = {
    "_wccr_get_trace",
    "_wccr_traced_parse",
    "_wccr_traced_execute",
}

nodes = [
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name in names
]

assert len(nodes) == 3

module = ast.Module(body=nodes, type_ignores=[])

stream = io.StringIO()
logger = logging.getLogger("isolated_wccr_trace")
logger.handlers.clear()
logger.propagate = False
logger.setLevel(logging.WARNING)
logger.addHandler(logging.StreamHandler(stream))

ns = {"_wccr_get_logger": logger}
exec(compile(module, "<trace-test>", "exec"), ns)

trace = ns["_wccr_get_trace"]

trace("enrollment.get", "HTTP_RESPONSE", status=403)

assert "status=403" in stream.getvalue()
print("PASS: HTTP status captured")

before = stream.getvalue()
trace("enrollment.confirm", "TEST")
assert stream.getvalue() == before

print("PASS: Confirm trace excluded")

secret = "TEST_SECRET_MUST_NOT_APPEAR"

try:
    raise ValueError(secret)
except ValueError as exc:
    trace("enrollment.get", "TEST_REJECTED", exc)

assert "ValueError" in stream.getvalue()
assert secret not in stream.getvalue()

print("PASS: Exception type captured without message")

sentinel = object()

ns["parse_request"] = lambda raw, action: sentinel

assert ns["_wccr_traced_parse"](
    b"test", "enrollment.get"
) is sentinel

print("PASS: Parse return identity preserved")

failure = ValueError(secret)

def reject(*args):
    raise failure

ns["parse_request"] = reject

try:
    ns["_wccr_traced_parse"](b"test", "enrollment.get")
except ValueError as exc:
    assert exc is failure
else:
    raise AssertionError("Exception swallowed")

print("PASS: Parse rejection preserved")

class Service:
    def execute(self, *args):
        return sentinel

assert ns["_wccr_traced_execute"](
    Service(), None, {}, "enrollment.get"
) is sentinel

print("PASS: Execute return identity preserved")

class RejectingService:
    def execute(self, *args):
        raise failure

try:
    ns["_wccr_traced_execute"](
        RejectingService(), None, {}, "enrollment.get"
    )
except ValueError as exc:
    assert exc is failure
else:
    raise AssertionError("Execute rejection swallowed")

print("PASS: Execute rejection preserved")

assert secret not in stream.getvalue()

print("PASS: Sensitive exception text excluded")
print("ISOLATED TRACE TESTS: PASS")