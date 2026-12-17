import ast
import sys
import subprocess
from pathlib import Path

root = Path(sys.argv[1])
candidate = Path(sys.argv[2])

sys.path.insert(0, str(root))

from services import terminal_session_crypto_v1 as crypto

source = candidate.read_text(encoding="utf-8-sig")

ast.parse(source)

print("PASS: Corrected test syntax", flush=True)

assert crypto.scanner_identity(
    "02:00:00:00:00:01"
) == "02:00:00:00:00:01"

print("PASS: Actual scanner identity validator", flush=True)

try:
    crypto.scanner_identity("TEST-SCANNER")
except crypto.SessionRejected:
    print(
        "PASS: Invalid scanner identity still rejected",
        flush=True,
    )
else:
    raise AssertionError(
        "Production scanner validation weakened"
    )

try:
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-u",
            str(candidate),
            str(root),
        ],
        cwd=str(root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
    )

except subprocess.TimeoutExpired:
    print("FAIL: Isolated test timeout", flush=True)
    sys.exit(124)

print("=" * 76)
print("PYTHON STDOUT")
print("=" * 76)

output = result.stdout.decode(
    "utf-8",
    errors="replace",
)

print(output)

print("=" * 76)
print("PYTHON STDERR")
print("=" * 76)

print(
    result.stderr.decode(
        "utf-8",
        errors="replace",
    )
)

print("PYTHON EXIT CODE:", result.returncode)

if result.returncode != 0:
    print("RESULT: ISOLATED TEST FAILED")
    sys.exit(result.returncode)

if "CORE REAL SIGNATURE TESTS: PASS" not in output:
    print("RESULT: REQUIRED PASS MARKER MISSING")
    sys.exit(1)

print("FIX2 CORE ECDSA TESTS: PASS")
sys.exit(0)