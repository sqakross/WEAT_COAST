import ast
import hashlib
import http.client
import json
import ssl
import sys

from pathlib import Path

root = Path(sys.argv[1]).resolve()

HOST = "127.0.0.1"
PORT = 5000

HTTP_SOURCE = (
    root / "services" / "terminal_admin_http_v1.py"
)

ROUTE_SOURCE = (
    root / "mobile_api" / "enrollment_http_v27.py"
)

EXPECTED_HTTP = (
    "A1D64CA90EE797EB5303A4517006BF4A27"
    "E615763BA4719EA38A385F8D70508F"
)

EXPECTED_ROUTES = (
    "95D0FEF36C6B5EA0406F1C24DAE0B676"
    "84ABBE2AAC558BCC55ED0AE656C05205"
)


def check(condition, message):

    if not condition:
        raise RuntimeError(message)

    print("PASS:", message, flush=True)


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


def request(protocol, method, path, body=None):

    if protocol == "https":

        # Local diagnostic only.
        # No credentials or valid signed requests.
        context = ssl._create_unverified_context()

        conn = http.client.HTTPSConnection(
            HOST,
            PORT,
            timeout=15,
            context=context,
        )

    else:

        conn = http.client.HTTPConnection(
            HOST,
            PORT,
            timeout=15,
        )

    try:

        headers = {
            "Connection": "close",
            "Accept": "application/json",
        }

        if body is not None:

            headers["Content-Type"] = "application/json"

        conn.request(
            method,
            path,
            body=body,
            headers=headers,
        )

        response = conn.getresponse()

        return (
            response.status,
            response.getheader("Content-Type", ""),
            response.read(65536).decode(
                "utf-8",
                errors="replace",
            ),
        )

    finally:

        conn.close()


print("=" * 76)
print("WCCR TERMINAL - STEP 24.8D FIX1")
print("MODE: LOCAL TRANSPORT AND HTTP VERIFICATION")
print("=" * 76)

print("\nCORE 1: SOURCE CHECKPOINTS")

check(
    sha(HTTP_SOURCE) == EXPECTED_HTTP,
    "Installed HTTP checkpoint",
)

check(
    sha(ROUTE_SOURCE) == EXPECTED_ROUTES,
    "Installed blueprint checkpoint",
)

print("\nCORE 2: TRANSPORT DISCOVERY")

working = []

for protocol in ("https", "http"):

    try:

        status, content_type, body = request(
            protocol,
            "GET",
            "/",
        )

        print(
            "TRANSPORT:",
            protocol.upper(),
            "STATUS:",
            status,
        )

        working.append(protocol)

    except Exception as exc:

        print(
            "TRANSPORT:",
            protocol.upper(),
            "ERROR:",
            repr(exc),
        )

check(
    bool(working),
    "At least one local transport responds",
)

protocol = working[0]

print("SELECTED PROTOCOL:", protocol.upper())
print("BASE URL:", f"{protocol}://{HOST}:{PORT}")

print("\nCORE 3: SEVEN LIVE ADMIN ENDPOINTS")

actions = (
    "begin",
    "complete",
    "catalog",
    "register",
    "delete",
    "reregister",
    "close",
)

failures = []

for action in actions:

    path = "/api/mobile/v2/terminal/admin/" + action

    print("\nENDPOINT:", path)

    try:

        status, content_type, body = request(
            protocol,
            "GET",
            path,
        )

        print("GET STATUS:", status)

        check(
            status == 405,
            "GET rejected: " + action,
        )

        for payload in (
            "{}",
            '{"payload":{}}',
        ):

            status, content_type, body = request(
                protocol,
                "POST",
                path,
                payload,
            )

            print("POST PAYLOAD:", payload)
            print("POST STATUS:", status)
            print("CONTENT TYPE:", content_type)
            print("RESPONSE:", body[:1000])

            check(
                status in (400, 401, 403),
                "Unsigned request rejected: " + action,
            )

            check(
                "application/json" in content_type.lower(),
                "JSON rejection: " + action,
            )

            parsed = json.loads(body)

            check(
                isinstance(parsed, dict),
                "Valid protocol response: " + action,
            )

    except Exception as exc:

        failures.append((action, repr(exc)))

        print("FAIL:", action, repr(exc))


print("\nCORE 4: EXISTING TERMINAL ROUTES")

# Discover existing paths from actual installed source.
# Do not assume endpoint names.

tree = ast.parse(
    ROUTE_SOURCE.read_text(encoding="utf-8-sig")
)

existing = set()

for node in ast.walk(tree):

    if not isinstance(node, ast.Constant):
        continue

    value = node.value

    if not isinstance(value, str):
        continue

    if not value.startswith("/api/mobile/v2/terminal/"):
        continue

    if "/admin/" in value:
        continue

    if any(char in value for char in ("<", "{", " ")):
        continue

    existing.add(value)

print("DISCOVERED EXISTING PATHS:", len(existing))

for path in sorted(existing):

    print("EXISTING PATH:", path)

# Probe only the existing signed terminal operations.
# No valid signatures, tokens or fingerprint IDs sent.

categories = (
    "/session/status",
    "/attendance/",
    "/enrollment/",
    "/maintenance/",
    "/inventory/",
)

selected = [
    path for path in sorted(existing)
    if any(category in path for category in categories)
]

print("SELECTED LEGACY ENDPOINTS:", len(selected))

for path in selected:

    print("\nLEGACY ENDPOINT:", path)

    try:

        status, content_type, body = request(
            protocol,
            "POST",
            path,
            "{}",
        )

        print("STATUS:", status)
        print("RESPONSE:", body[:500])

        check(
            status in (400, 401, 403),
            "Existing endpoint rejects unsigned request",
        )

    except Exception as exc:

        failures.append((path, repr(exc)))

        print("FAIL:", path, repr(exc))


print("\nCORE 5: FINAL CHECKPOINTS")

check(
    sha(HTTP_SOURCE) == EXPECTED_HTTP,
    "HTTP source unchanged",
)

check(
    sha(ROUTE_SOURCE) == EXPECTED_ROUTES,
    "Blueprint source unchanged",
)

print("\nFAILURE COUNT:", len(failures))

for name, error in failures:

    print("FAILED CHECK:", name, error)

check(
    not failures,
    "All executed live HTTP checks passed",
)

check(
    bool(selected),
    "Existing signed terminal endpoints discovered",
)

print("=" * 76)
print("LOCAL TRANSPORT: PASS")
print("SELECTED PROTOCOL:", protocol.upper())
print("SEVEN LIVE ADMIN ROUTES: PASS")
print("UNSIGNED REQUEST REJECTION: PASS")
print("SELECTED LEGACY ROUTES: PASS")
print("LIVE SIGNED ADMIN SESSION: PENDING")
print("RESULT: STEP 24.8D FIX1 PASS")
print("=" * 76)