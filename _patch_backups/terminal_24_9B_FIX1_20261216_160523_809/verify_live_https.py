import hashlib
import http.client
import json
import ssl
import sys

from pathlib import Path

root = Path(sys.argv[1]).resolve()

package = {
    "services/terminal_admin_http_v1.py":
        "D60D878035DAC2A8DB4AEB714424831F81"
        "D4E8FEC9F8F171B5B353439988FF85",

    "mobile_api/enrollment_http_v27.py":
        "DF7675D9396CAE77C33B914E8031AC434"
        "9091CB5F02957B9051D879A8A6692C1",
}


def check(condition, label):

    if not condition:
        raise RuntimeError(label)

    print("PASS:", label, flush=True)


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


def request(method, path, body=None):

    # Local diagnostic client only.
    # No production TLS configuration changes.

    context = ssl._create_unverified_context()

    conn = http.client.HTTPSConnection(
        "127.0.0.1",
        5000,
        timeout=15,
        context=context,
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
print("WCCR TERMINAL - STEP 24.9B FIX1")
print("MODE: LIVE HTTPS ACTIVATION VERIFICATION")
print("=" * 76)

print("\nCORE 1: INSTALLED SOURCE CHECKPOINTS")

for relative, expected in package.items():

    check(
        sha(root / relative) == expected,
        relative,
    )

print("\nCORE 2: HTTPS TRANSPORT")

status, content_type, body = request(
    "GET",
    "/",
)

print("BASE URL: https://127.0.0.1:5000")
print("HTTP STATUS:", status)

check(
    200 <= status < 500,
    "Production HTTPS responds",
)

print("\nCORE 3: EIGHT NATIVE ADMIN ENDPOINTS")

actions = (
    "begin",
    "complete",
    "catalog",
    "register",
    "delete",
    "reregister",
    "activity",
    "close",
)

passed = 0
failures = []

for action in actions:

    path = "/api/mobile/v2/terminal/admin/" + action

    print("\nENDPOINT:", path)

    try:

        status, content_type, body = request(
            "GET",
            path,
        )

        print("GET STATUS:", status)

        check(
            status == 405,
            "POST-only endpoint: " + action,
        )

        for payload in (
            "{}",
            '{"payload":{}}',
        ):

            status, content_type, body = request(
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

            check(
                isinstance(json.loads(body), dict),
                "Valid rejection response: " + action,
            )

        passed += 1

    except Exception as exc:

        failures.append((action, repr(exc)))

        print("FAIL:", action, repr(exc))


print("\nCORE 4: FINAL SOURCE PROTECTION")

for relative, expected in package.items():

    check(
        sha(root / relative) == expected,
        "Source unchanged: " + relative,
    )

print("\nENDPOINTS PASSED:", passed)
print("FAILURE COUNT:", len(failures))

for action, error in failures:

    print("FAILED:", action, error)

check(
    passed == 8 and not failures,
    "All eight live admin endpoints verified",
)

print("=" * 76)
print("HTTPS TRANSPORT: PASS")
print("NATIVE ADMIN ROUTES: 8/8 PASS")
print("UNSIGNED REQUEST REJECTION: 16/16 PASS")
print("SOURCE CHECKPOINTS: PASS")
print("LIVE SIGNED TABLET TEST: PENDING")
print("RESULT: STEP 24.9B FIX1 PASS")
print("=" * 76)