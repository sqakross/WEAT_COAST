"""WCCR V4.33 Step 4B.6 - staged trust policy.

Validates Android AttestationApplicationId and a supplied
certificate-status snapshot. This module does NOT download
Google trust roots or certificate revocation data.

A snapshot is trusted only when its authenticity and freshness
have been established by a separate trusted provider.
No grant activation, Flask routes, or database writes.
"""

import hashlib
import re
import time

from mobile_api.mobile_attestation_policy_v433 import read_tlv

MARKER = "WCCR_V433_STEP4B6"

class TrustError(ValueError):
    pass

def _parse_one(data, tag):
    if not isinstance(data, bytes) or len(data) > 16384:
        raise TrustError("Invalid DER input")
    try:
        cls, constructed, actual, body, end = read_tlv(data)
    except Exception as exc:
        raise TrustError("Malformed DER") from exc
    if cls != 0 or actual != tag or end != len(data):
        raise TrustError("Unexpected ASN.1 structure")
    return body

def _members(data, tag):
    body = _parse_one(data, tag)
    result = []
    pos = 0
    while pos < len(body):
        try:
            cls, constructed, actual, value, end = read_tlv(body, pos)
        except Exception as exc:
            raise TrustError("Malformed ASN.1 member") from exc
        if cls != 0:
            raise TrustError("Invalid ASN.1 member class")
        result.append((actual, value))
        pos = end
    return result

def _length(value):
    n = len(value)
    if n < 128:
        return bytes([n])
    b = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([128 + len(b)]) + b

def _der(tag, value):
    return bytes([tag]) + _length(value) + value

def verify_app_identity(app_id_der, package_name, signing_sha256):
    """Compare Android AttestationApplicationId to expected app identity.

    signing_sha256 must come from an independently trusted build
    or deployment configuration, never from the phone request.
    """
    if not isinstance(package_name, str) or not re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)+",
        package_name
    ):
        raise TrustError("Invalid expected package name")

    if not isinstance(signing_sha256, str) or not re.fullmatch(
        r"[0-9a-fA-F]{64}", signing_sha256
    ):
        raise TrustError("Invalid signing certificate digest")

    fields = _members(app_id_der, 16)
    if len(fields) != 2 or fields[0][0] != 17 or fields[1][0] != 17:
        raise TrustError("Invalid AttestationApplicationId")

    packages = set()
    for tag, value in _members(_der(17, fields[0][1]), 17):
        if tag != 16:
            raise TrustError("Invalid package entry")
        members = _members(_der(16, value), 16)
        if len(members) != 2 or members[0][0] != 4 or members[1][0] != 2:
            raise TrustError("Invalid package metadata")
        try:
            name = members[0][1].decode("utf-8", "strict")
        except UnicodeDecodeError as exc:
            raise TrustError("Invalid package encoding") from exc
        if not name or name in packages:
            raise TrustError("Duplicate or empty package")
        if not members[1][1] or len(members[1][1]) > 8:
            raise TrustError("Invalid package version")
        version = int.from_bytes(members[1][1], "big", signed=True)
        if version < 0:
            raise TrustError("Invalid package version")
        packages.add(name)

    digests = set()
    for tag, value in _members(_der(17, fields[1][1]), 17):
        if tag != 4 or len(value) != 32 or value in digests:
            raise TrustError("Invalid signing certificate digest set")
        digests.add(value)

    if packages != {package_name}:
        raise TrustError("Unexpected Android application package")
    if digests != {bytes.fromhex(signing_sha256)}:
        raise TrustError("Android signing certificate mismatch")

    return True

def verify_revocation_snapshot(
    certificates, snapshot, now=None, max_age=3600
):
    """Validate a preauthenticated, complete status snapshot.

    IMPORTANT: caller must authenticate snapshot provenance,
    enforce complete coverage, and reject stale upstream data.
    This function alone does not establish those properties.
    """
    now = int(time.time()) if now is None else int(now)
    if not isinstance(certificates, (list, tuple)) or not certificates:
        raise TrustError("Certificate list missing")
    if not isinstance(snapshot, dict):
        raise TrustError("Revocation snapshot missing")
    if not isinstance(max_age, int) or not 0 < max_age <= 86400:
        raise TrustError("Invalid freshness policy")

    checked_at = snapshot.get("checked_at")
    statuses = snapshot.get("statuses")
    if type(checked_at) is not int or not isinstance(statuses, dict):
        raise TrustError("Invalid revocation snapshot")
    if checked_at > now or now - checked_at > max_age:
        raise TrustError("Revocation snapshot stale")

    for cert in certificates:
        serial = getattr(cert, "serial_number", None)
        if type(serial) is not int or serial <= 0:
            raise TrustError("Invalid certificate serial")
        key = format(serial, "x").lower()
        status = statuses.get(key)
        if status != "good":
            raise TrustError("Certificate revoked or status unknown")

    return True

def authorize_enrollment(*args, **kwargs):
    """Deliberately disabled until full trust integration."""
    raise TrustError("Full attestation verification not enabled")

# WCCR_V433_STEP4B12_GOOGLE_REVOCATION
# HTTPS retrieval uses Python's verified TLS certificate validation.
# This function does NOT establish Google root trust or authorize enrollment.

def verify_google_revocation_live(certificates, timeout=8):
    import json
    import urllib.request

    if not isinstance(certificates, (list, tuple)) or not 2 <= len(certificates) <= 10:
        raise TrustError("Invalid attestation certificate chain")

    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not 1 <= timeout <= 20:
        raise TrustError("Invalid revocation timeout")

    serials = []
    for cert in certificates:
        serial = getattr(cert, "serial_number", None)
        if not isinstance(serial, int) or isinstance(serial, bool) or serial <= 0:
            raise TrustError("Invalid certificate serial")
        serials.append(serial)

    request = urllib.request.Request(
        "https://android.googleapis.com/attestation/status",
        headers={"Accept": "application/json", "User-Agent": "WCCR-Android-Attestation-V433"},
        method="GET",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                raise TrustError("Google revocation HTTP status invalid")
            content = response.read(1048577)
        if len(content) > 1048576:
            raise TrustError("Google revocation response too large")
        data = json.loads(content.decode("utf-8"))
    except TrustError:
        raise
    except (OSError, ValueError, UnicodeError, json.JSONDecodeError) as exc:
        raise TrustError("Google revocation service unavailable or invalid") from exc

    if not isinstance(data, dict) or not isinstance(data.get("entries"), dict):
        raise TrustError("Invalid Google revocation response")

    entries = {}
    for key, value in data["entries"].items():
        if not isinstance(key, str) or not key or len(key) > 128:
            raise TrustError("Invalid revocation serial encoding")
        try:
            normalized = int(key, 16)
        except ValueError as exc:
            raise TrustError("Invalid revocation serial encoding") from exc
        if normalized <= 0 or normalized in entries or not isinstance(value, dict):
            raise TrustError("Invalid revocation entry")
        entries[normalized] = value

    for serial in serials:
        entry = entries.get(serial)
        if entry is not None:
            status = entry.get("status")
            if status in ("REVOKED", "SUSPENDED"):
                raise TrustError("Attestation certificate revoked or suspended")
            raise TrustError("Unknown Google revocation status")

    return {
        "revocation_checked": True,
        "certificates_checked": len(serials),
        "enrollment_authorized": False,
    }
