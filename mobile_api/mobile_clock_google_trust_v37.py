"""WCCR V37 Google Android Attestation trust snapshot checker.

Staged only. Validates pinned Google roots and revocation status.
Does not authorize attendance, enrollment, or key activation.

A complete certificate-path validator and Android attestation policy
must independently succeed before any authorization is possible.
"""

import hashlib
import json
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import serialization

TRUST_DIR = Path(__file__).resolve().parent / "attestation_trust_v37"

PINNED_GOOGLE_ROOTS = frozenset({
    "cedb1cb6dc896ae5ec797348bce9286753c2b38ee71ce0fbe34a9a1248800dfc",
    "6d9db4ce6c5c0b293166d08986e05774a8776ceb525d9e4329520de12ba4bcc0",
})

MAX_AGE = timedelta(hours=24)
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_REVOCATIONS = 200000


class GoogleTrustError(ValueError):
    pass


def _read_json(path):
    if not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
        raise GoogleTrustError("Missing or oversized trust file")

    try:
        raw = path.read_bytes()
        if not raw:
            raise ValueError("Empty file")
        return json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeError, OSError) as exc:
        raise GoogleTrustError("Invalid trust JSON") from exc


def _parse_time(value):
    if not isinstance(value, str):
        raise GoogleTrustError("Missing trust timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise GoogleTrustError("Invalid trust timestamp") from exc
    if parsed.tzinfo is None:
        raise GoogleTrustError("Naive trust timestamp")
    return parsed.astimezone(timezone.utc)


def _serial(value):
    if not isinstance(value, str):
        raise GoogleTrustError("Invalid certificate serial")
    if not re.fullmatch(r"[0-9a-fA-F]{1,128}", value):
        raise GoogleTrustError("Invalid certificate serial")
    return format(int(value, 16), "x")


def _load_snapshot(path, now):
    manifest = _read_json(path / "manifest.json")
    roots_data = _read_json(path / "roots.json")
    revocation = _read_json(path / "status.json")

    if not isinstance(manifest, dict):
        raise GoogleTrustError("Invalid manifest")
    if manifest.get("authorization_enabled") is not False:
        raise GoogleTrustError("Unexpected authorization flag")

    downloaded = _parse_time(manifest.get("downloaded_utc"))
    age = now - downloaded

    if age < timedelta(minutes=-5) or age > MAX_AGE:
        raise GoogleTrustError("Trust snapshot stale or future-dated")

    if not isinstance(roots_data, list) or len(roots_data) != 2:
        raise GoogleTrustError("Unexpected Google root count")

    fingerprints = set()

    for pem in roots_data:
        if not isinstance(pem, str):
            raise GoogleTrustError("Invalid root PEM")

        try:
            cert = x509.load_pem_x509_certificate(pem.encode("ascii"))
            der = cert.public_bytes(serialization.Encoding.DER)
        except (ValueError, UnicodeError) as exc:
            raise GoogleTrustError("Invalid root certificate") from exc

        fingerprints.add(hashlib.sha256(der).hexdigest())

    if fingerprints != PINNED_GOOGLE_ROOTS:
        raise GoogleTrustError("Google root fingerprint mismatch")

    if sorted(manifest.get("root_sha256", [])) != sorted(fingerprints):
        raise GoogleTrustError("Manifest root mismatch")

    if manifest.get("root_count") != 2:
        raise GoogleTrustError("Manifest root count mismatch")

    if not isinstance(revocation, dict):
        raise GoogleTrustError("Invalid revocation document")

    entries = revocation.get("entries")
    if not isinstance(entries, dict) or len(entries) > MAX_REVOCATIONS:
        raise GoogleTrustError("Invalid revocation entries")

    if manifest.get("revocation_count") != len(entries):
        raise GoogleTrustError("Manifest revocation count mismatch")

    normalized = {}

    for serial, record in entries.items():
        canonical = _serial(serial)

        if canonical in normalized:
            raise GoogleTrustError("Duplicate normalized serial")

        if not isinstance(record, dict):
            raise GoogleTrustError("Invalid revocation record")

        state = record.get("status")

        if state not in ("REVOKED", "SUSPENDED"):
            raise GoogleTrustError("Unknown revocation status")

        normalized[canonical] = state

    return {
        "path": str(path),
        "downloaded_utc": downloaded.isoformat(),
        "root_fingerprints": frozenset(fingerprints),
        "revocations": normalized,
        "revocation_count": len(normalized),
        "authorization_granted": False,
    }


def load_trust_snapshot(now=None):
    if now is None:
        now = datetime.now(timezone.utc)

    if not isinstance(now, datetime) or now.tzinfo is None:
        raise GoogleTrustError("Aware datetime required")

    now = now.astimezone(timezone.utc)

    if not TRUST_DIR.is_dir():
        raise GoogleTrustError("Trust directory unavailable")

    snapshots = sorted(
        (
            p for p in TRUST_DIR.iterdir()
            if p.is_dir() and p.name.startswith("snapshot_")
        ),
        key=lambda p: p.name,
        reverse=True,
    )

    if not snapshots:
        raise GoogleTrustError("No Google trust snapshot")

    # Fail closed if the newest snapshot is invalid.
    return _load_snapshot(snapshots[0], now)


def check_revocation(certificates, snapshot):
    """Reject every known revoked or suspended certificate.

    A successful result is not proof that the chain is trusted.
    """

    if not isinstance(certificates, (list, tuple)) or not certificates:
        raise GoogleTrustError("Certificate chain required")

    if not isinstance(snapshot, dict):
        raise GoogleTrustError("Validated trust snapshot required")

    entries = snapshot.get("revocations")
    if not isinstance(entries, dict):
        raise GoogleTrustError("Missing validated revocations")

    for cert in certificates:
        if not isinstance(cert, x509.Certificate):
            raise GoogleTrustError("Invalid certificate")

        serial = format(cert.serial_number, "x")
        state = entries.get(serial)

        if state is not None:
            raise GoogleTrustError(
                "Android attestation certificate " + state
            )

    return {
        "revocation_check_passed": True,
        "certificates_checked": len(certificates),
        "authorization_granted": False,
    }


def self_test():
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives import hashes
    from cryptography.x509.oid import NameOID

    now = datetime.now(timezone.utc)
    snapshot = load_trust_snapshot(now)

    assert snapshot["root_fingerprints"] == PINNED_GOOGLE_ROOTS
    assert snapshot["authorization_granted"] is False
    print("PASS: Exact pinned Google roots")
    print("PASS: Trust snapshot freshness")
    print("PASS: Manifest consistency")
    print("PASS: Revocation JSON validated")
    print("REVOCATION ENTRIES:", snapshot["revocation_count"])

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "Isolated Test")
    ])

    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(12345)
        .not_valid_before(now - timedelta(hours=1))
        .not_valid_after(now + timedelta(hours=1))
        .sign(key, hashes.SHA256())
    )

    isolated = dict(snapshot)
    isolated["revocations"] = {"3039": "REVOKED"}

    try:
        check_revocation([cert], isolated)
    except GoogleTrustError:
        print("PASS: Revoked certificate rejected")
    else:
        raise AssertionError("Revoked certificate accepted")

    isolated["revocations"] = {"3039": "SUSPENDED"}

    try:
        check_revocation([cert], isolated)
    except GoogleTrustError:
        print("PASS: Suspended certificate rejected")
    else:
        raise AssertionError("Suspended certificate accepted")

    isolated["revocations"] = {}
    result = check_revocation([cert], isolated)

    assert result["revocation_check_passed"]
    assert result["authorization_granted"] is False
    print("PASS: Non-revoked synthetic certificate")
    print("PASS: Authorization remains blocked")

    try:
        _load_snapshot(
            Path(snapshot["path"]),
            now + timedelta(days=3),
        )
    except GoogleTrustError:
        print("PASS: Stale trust data rejected")
    else:
        raise AssertionError("Stale trust data accepted")

    print("GOOGLE TRUST ENFORCEMENT IN CLOCK API: NO")
    print("ANDROID ATTESTATION AUTHORIZATION: BLOCKED")
    print("PRODUCTION DATABASE MODIFIED: NO")
    print("RESULT: PASS")


if __name__ == "__main__":
    self_test()