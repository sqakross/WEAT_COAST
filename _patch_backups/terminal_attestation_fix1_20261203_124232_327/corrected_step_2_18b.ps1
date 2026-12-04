& {
    $ErrorActionPreference = "Stop"

    $root = "C:\Users\administrator.WEST\PycharmProjects\WEAT_COAST"
    $python = Join-Path $root ".venv\Scripts\python.exe"

    if (-not (Test-Path -LiteralPath $python)) {
        Write-Host "RESULT: FAIL - Run on ERP Server" -ForegroundColor Red
        return
    }

    $report = Join-Path $root "WCCR_TERMINAL_STEP_2_18B.txt"
    $utf8 = New-Object System.Text.UTF8Encoding($false)

    $code = @'
import sys
import os
import ast
import json
import hashlib
import tempfile
import traceback
import importlib.util
from pathlib import Path
from datetime import datetime, timezone

root = Path.cwd()
target = root / "services" / "terminal_attestation_v1.py"

print("WCCR TERMINAL - STEP 2.18B")
print("MODE: VALIDATOR INSTALL + ISOLATED TEST")
print("=" * 80)
print("DATABASE MODIFIED: NO")
print("EXISTING ROUTES MODIFIED: NO")
print("PRODUCTION ACTIVATION: DISABLED")

def require(condition, message):
    if not condition:
        raise RuntimeError(message)
    print("PASS:", message)

checkpoints = {
    "services/terminal_activation_v1.py":
        "48D37337540679086A2505770692DF4BC1291CDE06AD955F3F1A31D76DE445D7",
    "services/terminal_activation_erp_v1.py":
        "FA575A3295588D1DF976BD0EF9BBE4407868F6C5E555F7C45B4D9253F8449915",
    "mobile_api/enrollment_http_v27.py":
        "6D5B9020D3C222C776C769DCB4E965C10ED743DE15F18EFF6B9F62F1B38052A0",
    "services/mobile_hours_shared_v2.py":
        "B219DB1F4D512383168538503D87433A2F95EC26062FC4520E19195BDA6BF9E9",
    "mobile_api/device_crypto_v2.py":
        "C6DDE5B2D67DF6980F7D987EA2E528AE6E2908F847D86E804182D3F09516A689",
    "services/terminal_erp_bridge_v1.py":
        "0FEF3BDB85EF5D7B66000AFB402EF7F8E4D0E88CF5B8FEE7C4507ECADB5C719A"
}

source = r'''
"""WCCR Terminal Android Key Attestation V1.

Standalone validator.
No database access.
No Flask dependency.
No automatic activation.
"""

import hmac
import json
import ssl
import urllib.request
from datetime import datetime, timezone

from asn1crypto import core

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat,
    load_der_public_key,
)

ATTESTATION_OID = x509.ObjectIdentifier(
    "1.3.6.1.4.1.11129.2.1.17"
)

ROOT_URL = (
    "https://android.googleapis.com/attestation/root"
)

STATUS_URL = (
    "https://android.googleapis.com/attestation/status"
)

GOOGLE_ROOT_SHA256 = frozenset({
    "CEDB1CB6DC896AE5EC797348BCE9286753C2B38EE71CE0FBE34A9A1248800DFC",
    "6D9DB4CE6C5C0B293166D08986E05774A8776CEB525D9E4329520DE12BA4BCC0",
})

MAX_CHAIN = 10
MAX_CERTIFICATE_BYTES = 16384
MAX_EXTENSION_BYTES = 16384

class AttestationRejected(ValueError):
    pass

def ensure(condition, message):
    if not condition:
        raise AttestationRejected(message)

class SecurityLevel(core.Enumerated):
    _map = {
        0: "software",
        1: "tee",
        2: "strongbox",
    }

class VerifiedBootState(core.Enumerated):
    _map = {
        0: "verified",
        1: "self_signed",
        2: "unverified",
        3: "failed",
    }

class RootOfTrust(core.Sequence):
    _fields = [
        ("verified_boot_key", core.OctetString),
        ("device_locked", core.Boolean),
        ("verified_boot_state", VerifiedBootState),
        ("verified_boot_hash", core.OctetString),
    ]

class IntegerSet(core.SetOf):
    _child_spec = core.Integer

class PackageInfo(core.Sequence):
    _fields = [
        ("package_name", core.OctetString),
        ("version", core.Integer),
    ]

class PackageInfoSet(core.SetOf):
    _child_spec = PackageInfo

class DigestSet(core.SetOf):
    _child_spec = core.OctetString

class ApplicationId(core.Sequence):
    _fields = [
        ("package_infos", PackageInfoSet),
        ("signature_digests", DigestSet),
    ]

class KeyDescription(core.Sequence):
    _fields = [
        ("attestation_version", core.Integer),
        ("attestation_security_level", SecurityLevel),
        ("keymint_version", core.Integer),
        ("keymint_security_level", SecurityLevel),
        ("challenge", core.OctetString),
        ("unique_id", core.OctetString),
        ("software_enforced", core.Sequence),
        ("hardware_enforced", core.Sequence),
    ]

def read_tlv(data, offset):
    ensure(
        isinstance(data, bytes)
        and 0 <= offset < len(data),
        "Invalid DER offset"
    )

    first = data[offset]
    offset += 1

    tag_class = first >> 6
    constructed = bool(first & 0x20)
    tag = first & 31

    if tag == 31:
        tag = 0
        count = 0

        while True:
            ensure(offset < len(data), "Truncated DER tag")

            value = data[offset]
            offset += 1
            count += 1

            ensure(count <= 5, "DER tag too large")

            if count == 1:
                ensure(
                    (value & 127) != 0,
                    "Noncanonical DER tag"
                )

            tag = (tag << 7) | (value & 127)

            if not value & 128:
                break

        ensure(tag >= 31, "Noncanonical DER tag")

    ensure(offset < len(data), "Missing DER length")

    length = data[offset]
    offset += 1

    if length & 128:
        count = length & 127

        ensure(
            1 <= count <= 4,
            "Invalid DER length"
        )

        ensure(
            offset + count <= len(data),
            "Truncated DER length"
        )

        ensure(
            data[offset] != 0,
            "Noncanonical DER length"
        )

        length = int.from_bytes(
            data[offset:offset + count],
            "big"
        )

        offset += count

        ensure(length >= 128, "Noncanonical DER length")

    end = offset + length

    ensure(end <= len(data), "Truncated DER value")

    return (
        tag_class,
        constructed,
        tag,
        data[offset:end],
        end,
    )

def authorization_fields(sequence):
    data = sequence.contents

    ensure(
        len(data) <= MAX_EXTENSION_BYTES,
        "Authorization list too large"
    )

    fields = {}
    offset = 0

    while offset < len(data):

        tag_class, constructed, tag, content, end = (
            read_tlv(data, offset)
        )

        ensure(
            tag_class == 2 and constructed,
            "Invalid authorization tag"
        )

        ensure(
            tag not in fields,
            "Duplicate authorization tag"
        )

        ensure(bool(content), "Empty authorization field")

        inner = read_tlv(content, 0)

        ensure(
            inner[4] == len(content),
            "Invalid explicit authorization field"
        )

        fields[tag] = content
        offset = end

    return fields

def required_field(fields, tag, spec):
    ensure(tag in fields, "Required authorization missing")

    raw = fields[tag]

    value = spec.load(raw, strict=True)

    # Read before canonical serialization because
    # serialization may reorder SET OF elements.
    original_native = value.native

    canonical = value.dump(force=True)

    if canonical != raw:

        allowed_android_purpose_order = (
            tag == 1
            and spec is IntegerSet
            and raw == bytes.fromhex("3106020103020102")
            and canonical == bytes.fromhex("3106020102020103")
            and original_native == [3, 2]
        )

        ensure(
            allowed_android_purpose_order,
            "Noncanonical authorization DER: tag "
            + str(tag)
        )

    return value

def verify_attestation_extension(
    extension,
    *,
    nonce,
    expected_package,
    expected_signer_sha256,
):
    ensure(
        isinstance(extension, bytes)
        and 0 < len(extension) <= MAX_EXTENSION_BYTES,
        "Invalid attestation extension"
    )

    ensure(
        isinstance(nonce, bytes) and len(nonce) == 32,
        "Invalid expected nonce"
    )

    ensure(
        isinstance(expected_package, str)
        and bool(expected_package),
        "Package policy missing"
    )

    ensure(
        isinstance(expected_signer_sha256, bytes)
        and len(expected_signer_sha256) == 32,
        "Signer policy missing"
    )

    description = KeyDescription.load(
        extension,
        strict=True
    )

    ensure(
        description["attestation_version"].native >= 3,
        "Unsupported attestation version"
    )

    ensure(
        description["keymint_version"].native >= 4,
        "Unsupported KeyMint version"
    )

    attestation_level = (
        description["attestation_security_level"].native
    )

    keymint_level = (
        description["keymint_security_level"].native
    )

    ensure(
        attestation_level in ("tee", "strongbox"),
        "Software attestation rejected"
    )

    ensure(
        keymint_level in ("tee", "strongbox"),
        "Software key rejected"
    )

    ensure(
        hmac.compare_digest(
            description["challenge"].native,
            nonce
        ),
        "Attestation challenge mismatch"
    )

    software = authorization_fields(
        description["software_enforced"]
    )

    hardware = authorization_fields(
        description["hardware_enforced"]
    )

    ensure(
        not (set(software) & set(hardware)),
        "Conflicting authorization fields"
    )

    # RootOfTrust must be hardware-enforced.
    trust = required_field(
        hardware, 704, RootOfTrust
    )

    ensure(
        trust["device_locked"].native is True,
        "Bootloader unlocked"
    )

    ensure(
        trust["verified_boot_state"].native == "verified",
        "Verified Boot rejected"
    )

    ensure(
        len(trust["verified_boot_key"].native) == 32,
        "Invalid verified boot key"
    )

    ensure(
        len(trust["verified_boot_hash"].native) == 32,
        "Invalid verified boot hash"
    )

    # Keymaster constants:
    # EC=3, P-256=1, SHA256=4, GENERATED=0.
    ensure(
        required_field(
            hardware, 2, core.Integer
        ).native == 3,
        "Non-EC key rejected"
    )

    ensure(
        required_field(
            hardware, 3, core.Integer
        ).native == 256,
        "Unexpected key size"
    )

    ensure(
        required_field(
            hardware, 10, core.Integer
        ).native == 1,
        "Unexpected EC curve"
    )

    ensure(
        required_field(
            hardware, 702, core.Integer
        ).native == 0,
        "Imported key rejected"
    )

    purposes = required_field(
        hardware, 1, IntegerSet
    ).native

    ensure(
        len(purposes) == 2
        and set(purposes) == {2, 3},
        "Unexpected key purposes"
    )

    digests = required_field(
        hardware, 5, IntegerSet
    ).native

    ensure(
        digests == [4],
        "Unexpected digest policy"
    )

    required_field(
        hardware, 503, core.Null
    )

    # Terminal key intentionally has no per-use
    # Android user authentication requirement.
    ensure(
        not any(
            tag in software or tag in hardware
            for tag in (502, 504, 505)
        ),
        "Conflicting authentication policy"
    )

    # Android AttestationApplicationId.
    combined = dict(software)
    combined.update(hardware)

    application_bytes = required_field(
        combined, 709, core.OctetString
    ).native

    application = ApplicationId.load(
        application_bytes,
        strict=True
    )

    packages = application["package_infos"]

    ensure(
        len(packages) == 1,
        "Unexpected shared application identity"
    )

    package = packages[0]["package_name"].native

    ensure(
        package == expected_package.encode("utf-8"),
        "Application package mismatch"
    )

    version = packages[0]["version"].native

    ensure(version > 0, "Invalid application version")

    signers = application["signature_digests"].native

    ensure(
        len(signers) == 1
        and hmac.compare_digest(
            signers[0],
            expected_signer_sha256
        ),
        "APK signing certificate mismatch"
    )

    return {
        "attestation_level": attestation_level,
        "keymint_level": keymint_level,
        "attestation_version":
            description["attestation_version"].native,
        "keymint_version":
            description["keymint_version"].native,
        "device_locked": True,
        "verified_boot": True,
        "package": expected_package,
        "package_version": version,
        "signer_sha256":
            expected_signer_sha256.hex().upper(),
    }

def fetch_json(url, limit):
    ensure(
        url in (ROOT_URL, STATUS_URL),
        "Unapproved trust endpoint"
    )

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            raise AttestationRejected(
                "Trust endpoint redirect rejected"
            )

    opener = urllib.request.build_opener(
        NoRedirect(),
        urllib.request.HTTPSHandler(
            context=ssl.create_default_context()
        )
    )

    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "WCCR-Terminal-Attestation/1.0",
            "Cache-Control": "no-cache",
        }
    )

    with opener.open(request, timeout=10) as response:

        ensure(
            response.status == 200
            and response.geturl() == url,
            "Trust endpoint unavailable"
        )

        raw = response.read(limit + 1)

    ensure(
        0 < len(raw) <= limit,
        "Trust response size rejected"
    )

    def unique_pairs(pairs):
        result = {}

        for key, value in pairs:
            ensure(
                key not in result,
                "Duplicate trust JSON key"
            )
            result[key] = value

        return result

    return json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=unique_pairs
    )

def load_google_roots():
    data = fetch_json(ROOT_URL, 1024 * 1024)

    ensure(
        isinstance(data, list)
        and 1 <= len(data) <= 20,
        "Invalid Google root list"
    )

    roots = {}

    for pem in data:

        ensure(isinstance(pem, str), "Invalid root PEM")

        certificate = x509.load_pem_x509_certificate(
            pem.encode("ascii")
        )

        fingerprint = certificate.fingerprint(
            hashes.SHA256()
        ).hex().upper()

        if fingerprint not in GOOGLE_ROOT_SHA256:
            continue

        ensure(
            certificate.subject == certificate.issuer,
            "Root issuer mismatch"
        )

        certificate.verify_directly_issued_by(certificate)

        ensure(
            certificate.extensions.get_extension_for_class(
                x509.BasicConstraints
            ).value.ca,
            "Invalid root CA constraint"
        )

        roots[fingerprint] = certificate

    ensure(bool(roots), "No pinned Google root available")

    return roots

def load_revocation_status():
    data = fetch_json(
        STATUS_URL,
        32 * 1024 * 1024
    )

    ensure(isinstance(data, dict), "Invalid status object")

    entries = data.get("entries")

    ensure(
        isinstance(entries, dict) and bool(entries),
        "Missing revocation entries"
    )

    normalized = set()

    for serial, entry in entries.items():

        ensure(
            isinstance(serial, str)
            and 1 <= len(serial) <= 128
            and all(
                c in "0123456789abcdefABCDEF"
                for c in serial
            ),
            "Invalid revocation serial"
        )

        ensure(
            isinstance(entry, dict)
            and isinstance(entry.get("status"), str),
            "Invalid revocation record"
        )

        number = int(serial, 16)

        ensure(
            number not in normalized,
            "Duplicate revocation serial"
        )

        normalized.add(number)

    # Any listed certificate is rejected, including
    # suspended or unknown status values.
    return frozenset(normalized)

def check_revocation(chain, revoked_serials):
    ensure(
        isinstance(revoked_serials, frozenset)
        and bool(revoked_serials),
        "Revocation status unavailable"
    )

    for certificate in chain:
        ensure(
            certificate.serial_number not in revoked_serials,
            "Certificate listed in revocation status"
        )

def decode_chain(chain_der):
    ensure(
        isinstance(chain_der, (list, tuple))
        and 2 <= len(chain_der) <= MAX_CHAIN,
        "Invalid certificate chain length"
    )

    certificates = []
    fingerprints = set()

    for raw in chain_der:

        ensure(
            isinstance(raw, bytes)
            and 0 < len(raw) <= MAX_CERTIFICATE_BYTES,
            "Invalid certificate size"
        )

        certificate = x509.load_der_x509_certificate(raw)

        ensure(
            certificate.public_bytes(Encoding.DER) == raw,
            "Noncanonical certificate encoding"
        )

        fingerprint = certificate.fingerprint(hashes.SHA256())

        ensure(
            fingerprint not in fingerprints,
            "Duplicate certificate"
        )

        fingerprints.add(fingerprint)
        certificates.append(certificate)

    return certificates

def verify_chain(chain, roots, *, now):
    ensure(
        isinstance(now, datetime)
        and now.tzinfo is not None,
        "Invalid verification time"
    )

    root = chain[-1]

    fingerprint = root.fingerprint(
        hashes.SHA256()
    ).hex().upper()

    ensure(
        fingerprint in GOOGLE_ROOT_SHA256,
        "Untrusted attestation root"
    )

    ensure(
        fingerprint in roots,
        "Root not in approved trust store"
    )

    ensure(
        root.public_bytes(Encoding.DER) ==
        roots[fingerprint].public_bytes(Encoding.DER),
        "Trust anchor mismatch"
    )

    supported_critical = {
        "2.5.29.15",  # KeyUsage
        "2.5.29.19",  # BasicConstraints
    }

    for index, certificate in enumerate(chain):

        ensure(
            certificate.not_valid_before_utc <= now
            <= certificate.not_valid_after_utc,
            "Certificate expired or not yet valid"
        )

        ensure(
            certificate.signature_hash_algorithm.name
            in ("sha256", "sha384", "sha512"),
            "Unsupported certificate signature hash"
        )

        key = certificate.public_key()

        ensure(
            (
                isinstance(key, ec.EllipticCurvePublicKey)
                and key.curve.name in (
                    "secp256r1", "secp384r1", "secp521r1"
                )
            )
            or (
                isinstance(key, rsa.RSAPublicKey)
                and key.key_size >= 2048
            ),
            "Unsupported certificate public key"
        )

        for extension in certificate.extensions:
            ensure(
                not extension.critical
                or extension.oid.dotted_string
                in supported_critical,
                "Unsupported critical certificate extension"
            )

        if index == 0:

            try:
                constraints = (
                    certificate.extensions
                    .get_extension_for_class(
                        x509.BasicConstraints
                    ).value
                )

                ensure(
                    not constraints.ca,
                    "Leaf certificate is a CA"
                )

            except x509.ExtensionNotFound:
                pass

            usage = (
                certificate.extensions
                .get_extension_for_class(
                    x509.KeyUsage
                ).value
            )

            ensure(
                usage.digital_signature
                and not usage.key_cert_sign,
                "Invalid leaf key usage"
            )

        else:

            constraints = (
                certificate.extensions
                .get_extension_for_class(
                    x509.BasicConstraints
                ).value
            )

            ensure(
                constraints.ca,
                "Issuer is not a CA"
            )

            usage = (
                certificate.extensions
                .get_extension_for_class(
                    x509.KeyUsage
                ).value
            )

            ensure(
                usage.key_cert_sign,
                "Issuer cannot sign certificates"
            )

            if constraints.path_length is not None:

                subordinate_cas = sum(
                    1 for item in chain[1:index]
                    if item.subject != item.issuer
                )

                ensure(
                    subordinate_cas <= constraints.path_length,
                    "Certificate path length exceeded"
                )

        if index + 1 < len(chain):

            issuer = chain[index + 1]

            certificate.verify_directly_issued_by(
                issuer
            )

            # Check authority/subject key identifiers
            # when both are present.
            try:
                authority = (
                    certificate.extensions
                    .get_extension_for_class(
                        x509.AuthorityKeyIdentifier
                    ).value.key_identifier
                )

                subject = (
                    issuer.extensions
                    .get_extension_for_class(
                        x509.SubjectKeyIdentifier
                    ).value.digest
                )

                if authority is not None:
                    ensure(
                        authority == subject,
                        "Issuer key identifier mismatch"
                    )

            except x509.ExtensionNotFound:
                pass

    root.verify_directly_issued_by(root)

def verify_evidence(
    *,
    chain_der,
    public_key_der,
    nonce,
    expected_package,
    expected_signer_sha256,
):
    """Standalone online verification.

    Raises on any failure.
    Does not activate a terminal.
    """

    ensure(
        isinstance(public_key_der, bytes)
        and 0 < len(public_key_der) <= 512,
        "Invalid public key encoding"
    )

    key = load_der_public_key(public_key_der)

    ensure(
        isinstance(key, ec.EllipticCurvePublicKey)
        and isinstance(key.curve, ec.SECP256R1),
        "Terminal public key must be P-256"
    )

    ensure(
        key.public_bytes(
            Encoding.DER,
            PublicFormat.SubjectPublicKeyInfo
        ) == public_key_der,
        "Noncanonical terminal public key"
    )

    chain = decode_chain(chain_der)

    roots = load_google_roots()

    revoked = load_revocation_status()

    verify_chain(
        chain,
        roots,
        now=datetime.now(timezone.utc)
    )

    check_revocation(chain, revoked)

    leaf = chain[0]

    ensure(
        hmac.compare_digest(
            leaf.public_key().public_bytes(
                Encoding.DER,
                PublicFormat.SubjectPublicKeyInfo
            ),
            public_key_der
        ),
        "Attestation public key mismatch"
    )

    # This version supports only the observed profile:
    # exactly one attestation extension on the leaf.
    locations = []

    for index, certificate in enumerate(chain):
        try:
            certificate.extensions.get_extension_for_oid(
                ATTESTATION_OID
            )
            locations.append(index)
        except x509.ExtensionNotFound:
            pass

    ensure(
        locations == [0],
        "Unexpected attestation extension placement"
    )

    extension = (
        leaf.extensions.get_extension_for_oid(
            ATTESTATION_OID
        ).value
    )

    ensure(
        isinstance(extension, x509.UnrecognizedExtension),
        "Unexpected attestation extension format"
    )

    return verify_attestation_extension(
        extension.value,
        nonce=nonce,
        expected_package=expected_package,
        expected_signer_sha256=expected_signer_sha256
    )
'''

installed = False

try:
    print()
    print("1. PROTECTED CHECKPOINTS")
    print("=" * 80)

    require(
        not target.exists(),
        "New validator target available"
    )

    for relative, expected in checkpoints.items():

        actual = hashlib.sha256(
            (root / relative).read_bytes()
        ).hexdigest().upper()

        require(
            actual == expected,
            "Protected: " + relative
        )

    ast.parse(source)
    compile(source, str(target), "exec")

    require(True, "Validator Python syntax")

    with tempfile.TemporaryDirectory(
        prefix="wccr_attestation_test_"
    ) as temporary:

        staged = Path(temporary) / target.name

        staged.write_text(
            source,
            encoding="utf-8"
        )

        spec = importlib.util.spec_from_file_location(
            "wccr_attestation_candidate",
            staged
        )

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        require(True, "Isolated validator import")

        print()
        print("2. REAL TCL ATTESTATION EXTENSION")
        print("=" * 80)

        # Public attestation extension captured in
        # successful STEP 2.17C.
        extension = bytes.fromhex(
            "30820134020200C80A0101020200C80A0101"
            "0420561310C3F8020057B2B5668609A1D5C97F659E28C11886AA5C0761B841DAA5AC"
            "04003059BF853D08020601A23D9F8BD1"
            "BF85454904473045311F301D0418636F6D2E776363722E66696E6765727072696E7474657374"
            "02010B31220420895AE2A241973153BD024A3F5707BED818E7B7BD2A5612646573BBB7D9D93ACA"
            "3081A4A1083106020103020102A203020103A30402020100"
            "A5053103020104AA03020101BF8377020500BF853E03020100"
            "BF85404C304A0420DE149BF860F9D3EC1E9C54D5022F0C1654A46AA0E335A804432C3018A49A9010"
            "0101FF0A0100042037B68837B424F15AEACD00D1AC2AC9B97D46974CF86207EB3343C9B99033BE3E"
            "BF85410502030249F0BF8542050203031772"
            "BF854E0602040135288DBF854F0602040134D879"
        )

        nonce = bytes.fromhex(
            "561310C3F8020057B2B5668609A1D5C97F659E28C11886AA5C0761B841DAA5AC"
        )

        signer = bytes.fromhex(
            "895AE2A241973153BD024A3F5707BED818E7B7BD2A5612646573BBB7D9D93ACA"
        )

        policy = {
            "nonce": nonce,
            "expected_package":
                "com.wccr.fingerprinttest",
            "expected_signer_sha256": signer,
        }

        result = module.verify_attestation_extension(
            extension,
            **policy
        )

        require(
            result["attestation_level"] == "tee",
            "Real TCL hardware attestation parsed"
        )

        require(
            result["keymint_level"] == "tee",
            "Real TCL KeyMint security level"
        )

        require(
            result["device_locked"] is True,
            "Real TCL bootloader locked"
        )

        require(
            result["verified_boot"] is True,
            "Real TCL Verified Boot"
        )

        require(
            result["package_version"] == 11,
            "Real TCL application version"
        )

        print(
            json.dumps(
                result,
                indent=2,
                sort_keys=True
            )
        )

        print()
        print("3. NEGATIVE ATTESTATION TESTS")
        print("=" * 80)

        def rejected(label, function):

            try:
                function()
            except (
                module.AttestationRejected,
                ValueError,
                TypeError
            ) as error:

                print(
                    "PASS: " + label +
                    " rejected: " + str(error)
                )

                return

            raise RuntimeError(
                "Unexpected acceptance: " + label
            )

        def test_extension(raw=extension, **overrides):

            arguments = dict(policy)
            arguments.update(overrides)

            return module.verify_attestation_extension(
                raw,
                **arguments
            )

        rejected(
            "Wrong server challenge",
            lambda: test_extension(nonce=b"\x00" * 32)
        )

        rejected(
            "Wrong application package",
            lambda: test_extension(
                expected_package="com.fake.terminal"
            )
        )

        rejected(
            "Wrong APK signing certificate",
            lambda: test_extension(
                expected_signer_sha256=b"\x00" * 32
            )
        )

        rejected(
            "Missing signer policy",
            lambda: test_extension(
                expected_signer_sha256=b""
            )
        )

        rejected(
            "Truncated ASN.1",
            lambda: test_extension(extension[:-1])
        )

        rejected(
            "Trailing ASN.1 data",
            lambda: test_extension(extension + b"\x00")
        )

        rejected(
            "Empty extension",
            lambda: test_extension(b"")
        )

        def replace_once(raw, old, new):

            require(
                raw.count(old) == 1,
                "Unique mutation target"
            )

            return raw.replace(old, new, 1)

        unlocked = replace_once(
            extension,
            bytes.fromhex("0101FF0A0100"),
            bytes.fromhex("0101000A0100")
        )

        rejected(
            "Unlocked bootloader",
            lambda: test_extension(unlocked)
        )

        unverified = replace_once(
            extension,
            bytes.fromhex("0101FF0A0100"),
            bytes.fromhex("0101FF0A0102")
        )

        rejected(
            "Unverified boot",
            lambda: test_extension(unverified)
        )

        software = replace_once(
            extension,
            bytes.fromhex(
                "020200C80A0101020200C80A0101"
            ),
            bytes.fromhex(
                "020200C80A0100020200C80A0101"
            )
        )

        rejected(
            "Software attestation",
            lambda: test_extension(software)
        )

        imported = replace_once(
            extension,
            bytes.fromhex("BF853E03020100"),
            bytes.fromhex("BF853E03020102")
        )

        rejected(
            "Imported key",
            lambda: test_extension(imported)
        )

        wrong_curve = replace_once(
            extension,
            bytes.fromhex("AA03020101"),
            bytes.fromhex("AA03020102")
        )

        rejected(
            "Wrong EC curve",
            lambda: test_extension(wrong_curve)
        )

        print()
        print("4. LIVE GOOGLE TRUST MATERIAL")
        print("=" * 80)

        roots = module.load_google_roots()

        require(
            "6D9DB4CE6C5C0B293166D08986E05774A8776CEB525D9E4329520DE12BA4BCC0"
            in roots,
            "Pinned TCL Google root available"
        )

        print("APPROVED ROOT COUNT:", len(roots))

        revoked = module.load_revocation_status()

        print("REVOCATION ENTRY COUNT:", len(revoked))

        probe_serials = (
            "01",
            "D26EFCE5974CF57F798D2079F6774DF1",
            "59C8295D36E57369F67FA3602B44995ED65E55",
            "F2C2FE02DFCDD01181E4A3E6B369A28C",
            "84A9D0297B0EB58AE7FF0E80DE760605"
        )

        require(
            all(
                int(serial, 16) not in revoked
                for serial in probe_serials
            ),
            "Real probe serials not listed"
        )

        class SerialProbe:
            serial_number = 123456789

        rejected(
            "Revoked certificate",
            lambda: module.check_revocation(
                [SerialProbe()],
                frozenset({123456789})
            )
        )

        rejected(
            "Unavailable revocation status",
            lambda: module.check_revocation(
                [SerialProbe()],
                None
            )
        )

        print()
        print("5. UNTRUSTED CERTIFICATE TEST")
        print("=" * 80)

        from cryptography import x509
        from cryptography.x509.oid import NameOID
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.serialization import Encoding
        from datetime import timedelta

        key = ec.generate_private_key(ec.SECP256R1())

        name = x509.Name([
            x509.NameAttribute(
                NameOID.COMMON_NAME,
                "Untrusted WCCR Test CA"
            )
        ])

        now = datetime.now(timezone.utc)

        fake = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(days=1))
            .not_valid_after(now + timedelta(days=1))
            .add_extension(
                x509.BasicConstraints(
                    ca=True,
                    path_length=None
                ),
                critical=True
            )
            .sign(key, hashes.SHA256())
        )

        rejected(
            "Untrusted self-signed root",
            lambda: module.verify_chain(
                [fake],
                roots,
                now=now
            )
        )

        rejected(
            "Duplicate certificate",
            lambda: module.decode_chain([
                fake.public_bytes(Encoding.DER),
                fake.public_bytes(Encoding.DER)
            ])
        )

        rejected(
            "Malformed certificate",
            lambda: module.decode_chain([
                b"invalid",
                b"invalid"
            ])
        )

        rejected(
            "Empty certificate chain",
            lambda: module.decode_chain([])
        )

        print()
        print("6. SAFE INSTALLATION")
        print("=" * 80)

        for relative, expected in checkpoints.items():

            require(
                hashlib.sha256(
                    (root / relative).read_bytes()
                ).hexdigest().upper() == expected,
                "Unchanged before install: " + relative
            )

        require(
            not target.exists(),
            "Target still absent"
        )

        stamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        backup = (
            root / "_patch_backups" /
            ("terminal_attestation_v1_" + stamp)
        )

        backup.mkdir(
            parents=True,
            exist_ok=False
        )

        candidate = source.encode("utf-8")

        staged_copy = backup / target.name
        staged_copy.write_bytes(candidate)

        expected_hash = hashlib.sha256(
            candidate
        ).hexdigest().upper()

        require(
            hashlib.sha256(
                staged_copy.read_bytes()
            ).hexdigest().upper() == expected_hash,
            "Staged candidate backup verified"
        )

        # Exclusive creation: never overwrite an
        # existing production module.
        with target.open("xb") as stream:

            installed = True

            stream.write(candidate)
            stream.flush()
            os.fsync(stream.fileno())

        require(
            hashlib.sha256(
                target.read_bytes()
            ).hexdigest().upper() == expected_hash,
            "Installed validator verified"
        )

        ast.parse(
            target.read_text(encoding="utf-8")
        )

        require(True, "Installed validator syntax")

        for relative, expected in checkpoints.items():

            require(
                hashlib.sha256(
                    (root / relative).read_bytes()
                ).hexdigest().upper() == expected,
                "Protected after install: " + relative
            )

        print("BACKUP:", backup)
        print("INSTALLED:", target)
        print("SHA256:", expected_hash)

    print()
    print("VALIDATOR MODULE INSTALLED: YES")
    print("REAL ASN1 EXTENSION TEST: PASS")
    print("NEGATIVE SECURITY TESTS: PASS")
    print("LIVE GOOGLE ROOT CHECK: PASS")
    print("LIVE REVOCATION CHECK: PASS")
    print("FULL REAL CERTIFICATE CHAIN TEST: PENDING")
    print("PRODUCTION APK TRUST: NOT CONFIGURED")
    print("ACTIVATION SERVICE INTEGRATED: NO")
    print("SERVER DEVICE TRUST: DISABLED")
    print("DATABASE MODIFIED: NO")
    print("SERVER RESTART REQUIRED: NO")
    print("RESULT: PASS")

except Exception:

    traceback.print_exc()

    if installed:

        try:
            target.unlink()

            print(
                "PASS: Failed new installation rolled back"
            )

        except Exception:
            traceback.print_exc()
            print("ERROR: Manual rollback required")

    print("RESULT: FAIL")
    sys.exit(1)
'@

    $pushed = $false
    $success = $false

    $lines = New-Object 'System.Collections.Generic.List[string]'

    try {
        Push-Location $root
        $pushed = $true

        $previous = $ErrorActionPreference

        try {
            $ErrorActionPreference = "Continue"

            $output = $code | & $python -B - 2>&1
            $exitCode = $LASTEXITCODE
        }
        finally {
            $ErrorActionPreference = $previous
        }

        foreach ($entry in $output) {
            $lines.Add([string]$entry)
        }

        if (
            $exitCode -ne 0 -or
            ($lines -join "`n") -notmatch "(?m)^RESULT: PASS\s*$"
        ) {
            throw "Validator installation or test failed"
        }

        $success = $true
    }
    catch {
        $lines.Add("ERROR: " + $_.Exception.Message)
        $lines.Add("RESULT: FAIL")
    }
    finally {

        if ($pushed) {
            Pop-Location
        }

        [System.IO.File]::WriteAllLines(
            $report,
            $lines.ToArray(),
            $utf8
        )
    }

    if ($success) {
        Write-Host "RESULT: PASS" -ForegroundColor Green
    }
    else {
        Write-Host "RESULT: FAIL" -ForegroundColor Red
    }

    Write-Host "REPORT: $report" -ForegroundColor Cyan
}