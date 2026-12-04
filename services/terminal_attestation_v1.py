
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
