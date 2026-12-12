
"""WCCR terminal trust policy V1.

Staged component. Disabled by default.
No database access. No activation authorization.
Network attestation must run before a SQLite write transaction.
"""

import re
import hmac

TEST_SIGNER_SHA256 = bytes.fromhex(
    "895AE2A241973153BD024A3F5707BED818E7B7BD2A5612646573BBB7D9D93ACA"
)

TEST_PACKAGE = "com.wccr.fingerprinttest"

MAX_CERTIFICATES = 10
MAX_CERTIFICATE_BYTES = 16384
MAX_CHAIN_BYTES = 131072


class DeviceTrustRejected(ValueError):
    pass


def ensure(condition, message):
    if not condition:
        raise DeviceTrustRejected(message)


class TerminalTrustPolicy:

    __slots__ = (
        "_enabled",
        "_package",
        "_signer",
        "_minimum_version",
    )

    def __init__(
        self,
        *,
        enabled=False,
        package=None,
        signer_sha256=None,
        minimum_version=None
    ):
        ensure(type(enabled) is bool, "Invalid enabled flag")

        self._enabled = enabled
        self._package = None
        self._signer = None
        self._minimum_version = None

        if not enabled:
            ensure(
                package is None
                and signer_sha256 is None
                and minimum_version is None,
                "Disabled policy must not contain trust configuration"
            )
            return

        ensure(
            isinstance(package, str)
            and 3 <= len(package) <= 255
            and re.fullmatch(
                r"[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)+",
                package
            ) is not None,
            "Invalid application package"
        )

        ensure(
            package != TEST_PACKAGE,
            "Test package cannot be trusted in production"
        )

        ensure(
            type(signer_sha256) is bytes
            and len(signer_sha256) == 32,
            "Invalid signing certificate SHA256"
        )

        ensure(
            not hmac.compare_digest(
                signer_sha256,
                TEST_SIGNER_SHA256
            ),
            "Test APK signer cannot be trusted in production"
        )

        ensure(
            signer_sha256 != b"\x00" * 32,
            "Empty signing certificate digest"
        )

        ensure(
            type(minimum_version) is int
            and 1 <= minimum_version <= 2147483647,
            "Invalid minimum application version"
        )

        self._package = package
        self._signer = signer_sha256
        self._minimum_version = minimum_version

    @property
    def enabled(self):
        return self._enabled

    @property
    def package(self):
        return self._package

    @property
    def signer_sha256(self):
        return self._signer

    @property
    def minimum_version(self):
        return self._minimum_version


# WCCR_PRODUCTION_TRUST_RUNTIME_V1

def _production_trust_config_path():
    from pathlib import Path

    return (
        Path(__file__).resolve().parent.parent
        / "instance"
        / "terminal_security"
        / "production_trust_v1.json"
    )


def _trust_unique_pairs(pairs):
    result = {}

    for key, value in pairs:
        ensure(
            key not in result,
            "Duplicate trust configuration field"
        )
        result[key] = value

    return result


def _trust_reject_constant(value):
    raise DeviceTrustRejected(
        "Invalid trust configuration constant"
    )


def _parse_production_trust_config(raw):
    import json

    ensure(
        type(raw) is bytes and 1 <= len(raw) <= 4096,
        "Invalid trust configuration size"
    )

    data = json.loads(
        raw.decode("utf-8", errors="strict"),
        object_pairs_hook=_trust_unique_pairs,
        parse_constant=_trust_reject_constant
    )

    ensure(
        type(data) is dict,
        "Invalid trust configuration object"
    )

    ensure(
        set(data) == {
            "schema_version",
            "enabled",
            "package",
            "signer_sha256",
            "minimum_version",
        },
        "Unexpected trust configuration fields"
    )

    ensure(
        type(data["schema_version"]) is int
        and data["schema_version"] == 1,
        "Unsupported trust configuration schema"
    )

    ensure(
        type(data["enabled"]) is bool,
        "Invalid trust configuration enabled flag"
    )

    ensure(
        data["package"] == "com.wccr.mytime.terminal",
        "Unapproved production package"
    )

    ensure(
        data["signer_sha256"] ==
        "6C5A14FF8EC6891E9800873647317B1AFE5"
        "B704C070EE9D372E7C19DF809909A",
        "Unapproved production signer"
    )

    ensure(
        type(data["minimum_version"]) is int
        and data["minimum_version"] == 3,
        "Unapproved minimum application version"
    )

    # WCCR_PRODUCTION_TRUST_RELEASE_V2
    # The protected configuration controls availability.
    # Package, signer and minimum build remain pinned.

    return dict(data)


def _read_production_trust_config(path):
    import os
    import stat

    path = path.absolute()

    # Reject junctions, symlinks and other reparse points
    # throughout the configuration path.

    for item in (path,) + tuple(path.parents):

        info = os.lstat(str(item))

        ensure(
            not stat.S_ISLNK(info.st_mode),
            "Trust configuration symlink prohibited"
        )

        attributes = getattr(
            info,
            "st_file_attributes",
            0
        )

        ensure(
            not (
                attributes &
                getattr(
                    stat,
                    "FILE_ATTRIBUTE_REPARSE_POINT",
                    0x400
                )
            ),
            "Trust configuration reparse point prohibited"
        )

    before = os.lstat(str(path))

    ensure(
        stat.S_ISREG(before.st_mode),
        "Trust configuration must be a regular file"
    )

    ensure(
        1 <= before.st_size <= 4096,
        "Invalid trust configuration file size"
    )

    with path.open("rb") as stream:

        opened = os.fstat(stream.fileno())

        ensure(
            os.path.samestat(before, opened),
            "Trust configuration changed before opening"
        )

        raw = stream.read(4097)

        finished = os.fstat(stream.fileno())

    after = os.lstat(str(path))

    ensure(
        os.path.samestat(opened, finished)
        and os.path.samestat(opened, after),
        "Trust configuration replaced during read"
    )

    ensure(
        before.st_size == opened.st_size
        == finished.st_size == after.st_size == len(raw)
        and before.st_mtime_ns == opened.st_mtime_ns
        == finished.st_mtime_ns == after.st_mtime_ns,
        "Trust configuration modified during read"
    )

    return _parse_production_trust_config(raw)


def production_policy():
    import logging

    try:
        data = _read_production_trust_config(
            _production_trust_config_path()
        )

        if data["enabled"] is not True:
            return TerminalTrustPolicy()

        return TerminalTrustPolicy(
            enabled=True,
            package=data["package"],
            signer_sha256=bytes.fromhex(
                data["signer_sha256"]
            ),
            minimum_version=data["minimum_version"]
        )

    except Exception:
        logging.getLogger(__name__).warning(
            "WCCR terminal trust configuration rejected; "
            "production activation remains disabled"
        )

        return TerminalTrustPolicy()

# END_WCCR_PRODUCTION_TRUST_RUNTIME_V1


def normalize_evidence(evidence):

    ensure(
        type(evidence) is dict,
        "Invalid evidence object"
    )

    ensure(
        set(evidence) == {"chain_der"},
        "Unexpected evidence fields"
    )

    chain = evidence["chain_der"]

    ensure(
        type(chain) in (list, tuple)
        and 2 <= len(chain) <= MAX_CERTIFICATES,
        "Invalid certificate count"
    )

    result = []

    for certificate in chain:

        ensure(
            type(certificate) is bytes
            and 1 <= len(certificate) <= MAX_CERTIFICATE_BYTES,
            "Invalid certificate encoding or size"
        )

        result.append(certificate)

    ensure(
        sum(map(len, result)) <= MAX_CHAIN_BYTES,
        "Certificate chain too large"
    )

    ensure(
        len(set(result)) == len(result),
        "Duplicate certificate"
    )

    return tuple(result)


def verify_terminal_evidence(
    *,
    policy,
    terminal_id,
    public_key_der,
    nonce,
    evidence
):
    """Verify evidence outside the activation write transaction.

    Returns verified metadata, not permission to activate.
    Caller must separately enforce challenge freshness, one-time
    consumption, proof of possession and atomic activation.
    """

    ensure(
        type(policy) is TerminalTrustPolicy,
        "Invalid server trust policy"
    )

    ensure(
        policy.enabled is True,
        "Production device trust disabled"
    )

    ensure(
        type(terminal_id) is int
        and terminal_id > 0,
        "Invalid terminal identity"
    )

    ensure(
        type(nonce) is bytes
        and len(nonce) == 32,
        "Invalid server challenge"
    )

    ensure(
        type(public_key_der) is bytes
        and 1 <= len(public_key_der) <= 512,
        "Invalid public key encoding"
    )

    chain = normalize_evidence(evidence)

    from services.terminal_attestation_v1 import verify_evidence

    result = verify_evidence(
        chain_der=chain,
        public_key_der=public_key_der,
        nonce=nonce,
        expected_package=policy.package,
        expected_signer_sha256=policy.signer_sha256
    )

    ensure(
        type(result) is dict,
        "Invalid validator response"
    )

    ensure(
        result.get("attestation_level") in ("tee", "strongbox")
        and result.get("keymint_level") in ("tee", "strongbox"),
        "Hardware security required"
    )

    ensure(
        result.get("device_locked") is True
        and result.get("verified_boot") is True,
        "Verified locked device required"
    )

    ensure(
        result.get("package") == policy.package,
        "Verified application package mismatch"
    )

    ensure(
        result.get("signer_sha256") ==
        policy.signer_sha256.hex().upper(),
        "Verified signing certificate mismatch"
    )

    version = result.get("package_version")

    ensure(
        type(version) is int
        and version >= policy.minimum_version,
        "Application version below policy minimum"
    )

    return dict(result)
