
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


def production_policy():
    # Intentionally disabled.
    # Future configuration must come from trusted server settings.
    # Never accept package or signer policy from the Android request.
    return TerminalTrustPolicy()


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
