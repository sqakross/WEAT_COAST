
"""WCCR terminal activation gateway security V1.

Staged component. No HTTP routes or database access.

Provides strict wire-format parsing and process-local
admission control. Persistent distributed rate limiting
must be installed before public endpoint activation.

Never trust IP addresses or terminal identity supplied
by an untrusted forwarding header or JSON field.
"""

import ipaddress
import json
import re
import threading
import time
import uuid

from collections import deque
from contextlib import contextmanager

from services.terminal_device_trust_v1 import (
    normalize_evidence,
)

MAX_BODY_BYTES = 131072
MAX_CHALLENGE_BODY_BYTES = 1024
MAX_CERTIFICATE_BYTES = 16384
MAX_CHAIN_BYTES = 49152
MAX_CERTIFICATES = 10

RATE_WINDOW_SECONDS = 60
IP_REQUEST_LIMIT = 20
TERMINAL_REQUEST_LIMIT = 10
GLOBAL_REQUEST_LIMIT = 120
MAX_RATE_IDENTITIES = 4096

MAX_PARALLEL_ACTIVATIONS = 2

HEX_PATTERN = re.compile(r"[0-9A-Fa-f]+", re.ASCII)
UID_PATTERN = re.compile(r"[A-Z0-9_-]{1,64}", re.ASCII)
CODE_PATTERN = re.compile(r"[0-9]{8}", re.ASCII)
MAC_PATTERN = re.compile(
    r"(?:[0-9A-F]{2}:){5}[0-9A-F]{2}",
    re.ASCII
)


class GatewayRejected(ValueError):
    pass


class GatewayRateLimited(GatewayRejected):
    pass


class GatewayBusy(GatewayRejected):
    pass


def ensure(condition, message):
    if not condition:
        raise GatewayRejected(message)


def reject_constant(value):
    raise GatewayRejected("Invalid JSON constant")


def unique_object(pairs):
    result = {}

    for key, value in pairs:

        ensure(
            key not in result,
            "Duplicate JSON field"
        )

        result[key] = value

    return result


def decode_json(raw, *, max_bytes):

    ensure(
        type(raw) is bytes
        and 1 <= len(raw) <= max_bytes,
        "Invalid request size"
    )

    try:

        result = json.loads(
            raw.decode("utf-8", errors="strict"),
            object_pairs_hook=unique_object,
            parse_constant=reject_constant
        )

    except GatewayRejected:
        raise

    except (
        UnicodeError,
        ValueError,
        RecursionError
    ) as exc:

        raise GatewayRejected(
            "Invalid JSON request"
        ) from exc

    ensure(
        type(result) is dict,
        "Invalid JSON object"
    )

    return result


def exact_fields(value, expected):

    ensure(
        type(value) is dict
        and set(value) == set(expected),
        "Unexpected request fields"
    )


def terminal_identity(value):

    ensure(
        type(value) is str
        and UID_PATTERN.fullmatch(value) is not None,
        "Invalid terminal identity"
    )

    return value


def scanner_identity(value):

    ensure(
        type(value) is str
        and MAC_PATTERN.fullmatch(value) is not None,
        "Invalid scanner identity"
    )

    return value


def activation_identity(value):

    ensure(
        type(value) is str
        and len(value) == 36,
        "Invalid activation identity"
    )

    try:
        parsed = uuid.UUID(value)

    except ValueError as exc:

        raise GatewayRejected(
            "Invalid activation identity"
        ) from exc

    ensure(
        parsed.version == 4
        and str(parsed) == value,
        "Invalid activation identity"
    )

    return value


def activation_code(value):

    ensure(
        type(value) is str
        and CODE_PATTERN.fullmatch(value) is not None,
        "Invalid activation code"
    )

    return value


def binary_hex(value, *, max_bytes):

    ensure(
        type(value) is str
        and 2 <= len(value) <= max_bytes * 2
        and len(value) % 2 == 0
        and HEX_PATTERN.fullmatch(value) is not None,
        "Invalid binary encoding"
    )

    return bytes.fromhex(value)


def parse_challenge_request(raw):

    value = decode_json(
        raw,
        max_bytes=MAX_CHALLENGE_BODY_BYTES
    )

    exact_fields(
        value,
        {"terminal_uid", "code"}
    )

    return {
        "terminal_uid": terminal_identity(
            value["terminal_uid"]
        ),
        "code": activation_code(value["code"])
    }


def parse_complete_request(raw):

    value = decode_json(
        raw,
        max_bytes=MAX_BODY_BYTES
    )

    exact_fields(
        value,
        {
            "activation_id",
            "code",
            "terminal_uid",
            "scanner_uid",
            "public_key_hex",
            "signature_hex",
            "certificate_chain_hex"
        }
    )

    certificates = value["certificate_chain_hex"]

    ensure(
        type(certificates) is list
        and 2 <= len(certificates) <= MAX_CERTIFICATES,
        "Invalid certificate count"
    )

    chain = tuple(
        binary_hex(
            certificate,
            max_bytes=MAX_CERTIFICATE_BYTES
        )
        for certificate in certificates
    )

    ensure(
        sum(map(len, chain)) <= MAX_CHAIN_BYTES,
        "Certificate chain too large"
    )

    try:

        chain = tuple(
            normalize_evidence(
                {"chain_der": chain}
            )
        )

    except ValueError as exc:

        raise GatewayRejected(
            "Invalid certificate evidence"
        ) from exc

    return {
        "activation_id": activation_identity(
            value["activation_id"]
        ),
        "code": activation_code(
            value["code"]
        ),
        "terminal_uid": terminal_identity(
            value["terminal_uid"]
        ),
        "scanner_uid": scanner_identity(
            value["scanner_uid"]
        ),
        "public_key_der": binary_hex(
            value["public_key_hex"],
            max_bytes=512
        ),
        "signature_der": binary_hex(
            value["signature_hex"],
            max_bytes=256
        ),
        "trust_evidence": {
            "chain_der": chain
        }
    }


def canonical_ip(value):

    ensure(
        type(value) is str
        and 1 <= len(value) <= 64
        and "%" not in value,
        "Invalid peer address"
    )

    try:
        address = ipaddress.ip_address(value)

    except ValueError as exc:

        raise GatewayRejected(
            "Invalid peer address"
        ) from exc

    if (
        isinstance(address, ipaddress.IPv6Address)
        and address.ipv4_mapped is not None
    ):
        address = address.ipv4_mapped

    return str(address)


class ActivationAdmission:

    """Process-local admission guard.

    A single shared instance must serve all terminal
    activation requests in a worker process.
    """

    def __init__(self, *, clock=None):

        self._clock = (
            clock if clock is not None
            else time.monotonic
        )

        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(
            MAX_PARALLEL_ACTIVATIONS
        )

        self._global = deque()
        self._ips = {}
        self._terminals = {}
        self._last_time = None

    @staticmethod
    def _prune(queue, now):

        cutoff = now - RATE_WINDOW_SECONDS

        while queue and queue[0] <= cutoff:
            queue.popleft()

    def _clean(self, buckets, now):

        for identity in list(buckets):

            queue = buckets[identity]

            self._prune(queue, now)

            if not queue:
                del buckets[identity]

    def _now(self):

        now = self._clock()

        ensure(
            type(now) in (int, float)
            and float("-inf") < now < float("inf"),
            "Invalid rate limiter clock"
        )

        ensure(
            self._last_time is None
            or now >= self._last_time,
            "Invalid rate limiter clock"
        )

        self._last_time = now

        return now

    def admit_peer(self, *, peer_ip):

        ip = canonical_ip(peer_ip)

        with self._lock:

            now = self._now()

            self._prune(self._global, now)
            self._clean(self._ips, now)

            if len(self._global) >= GLOBAL_REQUEST_LIMIT:
                raise GatewayRateLimited(
                    "Activation request limit"
                )

            queue = self._ips.get(ip)

            if queue is None:

                if len(self._ips) >= MAX_RATE_IDENTITIES:
                    raise GatewayRateLimited(
                        "Activation request limit"
                    )

                queue = deque()
                self._ips[ip] = queue

            if len(queue) >= IP_REQUEST_LIMIT:
                raise GatewayRateLimited(
                    "Activation request limit"
                )

            queue.append(now)
            self._global.append(now)

    def admit_terminal(self, *, terminal_uid):

        uid = terminal_identity(terminal_uid)

        with self._lock:

            now = self._now()

            self._clean(self._terminals, now)

            queue = self._terminals.get(uid)

            if queue is None:

                if len(self._terminals) >= MAX_RATE_IDENTITIES:
                    raise GatewayRateLimited(
                        "Activation request limit"
                    )

                queue = deque()
                self._terminals[uid] = queue

            if len(queue) >= TERMINAL_REQUEST_LIMIT:
                raise GatewayRateLimited(
                    "Activation request limit"
                )

            queue.append(now)

    @contextmanager
    def activation_slot(self):

        acquired = self._slots.acquire(
            blocking=False
        )

        if not acquired:
            raise GatewayBusy(
                "Activation temporarily unavailable"
            )

        try:
            yield

        finally:
            self._slots.release()
