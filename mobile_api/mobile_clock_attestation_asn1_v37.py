"""WCCR V37 Android Key Attestation ASN.1 parser.

Staged parser only. Does not establish certificate trust.
Never authorizes device enrollment or attendance.
"""

MAX_DER = 32768


class AttestationASN1Error(ValueError):
    pass


def der_length(n):
    if n < 0:
        raise ValueError("Negative DER length")
    if n < 128:
        return bytes([n])
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([128 | len(raw)]) + raw


def context_tag(n):
    if not isinstance(n, int) or n < 0:
        raise ValueError("Invalid context tag")
    if n < 31:
        return bytes([0xA0 | n])

    groups = []
    while n:
        groups.insert(0, n & 127)
        n >>= 7

    for i in range(len(groups) - 1):
        groups[i] |= 128

    return bytes([0xBF] + groups)


def explicit(n, value):
    return context_tag(n) + der_length(len(value)) + value


def tlv(data, pos=0):
    if not isinstance(data, bytes) or pos < 0 or pos >= len(data):
        raise AttestationASN1Error("Truncated DER")

    first = data[pos]
    pos += 1

    cls = first >> 6
    constructed = bool(first & 0x20)
    tag = first & 31

    if tag == 31:
        tag = 0
        count = 0

        while True:
            if pos >= len(data) or count >= 5:
                raise AttestationASN1Error("Invalid high tag")

            b = data[pos]
            pos += 1
            count += 1

            if count == 1 and (b & 127) == 0:
                raise AttestationASN1Error("Nonminimal high tag")

            tag = (tag << 7) | (b & 127)

            if not (b & 128):
                break

        if tag < 31:
            raise AttestationASN1Error("Nonminimal tag")

    if pos >= len(data):
        raise AttestationASN1Error("Missing length")

    n = data[pos]
    pos += 1

    if n & 128:
        count = n & 127

        if count == 0 or count > 4 or pos + count > len(data):
            raise AttestationASN1Error("Invalid length")

        if data[pos] == 0:
            raise AttestationASN1Error("Nonminimal length")

        n = int.from_bytes(data[pos:pos + count], "big")
        pos += count

        if n < 128:
            raise AttestationASN1Error("Nonminimal length")

    end = pos + n

    if end > len(data):
        raise AttestationASN1Error("Truncated DER value")

    return cls, constructed, tag, data[pos:end], end


def children(data):
    result = []
    pos = 0

    while pos < len(data):
        item = tlv(data, pos)
        result.append(item[:4])
        pos = item[4]

    return result


def content(item, tag, constructed=False):
    if item[:3] != (0, constructed, tag):
        raise AttestationASN1Error("Unexpected ASN.1 type")
    return item[3]


def number(item, tag=2):
    raw = content(item, tag)

    if not raw:
        raise AttestationASN1Error("Empty integer")

    if len(raw) > 1:
        if raw[0] == 0 and not (raw[1] & 128):
            raise AttestationASN1Error("Nonminimal integer")
        if raw[0] == 255 and raw[1] & 128:
            raise AttestationASN1Error("Nonminimal integer")

    value = int.from_bytes(raw, "big", signed=True)

    if value < 0:
        raise AttestationASN1Error("Negative integer")

    return value


def auth_list(item):
    result = {}

    for field in children(content(item, 16, True)):
        cls, constructed, tag, raw = field

        if cls != 2 or not constructed or tag in result:
            raise AttestationASN1Error("Invalid authorization tag")

        inner = children(raw)

        if len(inner) != 1:
            raise AttestationASN1Error("Invalid explicit value")

        result[tag] = inner[0]

    return result


def tag_number(tags, tag):
    if tag not in tags:
        return None
    return number(tags[tag])


def tag_set(tags, tag):
    if tag not in tags:
        return None

    raw = content(tags[tag], 17, True)
    entries = children(raw)

    encoded = []
    pos = 0

    while pos < len(raw):
        item = tlv(raw, pos)
        encoded.append(raw[pos:item[4]])
        pos = item[4]

    if encoded != sorted(encoded):
        raise AttestationASN1Error("Noncanonical SET ordering")

    values = [number(item) for item in entries]

    if len(values) != len(set(values)):
        raise AttestationASN1Error("Duplicate SET value")

    return set(values)


def root_of_trust(item):
    fields = children(content(item, 16, True))

    if len(fields) not in (3, 4):
        raise AttestationASN1Error("Invalid RootOfTrust")

    boot_key = content(fields[0], 4)

    if not boot_key:
        raise AttestationASN1Error("Missing verified boot key")

    locked = content(fields[1], 1)

    if locked not in (b"\x00", b"\xff"):
        raise AttestationASN1Error("Invalid deviceLocked")

    state = number(fields[2], 10)

    if state not in (0, 1, 2, 3):
        raise AttestationASN1Error("Invalid verifiedBootState")

    if len(fields) == 4:
        boot_hash = content(fields[3], 4)
        if len(boot_hash) != 32:
            raise AttestationASN1Error("Invalid verifiedBootHash")

    return locked == b"\xff", state


def validate_key_description(der, expected_challenge):
    if not isinstance(der, bytes) or not 1 <= len(der) <= MAX_DER:
        raise AttestationASN1Error("Invalid attestation extension")

    if not isinstance(expected_challenge, bytes):
        raise AttestationASN1Error("Invalid challenge type")

    if len(expected_challenge) != 32:
        raise AttestationASN1Error("Invalid challenge length")

    outer = tlv(der)

    if outer[4] != len(der):
        raise AttestationASN1Error("Trailing DER data")

    fields = children(content(outer[:4], 16, True))

    if len(fields) != 8:
        raise AttestationASN1Error("Invalid KeyDescription")

    version = number(fields[0])
    security = number(fields[1], 10)
    km_version = number(fields[2])
    km_security = number(fields[3], 10)
    challenge = content(fields[4], 4)
    content(fields[5], 4)

    if version < 1 or km_version < 1:
        raise AttestationASN1Error("Invalid attestation version")

    if challenge != expected_challenge:
        raise AttestationASN1Error("Challenge mismatch")

    if security not in (1, 2) or km_security not in (1, 2):
        raise AttestationASN1Error("Hardware security required")

    software = auth_list(fields[6])
    hardware = auth_list(fields[7])

    if tag_set(hardware, 1) not in ({2}, {2, 3}):
        raise AttestationASN1Error("SIGN purpose required")

    if tag_number(hardware, 2) != 3:
        raise AttestationASN1Error("EC algorithm required")

    if tag_number(hardware, 3) != 256:
        raise AttestationASN1Error("256-bit key required")

    if tag_set(hardware, 5) != {4}:
        raise AttestationASN1Error("SHA256 required")

    if tag_number(hardware, 10) != 1:
        raise AttestationASN1Error("P256 curve required")

    if tag_number(hardware, 702) != 0:
        raise AttestationASN1Error("Generated key required")

    if tag_number(hardware, 504) != 2:
        raise AttestationASN1Error("Hardware biometric auth required")

    if 505 in hardware or 505 in software:
        raise AttestationASN1Error("Cached authentication forbidden")

    if 503 in hardware or 503 in software:
        raise AttestationASN1Error("No-auth key forbidden")

    if 506 in hardware or 506 in software:
        raise AttestationASN1Error("Unsupported presence policy")

    if 704 not in hardware:
        raise AttestationASN1Error("Hardware RootOfTrust missing")

    locked, boot_state = root_of_trust(hardware[704])

    if not locked or boot_state != 0:
        raise AttestationASN1Error("Verified locked boot required")

    for tag in (1, 2, 3, 5, 10, 504, 702):
        if tag in software:
            raise AttestationASN1Error(
                "Duplicate policy across authorization lists"
            )

    return {
        "attestation_version": version,
        "security_level": security,
        "keymaster_security_level": km_security,
        "hardware_biometric": True,
        "per_operation_auth": True,
        "verified_boot": True,
        "device_locked": True,
        "certificate_chain_trusted": False,
        "authorization_granted": False,
    }


def self_test():
    from asn1crypto import core

    def enc(tag, raw):
        return bytes([tag]) + der_length(len(raw)) + raw

    def integer(n):
        return core.Integer(n).dump()

    def enum(n):
        raw = integer(n)
        return bytes([10]) + raw[1:]

    def seq(*items):
        return enc(48, b"".join(items))

    def set_of(*values):
        entries = sorted(integer(v) for v in values)
        return enc(49, b"".join(entries))

    def auth(tags):
        return seq(
            *(explicit(k, v) for k, v in sorted(tags.items()))
        )

    def root(locked=True, state=0):
        return seq(
            enc(4, b"A" * 32),
            enc(1, b"\xff" if locked else b"\x00"),
            enum(state),
            enc(4, b"B" * 32),
        )

    expected_tags = {
        1: "a1",
        2: "a2",
        3: "a3",
        5: "a5",
        10: "aa",
        504: "bf8378",
        505: "bf8379",
        702: "bf853e",
        704: "bf8540",
    }

    for tag, expected in expected_tags.items():
        assert context_tag(tag).hex() == expected
        print("PASS: Context tag", tag)

    challenge = b"C" * 32

    base = {
        1: set_of(2),
        2: integer(3),
        3: integer(256),
        5: set_of(4),
        10: integer(1),
        504: integer(2),
        702: integer(0),
        704: root(),
    }

    def build(tags=None, security=1, chal=challenge, soft=None):
        return seq(
            integer(4),
            enum(security),
            integer(4),
            enum(security),
            enc(4, chal),
            enc(4, b""),
            auth({} if soft is None else soft),
            auth(base if tags is None else tags),
        )

    result = validate_key_description(build(), challenge)

    assert result["hardware_biometric"] is True
    assert result["verified_boot"] is True
    assert result["certificate_chain_trusted"] is False
    assert result["authorization_granted"] is False

    print("PASS: Synthetic valid KeyDescription")
    print("PASS: Authorization remains blocked")

    def reject(label, data, expected=challenge):
        try:
            validate_key_description(data, expected)
        except AttestationASN1Error:
            print("PASS: Rejected", label)
            return
        raise AssertionError("Unsafe input accepted: " + label)

    reject("wrong challenge", build(), b"X" * 32)
    reject("software security", build(security=0))
    reject("trailing DER", build() + b"\x00")
    reject("truncated DER", build()[:-1])

    tags = dict(base)
    tags.pop(504)
    reject("missing biometric", build(tags))

    tags = dict(base)
    tags[504] = integer(1)
    reject("password-only authentication", build(tags))

    tags = dict(base)
    tags[505] = integer(60)
    reject("cached authentication", build(tags))

    tags = dict(base)
    tags[503] = enc(5, b"")
    reject("no-auth key", build(tags))

    tags = dict(base)
    tags[704] = root(False)
    reject("unlocked boot", build(tags))

    tags = dict(base)
    tags[704] = root(True, 2)
    reject("unverified boot", build(tags))

    tags = dict(base)
    tags[10] = integer(2)
    reject("wrong elliptic curve", build(tags))

    reject(
        "software duplicate biometric",
        build(soft={504: integer(2)}),
    )

    duplicate = seq(
        integer(4),
        enum(1),
        integer(4),
        enum(1),
        enc(4, challenge),
        enc(4, b""),
        auth({}),
        seq(
            *(explicit(k, v) for k, v in sorted(base.items())),
            explicit(504, integer(2)),
        ),
    )

    reject("duplicate authorization tag", duplicate)

    print("PASS: All isolated ASN.1 tests")
    print("CERTIFICATE CHAIN TRUST: NOT IMPLEMENTED")
    print("REAL SAMSUNG ATTESTATION: NOT TESTED")
    print("CLOCK API ACTIVATED: NO")
    print("RESULT: PASS")


if __name__ == "__main__":
    self_test()