"""WCCR V4.33 - staged Android hardware authorization policy.

No Flask routes or production database writes.
This policy is NOT a standalone attestation verifier.
Trusted certificate chain, revocation, challenge, app identity,
and real-device validation are mandatory before activation.
"""

MARKER = "WCCR_V433_STEP4B4"

class PolicyError(ValueError):
    pass

def read_tlv(data, offset=0):
    if not isinstance(data, bytes) or offset >= len(data):
        raise PolicyError("Truncated DER")

    start = offset
    first = data[offset]
    offset += 1

    tag_class = first & 0xC0
    constructed = bool(first & 0x20)
    tag = first & 0x1F

    if tag == 31:
        tag = 0
        count = 0
        while True:
            if offset >= len(data) or count >= 4:
                raise PolicyError("Invalid high tag")
            octet = data[offset]
            offset += 1
            count += 1
            if count == 1 and (octet & 0x7F) == 0:
                raise PolicyError("Nonminimal high tag")
            tag = (tag << 7) | (octet & 0x7F)
            if not (octet & 0x80):
                break
        if tag < 31:
            raise PolicyError("Nonminimal tag")

    if offset >= len(data):
        raise PolicyError("Missing DER length")

    first_length = data[offset]
    offset += 1

    if first_length < 128:
        length = first_length
    else:
        n = first_length & 127
        if n == 0 or n > 4 or offset + n > len(data):
            raise PolicyError("Invalid DER length")
        if data[offset] == 0:
            raise PolicyError("Nonminimal DER length")
        length = int.from_bytes(data[offset:offset+n], "big")
        offset += n
        if length < 128:
            raise PolicyError("Nonminimal DER length")

    end = offset + length
    if end > len(data):
        raise PolicyError("Truncated DER value")

    return tag_class, constructed, tag, data[offset:end], end

def fields(data):
    if not isinstance(data, bytes) or len(data) > 16384:
        raise PolicyError("Invalid authorization list")

    result = {}
    pos = 0
    while pos < len(data):
        cls, constructed, tag, value, pos = read_tlv(data, pos)
        if cls != 0x80 or not constructed:
            raise PolicyError("Expected explicit context tag")
        if tag in result:
            raise PolicyError("Duplicate authorization tag")
        result[tag] = value
    return result

def unwrap(value, expected_tag):
    cls, constructed, tag, body, end = read_tlv(value)
    if cls != 0 or tag != expected_tag or end != len(value):
        raise PolicyError("Invalid explicit value")
    return body

def integer(value, expected_tag=2):
    body = unwrap(value, expected_tag)
    if not body or len(body) > 8:
        raise PolicyError("Invalid integer")
    if len(body) > 1:
        if body[0] == 0 and body[1] < 128:
            raise PolicyError("Nonminimal integer")
        if body[0] == 255 and body[1] >= 128:
            raise PolicyError("Nonminimal integer")
    return int.from_bytes(body, "big", signed=True)

def integer_set(value):
    body = unwrap(value, 17)
    result = set()
    pos = 0
    while pos < len(body):
        cls, constructed, tag, item, pos = read_tlv(body, pos)
        if cls != 0 or constructed or tag != 2:
            raise PolicyError("Invalid integer set")
        encoded = bytes([2, len(item)]) + item
        number = integer(encoded)
        if number in result:
            raise PolicyError("Duplicate set entry")
        result.add(number)
    return result

def root_of_trust(value):
    body = unwrap(value, 16)
    pos = 0
    items = []
    while pos < len(body):
        cls, constructed, tag, item, pos = read_tlv(body, pos)
        if cls != 0:
            raise PolicyError("Invalid RootOfTrust")
        items.append((tag, item))

    if len(items) not in (3, 4):
        raise PolicyError("Invalid RootOfTrust fields")

    if items[0][0] != 4 or len(items[0][1]) < 16:
        raise PolicyError("Invalid verified boot key")

    if items[1] != (1, b"\xff"):
        raise PolicyError("Device not locked")

    if items[2] != (10, b"\x00"):
        raise PolicyError("Verified Boot not verified")

    if len(items) == 4:
        if items[3][0] != 4 or len(items[3][1]) != 32:
            raise PolicyError("Invalid verified boot hash")

    return True

def verify_hardware_policy(description):
    """Validate selected hardware-enforced Android key restrictions.

    Must only be called after trusted-chain verification.
    Does not authorize enrollment by itself.
    """
    if not isinstance(description, dict):
        raise PolicyError("Missing KeyDescription")

    if description.get("attestation_security_level") not in (1, 2):
        raise PolicyError("Attestation not hardware-backed")
    if description.get("keymaster_security_level") not in (1, 2):
        raise PolicyError("Keymaster not hardware-backed")

    hw = fields(description.get("hardware_enforced_der"))
    sw = fields(description.get("software_enforced_der"))

    # Android attestation authorization tags.
    if 600 in hw or 600 in sw:
        raise PolicyError("All-applications authorization rejected")

    if 503 in hw or 503 in sw:
        raise PolicyError("Authentication-free key rejected")

    if 505 in hw or 505 in sw:
        raise PolicyError("Timed authentication rejected")

    for tag in (1, 2, 3, 5, 10, 504, 702):
        if tag not in hw:
            raise PolicyError("Missing hardware authorization: " + str(tag))
        if tag in sw:
            raise PolicyError("Conflicting software authorization: " + str(tag))

    if integer_set(hw[1]) != {2}:
        raise PolicyError("Key must be signing-only")

    if integer(hw[2]) != 3:
        raise PolicyError("Key algorithm must be EC")

    if integer(hw[3]) != 256:
        raise PolicyError("Key size must be 256")

    if integer_set(hw[5]) != {4}:
        raise PolicyError("Digest must be SHA-256")

    if integer(hw[10]) != 1:
        raise PolicyError("Curve must be P-256")

    # HW_AUTH_FINGERPRINT = 2. Per-use authorization
    # is enforced by the absence of authTimeout (tag 505).
    if integer(hw[504]) != 2:
        raise PolicyError("Biometric-only authorization required")

    if integer(hw[702]) != 0:
        raise PolicyError("Key must be generated inside Keystore")

    if 704 not in hw:
        raise PolicyError("Hardware RootOfTrust missing")
    root_of_trust(hw[704])

    # Application identity is checked separately against
    # the trusted Android package/signing certificate.
    if 709 not in sw:
        raise PolicyError("Attestation application identity missing")

    unwrap(sw[709], 4)

    return {
        "hardware_policy_valid": True,
        "biometric_per_operation": True,
        "verified_boot": True,
        "full_attestation_verified": False,
        "enrollment_authorized": False,
    }