"""WCCR Android Device Registry V1.

Pure policy rules. No database access, enrollment endpoints,
or device attestation. Callers must authenticate employees
and administrators independently.
"""
from dataclasses import dataclass
from uuid import UUID


class DeviceRegistryError(ValueError):
    pass


@dataclass(frozen=True)
class DeviceRecord:
    user_id: int
    device_id: str
    public_key: bytes
    status: str


def valid_uuid(value):
    if not isinstance(value, str):
        return False
    try:
        parsed = UUID(value)
        return parsed.version == 4 and str(parsed) == value
    except (ValueError, AttributeError):
        return False


def validate_record(record):
    if not isinstance(record, DeviceRecord):
        raise DeviceRegistryError("Invalid record")
    if type(record.user_id) is not int or record.user_id <= 0:
        raise DeviceRegistryError("Invalid employee")
    if not valid_uuid(record.device_id):
        raise DeviceRegistryError("Invalid device ID")
    if not isinstance(record.public_key, bytes):
        raise DeviceRegistryError("Invalid public key")
    if len(record.public_key) != 32:
        raise DeviceRegistryError("Invalid public key")
    if record.status not in ("active", "revoked"):
        raise DeviceRegistryError("Invalid status")


def validate_registry(records):
    if not isinstance(records, (list, tuple)):
        raise DeviceRegistryError("Invalid registry")

    active_users = set()
    device_ids = set()

    for record in records:
        validate_record(record)

        if record.device_id in device_ids:
            raise DeviceRegistryError("Duplicate device ID")
        device_ids.add(record.device_id)

        if record.status == "active":
            if record.user_id in active_users:
                raise DeviceRegistryError(
                    "Multiple active devices for employee"
                )
            active_users.add(record.user_id)


def can_register(records, user_id, device_id):
    validate_registry(records)

    if type(user_id) is not int or user_id <= 0:
        raise DeviceRegistryError("Invalid employee")
    if not valid_uuid(device_id):
        raise DeviceRegistryError("Invalid device ID")

    if any(r.device_id == device_id for r in records):
        return False

    return not any(
        r.user_id == user_id and r.status == "active"
        for r in records
    )


def can_use_device(records, user_id, device_id, public_key):
    validate_registry(records)

    if type(user_id) is not int or user_id <= 0:
        return False
    if not valid_uuid(device_id):
        return False
    if not isinstance(public_key, bytes):
        return False

    return any(
        r.user_id == user_id
        and r.device_id == device_id
        and r.public_key == public_key
        and r.status == "active"
        for r in records
    )


def replacement_requires_revocation(records, user_id):
    validate_registry(records)

    if type(user_id) is not int or user_id <= 0:
        raise DeviceRegistryError("Invalid employee")

    return any(
        r.user_id == user_id and r.status == "active"
        for r in records
    )