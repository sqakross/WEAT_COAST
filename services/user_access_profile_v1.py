
"""WCCR read-only access profile snapshots."""

# WCCR_USER_ACCESS_PROFILE_V1

from dataclasses import dataclass, asdict
from sqlalchemy import text
import hashlib
import json


@dataclass(frozen=True)
class AccessProfile:
    role: str
    erp_overrides: tuple
    appliance_permissions: tuple
    warehouse_access: tuple

    def as_dict(self):
        return asdict(self)

    def fingerprint(self):
        payload = json.dumps(
            self.as_dict(),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()


def read_access_profile(session, user_id):
    if type(user_id) is not int or user_id < 1:
        raise ValueError("Invalid employee ID")

    params = {"uid": user_id}

    role = session.execute(
        text(
            "SELECT role FROM user WHERE id=:uid"
        ),
        params,
    ).scalar_one_or_none()

    if role is None:
        raise LookupError("Employee not found")

    overrides = tuple(
        (str(code), str(effect))
        for code, effect in session.execute(
            text(
                "SELECT permission_code, effect "
                "FROM erp_access_override "
                "WHERE user_id=:uid "
                "ORDER BY permission_code"
            ),
            params,
        )
    )

    permissions = tuple(
        int(permission_id)
        for permission_id, in session.execute(
            text(
                "SELECT permission_id "
                "FROM user_permission "
                "WHERE user_id=:uid "
                "ORDER BY permission_id"
            ),
            params,
        )
    )

    warehouses = tuple(
        (
            int(warehouse_id),
            bool(is_default),
            bool(is_active),
        )
        for warehouse_id, is_default, is_active
        in session.execute(
            text(
                "SELECT warehouse_id, "
                "is_default, is_active "
                "FROM user_warehouse_access "
                "WHERE user_id=:uid "
                "ORDER BY warehouse_id"
            ),
            params,
        )
    )

    return AccessProfile(
        role=str(role),
        erp_overrides=overrides,
        appliance_permissions=permissions,
        warehouse_access=warehouses,
    )


def profile_difference(before, after):
    old = before.as_dict()
    new = after.as_dict()

    return {
        key: {
            "before": old[key],
            "after": new[key],
        }
        for key in old
        if old[key] != new[key]
    }
