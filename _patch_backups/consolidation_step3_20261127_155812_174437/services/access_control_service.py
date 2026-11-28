from __future__ import annotations

from collections.abc import Iterable

from models import (
    ROLE_SUPERADMIN,
    Permission,
    User,
    UserPermission,
    UserWarehouseAccess,
    Warehouse,
)


class AccessControlService:
    """
    Central access-control service.

    Role answers WHO the user is.
    Warehouse access answers WHERE the user may work.
    Permission grants answer WHAT the user may do.

    Superadmin bypasses warehouse and permission restrictions.
    """

    @staticmethod
    def is_superadmin(user: User | None) -> bool:
        # WCCR_FINAL_PRIMARY_ACCESS_BOUNDARY
        if user is None:
            return False

        from services.primary_superadmin_v1 import (
            is_primary_superadmin,
        )

        return bool(is_primary_superadmin(user))

    @classmethod
    def has_permission(
        cls,
        user: User | None,
        permission_code: str,
    ) -> bool:
        if user is None:
            return False

        if cls.is_superadmin(user):
            return True

        code = (permission_code or "").strip()

        if not code:
            return False

        grant = (
            UserPermission.query
            .join(
                Permission,
                UserPermission.permission_id == Permission.id,
            )
            .filter(
                UserPermission.user_id == user.id,
                Permission.code == code,
                Permission.is_active.is_(True),
            )
            .first()
        )

        return grant is not None

    @classmethod
    def has_any_permission(
        cls,
        user: User | None,
        permission_codes: Iterable[str],
    ) -> bool:
        if user is None:
            return False

        if cls.is_superadmin(user):
            return True

        codes = {
            (code or "").strip()
            for code in permission_codes
            if (code or "").strip()
        }

        if not codes:
            return False

        grant = (
            UserPermission.query
            .join(
                Permission,
                UserPermission.permission_id == Permission.id,
            )
            .filter(
                UserPermission.user_id == user.id,
                Permission.code.in_(codes),
                Permission.is_active.is_(True),
            )
            .first()
        )

        return grant is not None

    @classmethod
    def has_all_permissions(
        cls,
        user: User | None,
        permission_codes: Iterable[str],
    ) -> bool:
        if user is None:
            return False

        if cls.is_superadmin(user):
            return True

        codes = {
            (code or "").strip()
            for code in permission_codes
            if (code or "").strip()
        }

        if not codes:
            return True

        granted_codes = {
            row[0]
            for row in (
                UserPermission.query
                .join(
                    Permission,
                    UserPermission.permission_id == Permission.id,
                )
                .with_entities(Permission.code)
                .filter(
                    UserPermission.user_id == user.id,
                    Permission.code.in_(codes),
                    Permission.is_active.is_(True),
                )
                .all()
            )
        }

        return codes.issubset(granted_codes)

    @classmethod
    def has_warehouse_access(
        cls,
        user: User | None,
        warehouse_id: int | None,
    ) -> bool:
        if user is None or warehouse_id is None:
            return False

        if cls.is_superadmin(user):
            warehouse = Warehouse.query.get(warehouse_id)

            return bool(
                warehouse is not None
                and warehouse.is_active
            )

        access = (
            UserWarehouseAccess.query
            .filter(
                UserWarehouseAccess.user_id == user.id,
                UserWarehouseAccess.warehouse_id == warehouse_id,
                UserWarehouseAccess.is_active.is_(True),
            )
            .first()
        )

        if access is None:
            return False

        return bool(
            access.warehouse is not None
            and access.warehouse.is_active
        )

    @classmethod
    def can(
        cls,
        user: User | None,
        permission_code: str,
        warehouse_id: int | None = None,
    ) -> bool:
        """
        Main authorization check.

        Without warehouse_id:
            checks only permission.

        With warehouse_id:
            requires BOTH permission and access to that warehouse.

        Superadmin bypasses explicit permission grants but an explicitly
        referenced warehouse still has to exist and be active.
        """
        if user is None:
            return False

        if not cls.has_permission(user, permission_code):
            return False

        if warehouse_id is None:
            return True

        return cls.has_warehouse_access(
            user,
            warehouse_id,
        )

    @classmethod
    def accessible_warehouses(
        cls,
        user: User | None,
    ) -> list[Warehouse]:
        if user is None:
            return []

        if cls.is_superadmin(user):
            return (
                Warehouse.query
                .filter(Warehouse.is_active.is_(True))
                .order_by(Warehouse.name.asc())
                .all()
            )

        return (
            Warehouse.query
            .join(
                UserWarehouseAccess,
                UserWarehouseAccess.warehouse_id == Warehouse.id,
            )
            .filter(
                UserWarehouseAccess.user_id == user.id,
                UserWarehouseAccess.is_active.is_(True),
                Warehouse.is_active.is_(True),
            )
            .order_by(
                UserWarehouseAccess.is_default.desc(),
                Warehouse.name.asc(),
            )
            .all()
        )

    @classmethod
    def default_warehouse(
        cls,
        user: User | None,
    ) -> Warehouse | None:
        if user is None:
            return None

        if cls.is_superadmin(user):
            return None

        access = (
            UserWarehouseAccess.query
            .join(
                Warehouse,
                UserWarehouseAccess.warehouse_id == Warehouse.id,
            )
            .filter(
                UserWarehouseAccess.user_id == user.id,
                UserWarehouseAccess.is_default.is_(True),
                UserWarehouseAccess.is_active.is_(True),
                Warehouse.is_active.is_(True),
            )
            .first()
        )

        if access is not None:
            return access.warehouse

        warehouses = cls.accessible_warehouses(user)

        return warehouses[0] if warehouses else None

    @classmethod
    def permission_codes(
        cls,
        user: User | None,
    ) -> set[str]:
        if user is None:
            return set()

        if cls.is_superadmin(user):
            return {
                code
                for (code,) in (
                    Permission.query
                    .with_entities(Permission.code)
                    .filter(Permission.is_active.is_(True))
                    .all()
                )
            }

        return {
            code
            for (code,) in (
                UserPermission.query
                .join(
                    Permission,
                    UserPermission.permission_id == Permission.id,
                )
                .with_entities(Permission.code)
                .filter(
                    UserPermission.user_id == user.id,
                    Permission.is_active.is_(True),
                )
                .all()
            )
        }


# WCCR_FINAL_RESOURCE_RUNTIME_ENFORCEMENT_V1

from services.user_delegation_runtime_v1 import (
    current_scope as _wccr_scope,
    appliance_allowed as _wccr_appliance_allowed,
    warehouse_allowed as _wccr_warehouse_allowed,
)

_wccr_original_has_permission = (
    AccessControlService.has_permission.__func__
)

_wccr_original_has_any_permission = (
    AccessControlService.has_any_permission.__func__
)

_wccr_original_has_all_permissions = (
    AccessControlService.has_all_permissions.__func__
)

_wccr_original_has_warehouse_access = (
    AccessControlService.has_warehouse_access.__func__
)

_wccr_original_accessible_warehouses = (
    AccessControlService.accessible_warehouses.__func__
)

_wccr_original_default_warehouse = (
    AccessControlService.default_warehouse.__func__
)

_wccr_original_permission_codes = (
    AccessControlService.permission_codes.__func__
)


def _wccr_has_permission(cls, user, permission_code):
    scope = _wccr_scope(user)

    if scope is not None:
        code = (permission_code or "").strip()

        if not code:
            return False

        permission = (
            Permission.query
            .filter(
                Permission.code == code,
                Permission.is_active.is_(True),
            )
            .first()
        )

        if permission is None:
            return False

        if not _wccr_appliance_allowed(
            scope, permission.id
        ):
            return False

    return _wccr_original_has_permission(
        cls, user, permission_code
    )


def _wccr_has_any_permission(cls, user, permission_codes):
    if _wccr_scope(user) is None:
        return _wccr_original_has_any_permission(
            cls, user, permission_codes
        )

    return any(
        cls.has_permission(user, code)
        for code in permission_codes
        if (code or "").strip()
    )


def _wccr_has_all_permissions(cls, user, permission_codes):
    if _wccr_scope(user) is None:
        return _wccr_original_has_all_permissions(
            cls, user, permission_codes
        )

    if user is None:
        return False

    return all(
        cls.has_permission(user, code)
        for code in permission_codes
        if (code or "").strip()
    )


def _wccr_has_warehouse_access(cls, user, warehouse_id):
    scope = _wccr_scope(user)

    if not _wccr_warehouse_allowed(
        scope, warehouse_id
    ):
        return False

    return _wccr_original_has_warehouse_access(
        cls, user, warehouse_id
    )


def _wccr_accessible_warehouses(cls, user):
    warehouses = _wccr_original_accessible_warehouses(
        cls, user
    )

    scope = _wccr_scope(user)

    if scope is None:
        return warehouses

    return [
        warehouse for warehouse in warehouses
        if _wccr_warehouse_allowed(
            scope, warehouse.id
        )
    ]


def _wccr_default_warehouse(cls, user):
    scope = _wccr_scope(user)

    if scope is None:
        return _wccr_original_default_warehouse(
            cls, user
        )

    default_id = scope["default_warehouse_id"]

    if default_id is None:
        return None

    for warehouse in cls.accessible_warehouses(user):
        if warehouse.id == default_id:
            return warehouse

    return None


def _wccr_permission_codes(cls, user):
    codes = _wccr_original_permission_codes(
        cls, user
    )

    if _wccr_scope(user) is None:
        return codes

    return {
        code for code in codes
        if cls.has_permission(user, code)
    }


AccessControlService.has_permission = classmethod(
    _wccr_has_permission
)

AccessControlService.has_any_permission = classmethod(
    _wccr_has_any_permission
)

AccessControlService.has_all_permissions = classmethod(
    _wccr_has_all_permissions
)

AccessControlService.has_warehouse_access = classmethod(
    _wccr_has_warehouse_access
)

AccessControlService.accessible_warehouses = classmethod(
    _wccr_accessible_warehouses
)

AccessControlService.default_warehouse = classmethod(
    _wccr_default_warehouse
)

AccessControlService.permission_codes = classmethod(
    _wccr_permission_codes
)
