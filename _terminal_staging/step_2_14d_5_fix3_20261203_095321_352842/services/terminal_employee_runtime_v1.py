from services.erp_permission_registry import ERP_PERMISSION_INDEX

import sqlite3

from contextlib import closing
from pathlib import Path

from flask import current_app
from sqlalchemy import inspect as sqlalchemy_inspect

from services.erp_access_service import ErpAccessService

from services.terminal_employee_read_bridge_v1 import (
    read_employee_status
)

from services.terminal_permission_registry_v1 import (
    PERMISSION_CODES
)


def employee_terminal_context(
    *,
    actor,
    employees,
    session
):

    if not actor.is_authenticated:
        return {}

    if actor.is_active is not True:
        return {}

    actor_id = actor.id

    if type(actor_id) is not int or actor_id <= 0:
        return {}

    permission = (
        "erp.attendance.terminal.manage_employees"
    )

    if ErpAccessService.is_allowed(actor, permission, default_allowed=False) is not True:
        return {}

    employees = tuple(employees)

    accounts = {}

    for employee in employees:

        state = sqlalchemy_inspect(employee)

        if not state.persistent:
            continue

        if state.session is not session:
            continue

        if (
            type(employee.id) is int
            and employee.id > 0
        ):
            accounts[employee.id] = (
                employee.is_active is True
            )

    accounts[actor_id] = (
        actor.is_active is True
    )

    bind = session.get_bind()

    url = bind.url

    if url.get_backend_name() != "sqlite":
        raise RuntimeError(
            "Terminal runtime requires SQLite"
        )

    if not url.database:
        raise RuntimeError(
            "ERP database path unavailable"
        )

    database = Path(url.database)

    if not database.is_absolute():
        database = (
            Path(current_app.instance_path) /
            database
        )

    database = database.resolve(strict=True)

    expected = (
        Path(current_app.instance_path) /
        "inventory.db"
    ).resolve(strict=True)

    if database != expected:
        raise RuntimeError(
            "Unexpected ERP database path"
        )

    with closing(
        sqlite3.connect(
            database.as_uri() + "?mode=ro",
            uri=True,
            timeout=2.0
        )
    ) as connection:

        connection.execute(
            "PRAGMA foreign_keys=ON"
        )

        connection.execute(
            "PRAGMA recursive_triggers=ON"
        )

        connection.execute(
            "PRAGMA query_only=ON"
        )

        return read_employee_status(
            connection,
            authenticated_actor_id=actor_id,
            employee_ids=tuple(accounts),
            account_active=lambda uid: (
                accounts.get(uid) is True
            ),
            permission_registered=lambda code: (
                code in PERMISSION_CODES and code in ERP_PERMISSION_INDEX
            )
        )
