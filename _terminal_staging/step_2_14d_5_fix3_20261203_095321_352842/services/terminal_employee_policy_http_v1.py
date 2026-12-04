from services.erp_permission_registry import ERP_PERMISSION_INDEX

import hashlib
import hmac
import secrets
import sqlite3

from contextlib import closing
from pathlib import Path

from flask import current_app, session

from services.terminal_employee_policy_write_v1 import (
    parse_policy_form,
    save_employee_policy
)

from services.terminal_permission_registry_v1 import (
    PERMISSION_CODES
)


SESSION_KEY = "wccr_terminal_policy_csrf_v1"


def terminal_policy_csrf(actor_id, target_id):

    if (
        type(actor_id) is not int
        or actor_id <= 0
        or type(target_id) is not int
        or target_id <= 0
    ):
        raise ValueError("Invalid CSRF identity")

    item = session.get(SESSION_KEY)

    if (
        not isinstance(item, dict)
        or item.get("actor") != actor_id
        or not isinstance(item.get("nonce"), str)
        or len(item["nonce"]) != 64
    ):
        item = {
            "actor": actor_id,
            "nonce": secrets.token_hex(32)
        }
        session[SESSION_KEY] = item

    payload = (
        "WCCR:TERMINAL:POLICY:V1:"
        + str(actor_id)
        + ":"
        + str(target_id)
    ).encode("ascii")

    return hmac.new(
        item["nonce"].encode("ascii"),
        payload,
        hashlib.sha256
    ).hexdigest()


def verify_terminal_policy_csrf(
    token,
    actor_id,
    target_id
):

    if not isinstance(token, str) or len(token) != 64:
        return False

    item = session.get(SESSION_KEY)

    if (
        not isinstance(item, dict)
        or item.get("actor") != actor_id
        or not isinstance(item.get("nonce"), str)
        or len(item["nonce"]) != 64
    ):
        return False

    expected = terminal_policy_csrf(
        actor_id,
        target_id
    )

    return hmac.compare_digest(
        token.encode("utf-8"),
        expected.encode("ascii")
    )


def terminal_database_path(orm_session):

    bind = orm_session.get_bind()
    url = bind.url

    if url.get_backend_name() != "sqlite":
        raise RuntimeError("SQLite required")

    if not url.database:
        raise RuntimeError("Database path unavailable")

    database = Path(url.database)

    if not database.is_absolute():
        database = (
            Path(current_app.instance_path)
            / database
        )

    database = database.resolve(strict=True)

    expected = (
        Path(current_app.instance_path)
        / "inventory.db"
    ).resolve(strict=True)

    if database != expected:
        raise RuntimeError("Unexpected ERP database path")

    return database


def save_terminal_policy_from_erp(
    *,
    actor,
    target_id,
    values,
    orm_session
):

    if not actor.is_authenticated:
        raise PermissionError("Authentication required")

    if actor.is_active is not True:
        raise PermissionError("Inactive actor")

    actor_id = actor.id

    if type(actor_id) is not int or actor_id <= 0:
        raise PermissionError("Invalid actor")

    database = terminal_database_path(orm_session)

    # The existing User model uses UserMixin.is_active.
    # Existing account identity and role are checked again
    # by TerminalErpBridge inside the write transaction.

    with closing(
        sqlite3.connect(
            database.as_uri() + "?mode=rw",
            uri=True,
            timeout=3.0
        )
    ) as connection:

        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA recursive_triggers=ON")

        return save_employee_policy(
            connection,
            actor_id=actor_id,
            user_id=target_id,
            values=values,
            account_active=lambda uid: True,
            permission_registered=lambda code:
                code in PERMISSION_CODES and code in ERP_PERMISSION_INDEX
        )
