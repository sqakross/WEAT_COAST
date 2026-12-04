
"""Authenticated initial registration of WCCR physical terminal."""

import inspect
import secrets
import sqlite3

from contextlib import closing
from flask import session
from flask_login import UserMixin

from models import User

from services.primary_superadmin_v1 import (
    is_primary_superadmin
)

from services.terminal_admin_v1 import (
    TerminalAdminService
)

from services.terminal_erp_bridge_v1 import (
    TerminalErpBridge
)

from services.erp_permission_registry import (
    ERP_PERMISSION_INDEX
)

from services.terminal_employee_policy_http_v1 import (
    terminal_database_path
)

TERMINAL_UID = "WCCR-TERMINAL-01"
DISPLAY_NAME = "WCCR Main Terminal"
SCANNER_UID = "CC:35:5A:00:4B:FB"

SESSION_KEY = "wccr_terminal_registration_csrf_v1"


def allowed(actor):

    return (
        actor.is_authenticated is True
        and actor.is_active is True
        and is_primary_superadmin(actor) is True
    )


def registration_context(actor, orm_session):

    if not allowed(actor):
        return None

    database = terminal_database_path(orm_session)

    with closing(sqlite3.connect(
        database.as_uri() + "?mode=ro",
        uri=True,
        timeout=2
    )) as connection:

        connection.execute("PRAGMA query_only=ON")

        rows = connection.execute(
            """
            SELECT id, terminal_uid, display_name,
                   scanner_uid, enabled
            FROM wccr_terminals_v1
            WHERE terminal_uid=? OR scanner_uid=?
            """,
            (TERMINAL_UID, SCANNER_UID)
        ).fetchall()

    if rows:

        if (
            len(rows) == 1
            and rows[0][1] == TERMINAL_UID
            and rows[0][3] == SCANNER_UID
        ):

            return {
                "state": "registered",
                "name": rows[0][2],
                "enabled": bool(rows[0][4])
            }

        return {"state": "conflict"}

    saved = session.get(SESSION_KEY)

    if (
        not isinstance(saved, dict)
        or saved.get("actor") != actor.id
        or not isinstance(saved.get("token"), str)
        or len(saved["token"]) != 64
    ):

        saved = {
            "actor": actor.id,
            "token": secrets.token_hex(32)
        }

        session[SESSION_KEY] = saved

    return {
        "state": "available",
        "token": saved["token"]
    }


def consume_csrf(actor, token):

    saved = session.get(SESSION_KEY)

    if (
        not allowed(actor)
        or not isinstance(saved, dict)
        or saved.get("actor") != actor.id
        or not isinstance(token, str)
        or len(token) != 64
        or not isinstance(saved.get("token"), str)
    ):
        return False

    if not secrets.compare_digest(
        token.encode("utf-8"),
        saved["token"].encode("utf-8")
    ):
        return False

    session.pop(SESSION_KEY, None)

    return True


def register_terminal(actor, orm_session):

    if not allowed(actor):
        raise PermissionError(
            "Primary Superadmin required"
        )

    if (
        inspect.getattr_static(User, "is_active")
        is not inspect.getattr_static(
            UserMixin, "is_active"
        )
    ):
        raise RuntimeError(
            "Account activity contract changed"
        )

    actor_id = actor.id
    password_hash = actor.password_hash

    database = terminal_database_path(orm_session)

    with closing(sqlite3.connect(
        database.as_uri() + "?mode=rw",
        uri=True,
        timeout=3
    )) as connection:

        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA recursive_triggers=ON")

        if connection.execute(
            "PRAGMA journal_mode"
        ).fetchone()[0].lower() != "wal":

            raise RuntimeError("Expected WAL mode")

        def account_active(user_id):

            return (
                user_id == actor_id
                and connection.execute(
                    """
                    SELECT COUNT(*)
                    FROM "user"
                    WHERE id=?
                      AND role='superadmin'
                      AND password_hash=?
                    """,
                    (actor_id, password_hash)
                ).fetchone()[0] == 1
            )

        bridge = TerminalErpBridge(
            connection,
            authenticated_actor_id=actor_id,
            account_active=account_active,
            permission_registered=lambda code: (
                code in ERP_PERMISSION_INDEX
            ),
            runtime_enabled=True
        )

        admin = TerminalAdminService(
            connection,
            bridge
        )

        return admin.register_terminal(
            actor_id,
            TERMINAL_UID,
            DISPLAY_NAME,
            SCANNER_UID,
            "Initial registration through Employee Settings"
        )
