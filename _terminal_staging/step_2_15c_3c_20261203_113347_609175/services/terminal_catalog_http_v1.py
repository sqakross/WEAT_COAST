
import inspect
import secrets
import sqlite3

from contextlib import closing
from flask import session
from flask_login import UserMixin
from models import User

from services.terminal_registration_http_v1 import allowed
from services.terminal_catalog_v1 import (
    TerminalCatalogService,
    normalize_terminal
)
from services.terminal_erp_bridge_v1 import TerminalErpBridge
from services.erp_permission_registry import ERP_PERMISSION_INDEX
from services.terminal_employee_policy_http_v1 import (
    terminal_database_path
)

SESSION_KEY = "wccr_terminal_catalog_csrf_v1"


def catalog_csrf(actor):

    if not allowed(actor):
        return None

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

    return saved["token"]


def consume_catalog_csrf(actor, token):

    if not allowed(actor):
        return False

    saved = session.get(SESSION_KEY)

    if (
        not isinstance(saved, dict)
        or saved.get("actor") != actor.id
        or not isinstance(saved.get("token"), str)
        or not isinstance(token, str)
        or len(token) != 64
    ):
        return False

    if not secrets.compare_digest(
        saved["token"].encode("utf-8"),
        token.encode("utf-8")
    ):
        return False

    session.pop(SESSION_KEY, None)

    return True


def parse_catalog_form(form):

    expected = {
        "catalog_csrf",
        "display_name",
        "scanner_uid"
    }

    if set(form.keys()) != expected:
        raise ValueError("Unexpected form fields")

    values = {}

    for key in expected:

        items = form.getlist(key)

        if len(items) != 1:
            raise ValueError("Duplicate form field")

        values[key] = items[0]

    token = values["catalog_csrf"]

    if not isinstance(token, str) or len(token) != 64:
        raise ValueError("Invalid CSRF token")

    name, scanner = normalize_terminal(
        values["display_name"],
        values["scanner_uid"]
    )

    return token, name, scanner



def register_catalog_terminal(actor, orm_session, display_name, scanner_uid):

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

        admin = TerminalCatalogService(
            connection,
            bridge
        )

        return admin.add_terminal(
            actor_id,
            display_name,
            scanner_uid
        )

