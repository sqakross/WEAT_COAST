"""WCCR Terminal Activation ERP Adapter V1."""

import inspect
import secrets
import sqlite3
from contextlib import closing

from flask import session
from flask_login import UserMixin, current_user
from models import User

from services.terminal_registration_http_v1 import allowed
from services.primary_superadmin_v1 import is_primary_superadmin
from services.terminal_activation_v1 import TerminalActivationService
from services.terminal_erp_bridge_v1 import TerminalErpBridge
from services.erp_permission_registry import ERP_PERMISSION_INDEX
from services.terminal_employee_policy_http_v1 import terminal_database_path

SESSION_KEY = "wccr_terminal_activation_csrf_v1"


def authorized_actor(actor):
    return (
        actor is not None
        and bool(actor.is_authenticated)
        and bool(actor.is_active)
        and type(actor.id) is int
        and actor.id > 0
        and is_primary_superadmin(actor) is True
        and allowed(actor) is True
        and "erp.attendance.terminal.manage" in ERP_PERMISSION_INDEX
    )


def activation_csrf(actor):
    if not authorized_actor(actor):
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
            "token": secrets.token_hex(32),
        }
        session[SESSION_KEY] = saved

    return saved["token"]


def valid_activation_csrf(actor, token):
    if not authorized_actor(actor):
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

    return secrets.compare_digest(
        saved["token"].encode("utf-8"),
        token.encode("utf-8")
    )


def parse_activation_request(data):
    if not isinstance(data, dict):
        raise ValueError("Invalid request")

    if set(data) != {"terminal_id", "csrf", "action"}:
        raise ValueError("Unexpected fields")

    terminal_id = data["terminal_id"]
    token = data["csrf"]
    action = data["action"]

    if type(terminal_id) is not int or terminal_id <= 0:
        raise ValueError("Invalid terminal ID")

    if not isinstance(token, str) or len(token) != 64:
        raise ValueError("Invalid CSRF")

    if action not in ("issue", "cancel"):
        raise ValueError("Invalid action")

    return terminal_id, token, action


def deny_device_trust(**kwargs):
    return False


def execute_activation_management(
    actor,
    orm_session,
    *,
    terminal_id,
    action,
    server_secret
):
    if not authorized_actor(actor):
        raise PermissionError("Primary Superadmin required")

    if (
        not current_user.is_authenticated
        or current_user._get_current_object() is not actor
    ):
        raise PermissionError("Authenticated actor mismatch")

    if (
        inspect.getattr_static(User, "is_active")
        is not inspect.getattr_static(UserMixin, "is_active")
    ):
        raise RuntimeError("Account activity contract changed")

    if type(terminal_id) is not int or terminal_id <= 0:
        raise ValueError("Invalid terminal ID")

    if action not in ("issue", "cancel"):
        raise ValueError("Invalid action")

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

        service = TerminalActivationService(
            connection,
            server_secret=server_secret,
            authorize=bridge,
            verify_device_trust=deny_device_trust
        )

        if action == "issue":
            result = service.issue(actor_id, terminal_id)

            return {
                "status": "issued",
                "terminal_id": terminal_id,
                "code": result["code"],
                "expires_at": result["expires_at"]
            }

        cancelled = service.cancel(actor_id, terminal_id)

        return {
            "status": "cancelled" if cancelled else "no_pending",
            "terminal_id": terminal_id
        }