
from datetime import date, datetime
from dataclasses import asdict
from zoneinfo import ZoneInfo
import re

from flask import (
    abort, request, current_app,
)
from flask_login import current_user
from itsdangerous import URLSafeTimedSerializer, BadData

from services.employee_time_settings import (
    verify_csrf_token,
)
from services.employee_time_policy import (
    load_policy,
)
from services.auto_lunch_policy_v3 import (
    AutoLunchPolicy,
)
from services.attendance_lunch_transaction_v3 import (
    prepare,
    apply_historical,
    undo_historical,
)

PACIFIC = ZoneInfo("America/Los_Angeles")
CSRF_TARGET = -301
TOKEN_SALT = "wccr-historical-lunch-v3"
TOKEN_MAX_AGE = 900


def local_today():
    return datetime.now(PACIFIC).date()


# WCCR_LUNCH_HTTP_ACCESS_V3
def actor_id():
    from flask import abort
    from flask_login import current_user
    from services.attendance_lunch_access_v3 import (
        can_recalculate,
    )

    if not can_recalculate(current_user):
        abort(403)

    return int(current_user.id)


def serializer():
    return URLSafeTimedSerializer(
        current_app.secret_key,
        salt=TOKEN_SALT,
    )


def validate_form(fields, uid):
    if set(request.form.keys()) != set(fields):
        abort(400)

    if any(
        len(request.form.getlist(key)) != 1
        for key in request.form.keys()
    ):
        abort(400)

    if not verify_csrf_token(
        request.form["csrf_token"],
        uid,
        CSRF_TARGET,
    ):
        abort(400)


def encode_request(parsed):
    return {
        "expected_version_id":
            parsed["expected_version_id"],
        "policy": asdict(parsed["policy"]),
        "reason": parsed["reason"],
        "apply_mode": parsed["apply_mode"],
        "first": parsed["first"].isoformat(),
        "last": parsed["last"].isoformat(),
        "employee_scope": parsed["employee_scope"],
        "employee_ids": list(parsed["employee_ids"]),
    }


def decode_request(payload, *, today):
    expected = {
        "expected_version_id",
        "policy",
        "reason",
        "apply_mode",
        "first",
        "last",
        "employee_scope",
        "employee_ids",
    }

    if type(payload) is not dict:
        raise ValueError("Invalid request payload")

    if set(payload) != expected:
        raise ValueError("Invalid request fields")

    version = payload["expected_version_id"]

    if type(version) is not int or version <= 0:
        raise ValueError("Invalid version")

    if payload["apply_mode"] != "period":
        raise ValueError("Historical mode required")

    scope = payload["employee_scope"]

    if scope not in ("all", "selected"):
        raise ValueError("Invalid employee scope")

    ids = payload["employee_ids"]

    if (
        type(ids) is not list
        or not ids
        or any(
            type(uid) is not int or uid <= 0
            for uid in ids
        )
        or len(ids) != len(set(ids))
    ):
        raise ValueError("Invalid employee selection")

    first = date.fromisoformat(payload["first"])
    last = date.fromisoformat(payload["last"])

    if (
        first.isoformat() != payload["first"]
        or last.isoformat() != payload["last"]
        or first > last
        or last >= today
        or (last - first).days > 92
    ):
        raise ValueError("Invalid historical dates")

    reason = payload["reason"]

    if (
        type(reason) is not str
        or not 1 <= len(reason.strip()) <= 1000
    ):
        raise ValueError("Invalid reason")

    return {
        "expected_version_id": version,
        "policy": AutoLunchPolicy(**payload["policy"]),
        "reason": reason.strip(),
        "apply_mode": "period",
        "first": first,
        "last": last,
        "employee_scope": scope,
        "employee_ids": tuple(sorted(ids)),
    }


def begin_write(db):
    # WCCR_SQLITE_INITIALIZATION_V2
    session = db.session

    if session.new or session.dirty or session.deleted:
        raise RuntimeError("Unexpected pending ORM changes")

    # Discard the request's previous transaction.
    session.rollback()

    conn = (
        session.connection()
        .connection.driver_connection
    )

    # Connection acquisition may automatically start
    # an empty SQLite transaction.
    if conn.in_transaction:
        conn.execute("ROLLBACK")

    if conn.in_transaction:
        raise RuntimeError("Unable to reset SQLite transaction")

    # SQLite foreign_keys must be configured outside
    # any active transaction.
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA recursive_triggers=ON")

    if conn.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
        raise RuntimeError("Foreign key protection unavailable")

    if conn.execute("PRAGMA recursive_triggers").fetchone()[0] != 1:
        raise RuntimeError("Recursive trigger protection unavailable")

    conn.execute("BEGIN IMMEDIATE")

    if not conn.in_transaction:
        raise RuntimeError("Write transaction unavailable")

    actual = (
        session.connection()
        .connection.driver_connection
    )

    if actual is not conn:
        raise RuntimeError("Connection mismatch")

    return conn


def make_apply_token(
    db, conn, *, parsed, uid, today,
    paid_break_minutes
):
    prepared = prepare(
        db,
        conn,
        parsed=parsed,
        actor_id=uid,
        today=today,
        paid_break_minutes=paid_break_minutes,
    )

    if prepared["skipped"] or not prepared["days"]:
        return None, prepared

    token = serializer().dumps({
        "actor_id": uid,
        "action": "apply",
        "request": encode_request(parsed),
        "digest": prepared["digest"],
        "paid_break_minutes": paid_break_minutes,
    })

    return token, prepared


def read_apply_token(token, uid, today):
    try:
        payload = serializer().loads(
            token,
            max_age=TOKEN_MAX_AGE,
        )

        if set(payload) != {
            "actor_id",
            "action",
            "request",
            "digest",
            "paid_break_minutes",
        }:
            abort(400)

        if (
            payload["actor_id"] != uid
            or payload["action"] != "apply"
        ):
            abort(403)

        digest = payload["digest"]

        if (
            type(digest) is not str
            or not re.fullmatch(
                r"[0-9a-f]{64}", digest
            )
        ):
            abort(400)

        paid_break = payload["paid_break_minutes"]

        if type(paid_break) is not int or paid_break < 0:
            abort(400)

        parsed = decode_request(
            payload["request"],
            today=today,
        )

        return parsed, digest, paid_break

    except (BadData, TypeError, ValueError, KeyError):
        abort(400)


def apply_request(db):
    uid = actor_id()

    validate_form(
        {"csrf_token", "preview_token"},
        uid,
    )

    today = local_today()

    parsed, digest, preview_paid_break = read_apply_token(
        request.form["preview_token"],
        uid,
        today,
    )

    try:
        conn = begin_write(db)

        paid_break = load_policy()["paid_break_minutes"]

        if paid_break != preview_paid_break:
            raise RuntimeError(
                "Attendance settings changed after preview"
            )

        if parsed["employee_scope"] == "all":
            current_ids = {
                row[0]
                for row in conn.execute(
                    "\n                    SELECT id FROM user\n                    WHERE employee_auto_lunch_enabled=1\n                    AND employee_time_tracking_enabled=1\n                    AND lower(trim(coalesce(role,'')))!='technician'\n                    "
                )
            }

            if current_ids != set(parsed["employee_ids"]):
                raise RuntimeError(
                    "Eligible employee selection changed"
                )

        result = apply_historical(
            db,
            conn,
            parsed=parsed,
            actor_id=uid,
            today=today,
            paid_break_minutes=paid_break,
            expected_digest=digest,
        )

        if result["payroll_approved"] is not False:
            raise RuntimeError("Unexpected payroll approval")

        db.session.commit()

        return result

    except PermissionError:
        db.session.rollback()
        abort(403)

    except (RuntimeError, ValueError) as exc:
        # WCCR_APPLY_CONFLICT_DIAGNOSTIC_V1
        from pathlib import Path
        import traceback

        diagnostic = traceback.format_exc()

        db.session.rollback()

        try:
            path = (
                Path(__file__).resolve().parents[1]
                / "WCCR_APPLY_CONFLICT.txt"
            )

            path.write_text(
                "WCCR APPLY CONFLICT\\n"
                + type(exc).__name__
                + ": " + str(exc)
                + "\\n\\n"
                + diagnostic,
                encoding="utf-8"
            )
        except Exception:
            current_app.logger.exception(
                "Apply conflict diagnostic failed"
            )

        abort(409)

    except Exception:
        db.session.rollback()
        current_app.logger.exception(
            "Historical Lunch Apply failed"
        )
        abort(500)


def undo_request(db):
    uid = actor_id()

    validate_form(
        {"csrf_token", "batch_id", "reason"},
        uid,
    )

    batch_id = request.form["batch_id"]
    reason = request.form["reason"].strip()

    if (
        not re.fullmatch(r"[0-9a-f]{32}", batch_id)
        or not 1 <= len(reason) <= 1000
    ):
        abort(400)

    try:
        conn = begin_write(db)

        count = undo_historical(
            db,
            conn,
            batch_id=batch_id,
            actor_id=uid,
            reason=reason,
            today=local_today(),
        )

        db.session.commit()

        return {
            "batch_id": batch_id,
            "undone": count,
            "policy_reverted": False,
            "payroll_approved": False,
        }

    except PermissionError:
        db.session.rollback()
        abort(403)

    except (RuntimeError, ValueError):
        db.session.rollback()
        abort(409)

    except Exception:
        db.session.rollback()
        current_app.logger.exception(
            "Historical Lunch Undo failed"
        )
        abort(500)
