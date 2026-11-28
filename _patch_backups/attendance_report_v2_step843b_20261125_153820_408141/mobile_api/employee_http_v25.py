"""WCCR Mobile HTTP V2.5.

STAGED ONLY: Blueprint is not registered in app.py.
Does not start employee shifts.
"""

import base64
import secrets
from contextlib import closing
from mobile_api.enrollment_token_v28 import issue as issue_token, valid as valid_token
import hashlib
import sqlite3
from mobile_api.mobile_rate_limit_v26 import (
    check_and_record,
    login_failure_blocked,
    record_login_failure,
    clear_login_failure,
)
import time
from collections import deque

from flask import Blueprint, current_app, jsonify, request
from itsdangerous import (
    URLSafeTimedSerializer,
    BadSignature,
    SignatureExpired,
)
from sqlalchemy import func

from extensions import db
from models import User
from services.employee_time_tracking_service import (
    EmployeeTimeTrackingService,
)
from mobile_api.employee_auth_v2 import (
    authenticate_employee,
    MobileAuthenticationError,
)
from mobile_api.pending_enrollment_v21 import (
    create_request,
    EnrollmentV21Error,
)

mobile_employee_v25_bp = Blueprint(
    "mobile_employee_v25", __name__
)

TOKEN_AGE = 900

# WCCR_MOBILE_V37_STEP336L4
def _wccr_auth401_diagnostic(api, reason):
    import datetime
    import pathlib
    try:
        allowed_api = {"GEOFENCE", "SESSION"}
        allowed_reason = {
            "BEARER_MISSING",
            "TOKEN_INVALID_FORMAT",
            "TIMESTAMP_OUT_OF_RANGE",
            "SESSION_DEVICE_LOOKUP_FAILED",
            "EMPLOYEE_NOT_ELIGIBLE",
        }
        if api not in allowed_api or reason not in allowed_reason:
            return
        path = (
            pathlib.Path(__file__).resolve().parent.parent /
            "WCCR_MOBILE_V37_AUTH_401_DIAGNOSTIC.txt"
        )
        stamp = datetime.datetime.now(
            datetime.timezone.utc
        ).isoformat()
        with path.open("a", encoding="utf-8") as handle:
            handle.write(
                stamp + " API=" + api +
                " REASON=" + reason + "\n"
            )
    except OSError:
        pass


def _rate_limit_db_path():
    path = db.engine.url.database
    if not path or path == ":memory:" or db.engine.dialect.name != "sqlite":
        raise RuntimeError("Mobile rate-limit database unavailable")
    return path


def _throttled(remote, username):
    path = _rate_limit_db_path()

    ip_blocked = check_and_record(
        path, remote, "__wccr_ip_global_v263__"
    )
    user_blocked = check_and_record(
        path, remote, "user:" + username
    )
    return ip_blocked or user_blocked


def _serializer():
    return URLSafeTimedSerializer(
        current_app.secret_key,
        salt="wccr-mobile-employee-v25",
    )


def _error(message, status):
    return jsonify({"error": message}), status


def _employee(username):
    return User.query.filter(
        func.lower(User.username) == username.lower()
    ).first()


def _token_user():
    authorization = request.headers.get("Authorization", "")
    if not authorization.startswith("Bearer "):
        return None

    token = authorization[7:].strip()
    if not token or len(token) > 4096:
        return None

    try:
        payload = _serializer().loads(
            token, max_age=TOKEN_AGE
        )
    except (BadSignature, SignatureExpired):
        return None

    if (
        not isinstance(payload, dict)
        or payload.get("purpose") != "enrollment"
        or type(payload.get("uid")) is not int
        or payload["uid"] <= 0
    ):
        return None

    try:
        if not valid_token(_rate_limit_db_path(),token,payload["uid"]):
            return None
    except (sqlite3.Error,RuntimeError,ValueError):
        current_app.logger.exception("Mobile token verification unavailable")
        return None
    user = db.session.get(User, payload["uid"])
    if not EmployeeTimeTrackingService.eligible(user):
        return None
    return user


def _connection():
    database = db.engine.url.database
    if not database:
        raise RuntimeError("SQLite database unavailable")

    conn = sqlite3.connect(database, timeout=10)
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn



# WCCR_V4325_HOURS_SUMMARY
# Employee-scoped, registered-device-only, read-only elapsed-time API.
@mobile_employee_v25_bp.get("/api/mobile/v2/hours/summary")
def mobile_hours_summary_v4325():
    import uuid
    import sqlite3
    from contextlib import closing
    from datetime import datetime, date, time, timedelta, timezone
    from zoneinfo import ZoneInfo
    from services.employee_time_tracking_models import EmployeeShift

    user = _token_user()
    if user is None:
        return _error("Unauthorized", 401)

    device_id = request.args.get("device_id", "")
    try:
        parsed_id = uuid.UUID(device_id)
        if parsed_id.version != 4 or str(parsed_id) != device_id:
            raise ValueError("Invalid device")
    except (ValueError, TypeError, AttributeError):
        return _error("Invalid device ID", 400)

    try:
        with closing(_connection()) as conn:
            device_row = conn.execute(
                "SELECT status FROM mobile_registered_devices "
                "WHERE user_id=? AND device_id=?",
                (user.id, device_id),
            ).fetchone()
    except (sqlite3.Error, RuntimeError):
        current_app.logger.exception(
            "Mobile hours device verification failed"
        )
        return _error("Device verification unavailable", 503)

    if device_row is None or device_row[0] != "active":
        return _error("Device not active", 403)

    la = ZoneInfo("America/Los_Angeles")
    now = datetime.now(timezone.utc)
    today = now.astimezone(la).date()

    start_text = request.args.get("from", "")
    end_text = request.args.get("to", "")

    if (
        not isinstance(start_text, str)
        or not isinstance(end_text, str)
        or len(start_text) != 10
        or len(end_text) != 10
    ):
        return _error("Dates must be YYYY-MM-DD", 400)

    try:
        first = date.fromisoformat(start_text)
        last = date.fromisoformat(end_text)
    except ValueError:
        return _error("Invalid date", 400)

    if first > last or (last - first).days > 92:
        return _error("Invalid date range", 400)

    if first > today:
        return _error("Future period unavailable", 400)

    effective_last = min(last, today)
    lower = datetime.combine(
        first, time.min, tzinfo=la
    ).astimezone(timezone.utc)
    upper = datetime.combine(
        effective_last + timedelta(days=1),
        time.min, tzinfo=la
    ).astimezone(timezone.utc)
    effective_upper = min(upper, now)

    def utc(value):
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    try:
        rows = (
            EmployeeShift.query
            .filter(EmployeeShift.user_id == user.id)
            .filter(EmployeeShift.started_at < effective_upper)
            .filter(
                (EmployeeShift.ended_at.is_(None))
                | (EmployeeShift.ended_at > lower)
            )
            .order_by(
                EmployeeShift.started_at.desc(),
                EmployeeShift.id.desc()
            )
            .limit(1000)
            .all()
        )

        if len(rows) >= 1000:
            return _error("Too many shifts in period", 422)

        total_seconds = 0
        shifts = []
        pending_review = False
        has_open_shift = False

        for item in rows:
            started = utc(item.started_at)
            ended = utc(item.ended_at) if item.ended_at else now

            if started is None or ended < started:
                raise ValueError("Invalid shift interval")

            left = max(started, lower)
            right = min(ended, effective_upper)

            if right <= left:
                continue

            seconds = int((right - left).total_seconds())
            total_seconds += seconds
            review = bool(item.requires_review)
            is_open = item.ended_at is None

            pending_review = pending_review or review
            has_open_shift = has_open_shift or is_open

            shifts.append({
                "shift_id": int(item.id),
                "started_at_utc": started.isoformat().replace(
                    "+00:00", "Z"
                ),
                "ended_at_utc": (
                    utc(item.ended_at).isoformat().replace(
                        "+00:00", "Z"
                    ) if item.ended_at is not None else None
                ),
                "period_seconds": seconds,
                "status": str(item.status),
                "requires_review": review,
                "active": is_open,
                "auto_lunch_enabled": bool(
                    item.auto_lunch_enabled
                ),
            })

    except Exception:
        current_app.logger.exception(
            "Mobile hours summary failed"
        )
        return _error("Hours summary unavailable", 503)

    # WCCR_V4327_HOURS_ATTENDANCE_INTEGRATION
    try:
        from services.mobile_hours_attendance_partial_v437 import (
            calculate_employee_hours,
        )
        hours = calculate_employee_hours(
            db, current_app, int(user.id), first, last, now
        )
    except Exception:
        current_app.logger.exception("Mobile hours calculation failed")
        return _error("Worked hours unavailable", 503)

    response = jsonify({
        "from": first.isoformat(),
        "to": last.isoformat(),
        "timezone": "America/Los_Angeles",
        "server_time_utc": now.isoformat().replace(
            "+00:00", "Z"
        ),
        "total_elapsed_seconds": total_seconds,
        "calculation": "elapsed_shift_time",
        "payroll_calculated": False,
        "total_worked_seconds": (
            hours["total_seconds"] if hours["available"] else None
        ),
        "hours_calculation_available": hours["available"],
        "hours_unavailable_reason": (
            None if hours["available"] else hours["reason"]
        ),
        # WCCR_MY_HOURS_PARTIAL_V437
        "hours_partial": bool(hours.get("partial", False)),
        "hours_excluded_days": hours.get("excluded_days", []),
        "hours_calculation": "preliminary_attendance_worked",
        "workweek_start": "monday",
        "hours_payroll_approved": False,
        "regular_seconds": (hours["regular_seconds"] if hours["available"] else None),
        "overtime_seconds": (hours["overtime_seconds"] if hours["available"] else None),
        "double_time_seconds": (hours["double_time_seconds"] if hours["available"] else None),
        "contains_open_shift": bool(
            has_open_shift
            or hours.get("contains_open_shift", False)
        ),
        "contains_pending_review": bool(
            pending_review
            or hours.get("contains_pending_review", False)
            or hours.get("partial", False)
        ),
        # WCCR_V4362_1_DAILY_HOURS
        "daily_hours": hours["daily_hours"],
        "shifts": shifts,
    })
    response.headers["Cache-Control"] = "no-store"
    return response


# WCCR_MOBILE_V36_7_SHIFT_STATUS
@mobile_employee_v25_bp.get("/api/mobile/v2/shift/status")
def mobile_shift_status_v367():
    """Read-only shift status for an authenticated registered device."""
    import uuid
    import sqlite3
    from contextlib import closing
    from datetime import datetime, timezone

    user = _token_user()
    if user is None:
        return _error("Unauthorized", 401)

    device_id = request.args.get("device_id", "")

    try:
        parsed = uuid.UUID(device_id)
        if parsed.version != 4 or str(parsed) != device_id:
            raise ValueError("Invalid device ID")
    except (ValueError, TypeError, AttributeError):
        return _error("Invalid device ID", 400)

    try:
        with closing(_connection()) as conn:
            row = conn.execute(
                """
                SELECT status
                FROM mobile_registered_devices
                WHERE user_id = ? AND device_id = ?
                """,
                (user.id, device_id),
            ).fetchone()
    except (sqlite3.Error, RuntimeError):
        current_app.logger.exception(
            "Mobile shift status device verification failed"
        )
        return _error("Device verification unavailable", 503)

    if row is None or row[0] != "active":
        return _error("Device not active", 403)

    try:
        shift = EmployeeTimeTrackingService.get_open_shift(user.id)
    except Exception:
        current_app.logger.exception(
            "Mobile shift status lookup failed"
        )
        return _error("Shift status unavailable", 503)

    # WCCR_V428_SHIFT_START_UTC
    started_at_utc = None
    if shift is not None:
        started_at = shift.started_at
        if started_at is None:
            return _error("Shift start unavailable", 503)
        if started_at.tzinfo is None:
            started_at = started_at.replace(tzinfo=timezone.utc)
        else:
            started_at = started_at.astimezone(timezone.utc)
        started_at_utc = started_at.isoformat().replace("+00:00", "Z")

    # WCCR_V4301_LAST_COMPLETED_SHIFT
    # Read-only lookup. No attendance records are modified.
    try:
        from services.employee_time_tracking_models import EmployeeShift

        last_completed = (
            EmployeeShift.query
            .filter(EmployeeShift.user_id == user.id)
            .filter(EmployeeShift.ended_at.isnot(None))
            .order_by(
                EmployeeShift.ended_at.desc(),
                EmployeeShift.id.desc(),
            )
            .first()
        )
    except Exception:
        current_app.logger.exception(
            "Mobile last completed shift lookup failed"
        )
        return _error("Completed shift unavailable", 503)

    def _v430_utc(value):
        if value is None:
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        else:
            value = value.astimezone(timezone.utc)
        return value

    completed_shift = None

    if last_completed is not None:
        completed_start = _v430_utc(last_completed.started_at)
        completed_end = _v430_utc(last_completed.ended_at)

        if completed_start is None or completed_end is None:
            return _error("Completed shift timestamps unavailable", 503)

        elapsed_seconds = int(
            (completed_end - completed_start).total_seconds()
        )

        if elapsed_seconds < 0:
            return _error("Invalid completed shift timestamps", 503)

        completed_shift = {
            "shift_id": int(last_completed.id),
            "started_at_utc": completed_start.isoformat()
                .replace("+00:00", "Z"),
            "ended_at_utc": completed_end.isoformat()
                .replace("+00:00", "Z"),
            "duration_seconds": elapsed_seconds,
        }

    # WCCR_V4311_TOTAL_WORKED_TODAY
    # Server-authoritative elapsed time for the current LA calendar day.
    # Read-only: no attendance rows or device records are changed.
    try:
        from datetime import timedelta
        from zoneinfo import ZoneInfo

        la_tz = ZoneInfo("America/Los_Angeles")
        total_now = datetime.now(timezone.utc)
        local_today = total_now.astimezone(la_tz).date()

        day_start = datetime.combine(
            local_today,
            datetime.min.time(),
            tzinfo=la_tz,
        ).astimezone(timezone.utc)

        day_end = datetime.combine(
            local_today + timedelta(days=1),
            datetime.min.time(),
            tzinfo=la_tz,
        ).astimezone(timezone.utc)

        # Select only this employee's intervals overlapping today.
        relevant_shifts = (
            EmployeeShift.query
            .filter(EmployeeShift.user_id == user.id)
            .filter(EmployeeShift.started_at < day_end)
            .filter(
                (EmployeeShift.ended_at.is_(None))
                | (EmployeeShift.ended_at > day_start)
            )
            .order_by(EmployeeShift.started_at.asc())
            .all()
        )

        total_seconds_today = 0
        effective_end = min(day_end, total_now)

        for item in relevant_shifts:
            item_start = _v430_utc(item.started_at)
            item_end = (
                _v430_utc(item.ended_at)
                if item.ended_at is not None
                else total_now
            )

            if item_start is None or item_end < item_start:
                raise ValueError("Invalid shift interval")

            interval_start = max(item_start, day_start)
            interval_end = min(item_end, effective_end)

            if interval_end > interval_start:
                total_seconds_today += int(
                    (interval_end - interval_start).total_seconds()
                )

    except Exception:
        current_app.logger.exception(
            "Mobile total worked today calculation failed"
        )
        return _error("Daily work total unavailable", 503)

    response = jsonify({
        "active": shift is not None,
        "shift_id": int(shift.id) if shift is not None else None,
        "started_at_utc": started_at_utc,
        "server_time_utc": datetime.now(timezone.utc)
            .isoformat().replace("+00:00", "Z"),
        "last_completed_shift": completed_shift,
        "total_worked_today_seconds": total_seconds_today,
        "work_day": local_today.isoformat(),
    })
    response.headers["Cache-Control"] = "no-store"
    return response

@mobile_employee_v25_bp.post("/api/mobile/v2/login")
def mobile_login():
    if not request.is_json:
        return _error("JSON required", 415)

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return _error("Invalid request", 400)

    username = data.get("username")
    password = data.get("password")

    if (
        not isinstance(username, str)
        or not isinstance(password, str)
        or not username.strip()
        or len(username) > 256
        or len(password) > 1024
    ):
        return _error("Invalid credentials", 401)

    # WCCR_MOBILE_LOGIN_V38_7_FAILURE_ONLY
    remote = request.remote_addr or "unknown"
    try:
        if login_failure_blocked(_rate_limit_db_path(), remote, username):
            return _error("Too many attempts", 429)
    except (sqlite3.Error, RuntimeError, ValueError):
        current_app.logger.exception(
            "Mobile login rate limiter unavailable"
        )
        return _error("Authentication temporarily unavailable", 503)

    try:
        user = authenticate_employee(
            username,
            password,
            _employee,
            EmployeeTimeTrackingService.eligible,
        )
    except MobileAuthenticationError:
        try:
            record_login_failure(_rate_limit_db_path(), remote, username)
        except (sqlite3.Error, RuntimeError, ValueError):
            current_app.logger.exception(
                "Mobile login failure recording unavailable"
            )
            return _error("Authentication temporarily unavailable", 503)
        return _error("Invalid credentials", 401)

    token = _serializer().dumps({
        "uid": user.id,
        "purpose": "enrollment",
        "auth_method": "password",
        "jti": secrets.token_hex(16),
    })
    try:
        issue_token(_rate_limit_db_path(),token,user.id,TOKEN_AGE)
    except (sqlite3.Error,RuntimeError,ValueError):
        current_app.logger.exception("Mobile token issuance unavailable")
        return _error("Authentication temporarily unavailable",503)

    try:
        clear_login_failure(_rate_limit_db_path(), remote, username)
    except (sqlite3.Error, RuntimeError, ValueError):
        current_app.logger.exception(
            "Mobile login failure cleanup unavailable"
        )
        return _error("Authentication temporarily unavailable", 503)

    response = jsonify({
        "access_token": token,
        "token_type": "Bearer",
        "expires_in": TOKEN_AGE,
        "user_id": user.id,
    })
    response.headers["Cache-Control"] = "no-store"
    return response


@mobile_employee_v25_bp.post("/api/mobile/v2/enrollment/request")
def enrollment_request():
    user = _token_user()
    if user is None:
        return _error("Unauthorized", 401)

    if not request.is_json:
        return _error("JSON required", 415)

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return _error("Invalid request", 400)

    device_id = data.get("device_id")
    encoded_key = data.get("public_key_der")

    if not isinstance(encoded_key, str) or len(encoded_key) > 512:
        return _error("Invalid public key", 400)

    try:
        public_key = base64.b64decode(
            encoded_key, validate=True
        )
    except (ValueError, base64.binascii.Error):
        return _error("Invalid public key", 400)

    try:
        with closing(_connection()) as conn:
            active = conn.execute("""
                SELECT 1 FROM mobile_registered_devices
                WHERE user_id=? AND status='active'
            """, (user.id,)).fetchone()

            if active:
                return _error("Device already registered", 409)

            request_id = create_request(
                conn, user.id, device_id, public_key
            )

    except (EnrollmentV21Error, ValueError, TypeError):
        return _error("Invalid enrollment request", 400)
    except sqlite3.IntegrityError:
        return _error("Pending request already exists", 409)
    except sqlite3.Error:
        current_app.logger.exception(
            "Mobile enrollment database failure"
        )
        return _error("Enrollment temporarily unavailable", 503)

    response = jsonify({
        "request_id": request_id,
        "status": "pending",
    })
    response.status_code = 201
    response.headers["Cache-Control"] = "no-store"
    return response


# WCCR_MOBILE_V36_2_DEVICE_STATUS
@mobile_employee_v25_bp.get("/api/mobile/v2/device/status")
def mobile_device_status_v362():
    import uuid

    user = _token_user()
    if user is None:
        return _error("Unauthorized", 401)

    device_id = request.args.get("device_id", "")

    try:
        parsed = uuid.UUID(device_id)
        if parsed.version != 4 or str(parsed) != device_id:
            raise ValueError()
    except (ValueError, TypeError, AttributeError):
        return _error("Invalid device ID", 400)

    try:
        with closing(_connection()) as conn:
            row = conn.execute("""
                SELECT status
                FROM mobile_registered_devices
                WHERE user_id=? AND device_id=?
                ORDER BY id DESC
                LIMIT 1
            """, (user.id, device_id)).fetchone()

    except sqlite3.Error:
        current_app.logger.exception(
            "Mobile device status lookup failed"
        )
        return _error("Service unavailable", 503)

    status = row[0] if row else "unregistered"


    # WCCR_V4379_EMPLOYEE_POLICY
    if status != "active":
        try:
            from mobile_api.replacement_policy_v4379 import (
                initialize, registration_allowed,
            )
            with closing(_connection()) as policy_conn:
                initialize(policy_conn)
                status = (
                    "unregistered"
                    if registration_allowed(policy_conn, user.id)
                    else "revoked"
                )
        except sqlite3.Error:
            return _error("Service unavailable", 503)

    if status not in ("active", "revoked"):
        status = "unregistered"

    response = jsonify({
        "status": status,
        "active": status == "active",
    })
    response.headers["Cache-Control"] = "no-store"
    return response




# WCCR_MOBILE_V369_STEP33_V4
# Signed, device-bound session endpoints.
# No attendance write operations.

def _v369_device_id(value):
    import uuid
    if not isinstance(value, str):
        return False
    try:
        parsed = uuid.UUID(value)
        return parsed.version == 4 and str(parsed) == value
    except (ValueError, TypeError, AttributeError):
        return False


def _v369_json():
    if not request.is_json:
        return None
    value = request.get_json(silent=True)
    return value if isinstance(value, dict) else None


def _v369_active_device(conn, uid, did):
    return conn.execute(
        """
        SELECT 1 FROM mobile_registered_devices
        WHERE user_id=? AND device_id=?
          AND status='active'
        LIMIT 1
        """,
        (uid, did),
    ).fetchone() is not None


# WCCR_V4353_SESSION_RATE_LIMIT
_V4353_WINDOW = 300
_V4353_REQUEST_LIMIT = 20
_V4353_FAILURE_LIMIT = 5
_V4353_IP_LIMIT = 300


def _v4353_counter_key(kind, identity):
    value = "wccr-v4353-session:" + kind + ":" + str(identity)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _v4353_counter(conn, kind, identity, now, increment):
    key = _v4353_counter_key(kind, identity)
    row = conn.execute(
        "SELECT window_start, attempts "
        "FROM mobile_login_limits_v26 "
        "WHERE identity_hash=?",
        (key,),
    ).fetchone()

    start = now
    count = 0

    if row is not None:
        old_start, old_count = row
        if old_start <= now < old_start + _V4353_WINDOW:
            start = old_start
            count = old_count

    if increment:
        count += 1
        conn.execute(
            "INSERT INTO mobile_login_limits_v26 "
            "(identity_hash,window_start,attempts) "
            "VALUES (?,?,?) "
            "ON CONFLICT(identity_hash) DO UPDATE SET "
            "window_start=excluded.window_start,"
            "attempts=excluded.attempts",
            (key, start, count),
        )

    return count


def _v4353_session_limit(path, uid, remote, stage, now=None):
    if stage not in ("challenge", "activate"):
        raise ValueError("Invalid session stage")

    now = int(time.time()) if now is None else int(now)

    with closing(sqlite3.connect(path, timeout=10)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            failures = _v4353_counter(
                conn, "failure", uid, now, False
            )

            if failures >= _V4353_FAILURE_LIMIT:
                conn.commit()
                return True

            ip_count = _v4353_counter(
                conn, "ip", remote, now, False
            )

            if ip_count >= _V4353_IP_LIMIT:
                conn.commit()
                return True

            count = _v4353_counter(
                conn, stage, uid, now, False
            )

            if count >= _V4353_REQUEST_LIMIT:
                conn.commit()
                return True

            _v4353_counter(conn, "ip", remote, now, True)
            _v4353_counter(conn, stage, uid, now, True)

            conn.commit()
            return False

        except BaseException:
            conn.rollback()
            raise


def _v4353_record_session_failure(path, uid, now=None):
    now = int(time.time()) if now is None else int(now)

    with closing(sqlite3.connect(path, timeout=10)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            _v4353_counter(conn, "failure", uid, now, True)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise


def _v369_limit(user):
    stages = {
        "/api/mobile/v2/session/challenge": "challenge",
        "/api/mobile/v2/session/activate": "activate",
    }

    stage = stages.get(request.path)

    if stage is None:
        raise ValueError("Unexpected secure session route")

    return _v4353_session_limit(
        _rate_limit_db_path(),
        user.id,
        request.remote_addr or "unknown",
        stage,
    )



@mobile_employee_v25_bp.post(
    "/api/mobile/v2/session/challenge"
)
def mobile_session_challenge_v369():
    import sqlite3
    from contextlib import closing
    from mobile_api import mobile_session_v369 as ms

    user = _token_user()
    if user is None:
        return _error("Unauthorized", 401)

    data = _v369_json()
    if data is None:
        return _error("JSON required", 400)

    did = data.get("device_id")
    if not _v369_device_id(did):
        return _error("Invalid device ID", 400)

    try:
        if _v369_limit(user):
            return _error("Too many attempts", 429)

        with closing(_connection()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if not _v369_active_device(
                    conn, user.id, did
                ):
                    conn.rollback()
                    return _error(
                        "Device not active", 403
                    )

                result = ms.new_challenge(
                    conn, user.id, did
                )
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

        response = jsonify(result)
        response.headers["Cache-Control"] = "no-store"
        return response

    except (sqlite3.Error, RuntimeError, ValueError):
        current_app.logger.exception(
            "V369 challenge service error"
        )
        return _error(
            "Session service unavailable", 503
        )


@mobile_employee_v25_bp.post(
    "/api/mobile/v2/session/activate"
)
def mobile_session_activate_v369():
    import base64
    import binascii
    import sqlite3
    from contextlib import closing
    from mobile_api import mobile_session_v369 as ms

    user = _token_user()
    if user is None:
        return _error("Unauthorized", 401)

    data = _v369_json()
    if data is None:
        return _error("JSON required", 400)

    did = data.get("device_id")
    cid = data.get("challenge_id")
    challenge = data.get("challenge")
    signature = data.get("signature")

    if not _v369_device_id(did):
        return _error("Invalid device ID", 400)

    if any(
        not isinstance(x, str) or not x
        for x in (cid, challenge, signature)
    ):
        return _error("Invalid request", 400)

    if (
        len(cid) > 128
        or len(challenge) > 128
        or len(signature) > 256
    ):
        return _error("Invalid request", 400)

    try:
        proof = base64.b64decode(
            signature, validate=True
        )
    except (ValueError, binascii.Error):
        return _error("Invalid signature", 400)

    if not 8 <= len(proof) <= 80:
        return _error("Invalid signature", 400)

    try:
        if _v369_limit(user):
            return _error("Too many attempts", 429)

        with closing(_connection()) as conn:
            result = ms.activate_signed_session(
                conn,
                user.id,
                did,
                cid,
                challenge,
                proof,
            )

        if result is None:
            _v4353_record_session_failure(_rate_limit_db_path(), user.id)
            return _error(
                "Device proof rejected", 403
            )

        response = jsonify(result)
        response.headers["Cache-Control"] = "no-store"
        return response

    except (sqlite3.Error, RuntimeError, ValueError):
        current_app.logger.exception(
            "V369 activation service error"
        )
        return _error(
            "Session service unavailable", 503
        )


@mobile_employee_v25_bp.get(
    "/api/mobile/v2/session/status"
)
def mobile_session_status_v369():
    import base64
    import binascii
    import hashlib
    import sqlite3
    import time
    from contextlib import closing
    from mobile_api import mobile_session_v369 as ms
    from mobile_api.device_crypto_v2 import (
        verify_versioned_signature,
    )

    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        _wccr_auth401_diagnostic('SESSION', 'BEARER_MISSING')
        return _error("Unauthorized", 401)

    token = auth[7:].strip()
    if not token or len(token) > 4096:
        _wccr_auth401_diagnostic('SESSION', 'TOKEN_INVALID_FORMAT')
        return _error("Unauthorized", 401)

    did = request.args.get("device_id", "")
    if not _v369_device_id(did):
        return _error("Invalid device ID", 400)

    stamp = request.headers.get(
        "X-WCCR-Timestamp", ""
    )
    nonce = request.headers.get(
        "X-WCCR-Nonce", ""
    )
    signature = request.headers.get(
        "X-WCCR-Signature", ""
    )

    if (
        not stamp.isascii()
        or not stamp.isdecimal()
        or len(stamp) > 16
        or not nonce.isascii()
        or not 16 <= len(nonce) <= 128
        or not all(
            c.isalnum() or c in "-_"
            for c in nonce
        )
        or len(signature) > 256
    ):
        return _error("Invalid request proof", 400)

    now = int(time.time())
    if abs(now - int(stamp)) > 90:
        _wccr_auth401_diagnostic('SESSION', 'TIMESTAMP_OUT_OF_RANGE')
        return _error("Request expired", 401)

    try:
        proof = base64.b64decode(
            signature, validate=True
        )
    except (ValueError, binascii.Error):
        return _error("Invalid signature", 400)

    if not 8 <= len(proof) <= 80:
        return _error("Invalid signature", 400)

    token_hash = hashlib.sha256(
        token.encode("utf-8")
    ).hexdigest()

    try:
        with closing(_connection()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    """
                    SELECT s.user_id, d.public_key,
                           d.key_algorithm
                    FROM mobile_sessions_v369 s
                    JOIN mobile_registered_devices d
                      ON d.user_id=s.user_id
                     AND d.device_id=s.device_id
                    WHERE s.session_hash=?
                      AND s.device_id=?
                      AND s.revoked=0
                      AND s.expires_at>?
                      AND d.status='active'
                    LIMIT 1
                    """,
                    (token_hash, did, now),
                ).fetchone()

                if row is None:
                    # WCCR_MOBILE_V37_STEP336M1
                    try:
                        _m_token = conn.execute(
                            'SELECT COUNT(*) FROM mobile_sessions_v369 '
                            'WHERE session_hash=?', (token_hash,)
                        ).fetchone()[0]
                        _m_pair = conn.execute(
                            'SELECT COUNT(*) FROM mobile_sessions_v369 '
                            'WHERE session_hash=? AND device_id=?',
                            (token_hash, did)
                        ).fetchone()[0]
                        _m_valid = conn.execute(
                            'SELECT COUNT(*) FROM mobile_sessions_v369 '
                            'WHERE session_hash=? AND device_id=? '
                            'AND revoked=0 AND expires_at>?',
                            (token_hash, did, now)
                        ).fetchone()[0]
                        _m_device = conn.execute(
                            'SELECT COUNT(*) FROM mobile_registered_devices '
                            'WHERE device_id=? AND status=?',
                            (did, 'active')
                        ).fetchone()[0]
                        import datetime as _m_dt
                        import pathlib as _m_path
                        _m_file = (
                            _m_path.Path(__file__).resolve().parent.parent /
                            'WCCR_MOBILE_V37_SESSION_LOOKUP_DIAGNOSTIC.txt'
                        )
                        with _m_file.open('a', encoding='utf-8') as _m_out:
                            _m_out.write(
                                _m_dt.datetime.now(_m_dt.timezone.utc).isoformat()
                                + ' API=SESSION'
                                + ' TOKEN_MATCH=' + str(bool(_m_token))
                                + ' DEVICE_MATCH=' + str(bool(_m_pair))
                                + ' SESSION_ACTIVE=' + str(bool(_m_valid))
                                + ' DEVICE_ACTIVE=' + str(bool(_m_device))
                                + '\n'
                            )
                    except Exception:
                        pass
                    conn.rollback()
                    _wccr_auth401_diagnostic('SESSION', 'SESSION_DEVICE_LOOKUP_FAILED')
                    return _error("Unauthorized", 401)

                uid, public_key, algorithm = row

                user = db.session.get(User, uid)
                if (
                    user is None
                    or not EmployeeTimeTrackingService.eligible(
                        user
                    )
                ):
                    conn.rollback()
                    _wccr_auth401_diagnostic('SESSION', 'EMPLOYEE_NOT_ELIGIBLE')
                    return _error("Unauthorized", 401)

                message = (
                    "WCCR-MOBILE-REQUEST-V1\n"
                    "GET\n"
                    "/api/mobile/v2/session/status\n"
                    + str(uid) + "\n"
                    + did + "\n"
                    + stamp + "\n"
                    + nonce + "\n"
                    + token_hash + "\n"
                    + hashlib.sha256(b"").hexdigest()
                ).encode("utf-8")

                try:
                    verified = verify_versioned_signature(
                        algorithm,
                        public_key,
                        message,
                        proof,
                    )
                except Exception:
                    verified = False

                if not verified:
                    conn.rollback()
                    return _error(
                        "Invalid device proof", 403
                    )

                if not ms.consume_nonce(
                    conn, token, nonce
                ):
                    conn.rollback()
                    return _error(
                        "Request already used", 409
                    )

                conn.commit()

            except BaseException:
                conn.rollback()
                raise

        response = jsonify({
            "active": True,
            "user_id": uid,
            "device_id": did,
            "server_time": now,
        })
        response.headers["Cache-Control"] = "no-store"
        return response

    except (sqlite3.Error, RuntimeError, ValueError):
        current_app.logger.exception(
            "V369 session status service error"
        )
        return _error(
            "Session service unavailable", 503
        )

# WCCR_V37_STEP335C_GEOFENCE_API
from mobile_api.geofence_mobile_api_v37 import (
    register_mobile_geofence_v37,
)
register_mobile_geofence_v37(
    mobile_employee_v25_bp,
    _connection,
)

# WCCR_V433_QUICK_API_ACTIVE_V1
from mobile_api.mobile_quick_routes_v433 import register as _register_quick_v433
_register_quick_v433(mobile_employee_v25_bp, globals())



def _wccr_v4375_replacement_allowed(conn, uid, did):
    from mobile_api.replacement_policy_v4379 import (
        registration_allowed,
    )
    row = conn.execute(
        "SELECT status FROM mobile_registered_devices "
        "WHERE user_id=? AND device_id=?",
        (uid, did)
    ).fetchone()
    return bool(
        row and row[0] == "revoked"
        and registration_allowed(conn, uid)
    )
