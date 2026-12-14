"""Signed fingerprint terminal attendance HTTP service.

Uses the existing guarded terminal session authorization.
No standalone authentication, commit or rollback.
Routes are registered separately by the ERP runtime.
"""

import json
import sqlite3

from services import terminal_session_http_v1 as session_http
from services import terminal_session_crypto_v1 as crypto

from services.terminal_session_runtime_guard_v1 import (
    GuardedTerminalSessionAuthorization,
)

from services.terminal_attendance_payload_v1 import (
    ACTIONS,
    canonical_bytes,
    decode_signed,
)

from services.terminal_attendance_v1 import (
    execute_attendance,
)

from services.terminal_storage_v1 import (
    resolve_fingerprint,
)

from services.terminal_employee_delete_attendance_v1 import (
    require_employee_attendance_allowed,
)

from services.terminal_maintenance_http_v1 import (
    SESSION_FIELDS,
)

IDENTIFY_PATH = "/api/mobile/v2/terminal/attendance/identify"
CLOCK_IN_PATH = "/api/mobile/v2/terminal/attendance/clock-in"
CLOCK_OUT_PATH = "/api/mobile/v2/terminal/attendance/clock-out"


def parse_request(raw, action):

    crypto.require(action in ACTIONS)

    value = session_http.decode_json(
        raw,
        max_bytes=session_http.MAX_REQUEST_BYTES,
    )

    session_http.exact_fields(
        value,
        SESSION_FIELDS | {"payload"},
    )

    envelope = {
        key: value[key]
        for key in SESSION_FIELDS
    }

    data = session_http.parse_status(
        json.dumps(
            envelope,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )

    try:
        data["payload"] = canonical_bytes(
            action,
            value["payload"],
        )

    except (ValueError, TypeError) as exc:
        raise crypto.SessionRejected(
            "Attendance payload rejected"
        ) from exc

    data["action"] = ACTIONS[action]

    return data


def identify_employee(connection, *, terminal_uid, fingerprint_id):

    crypto.require(connection.in_transaction)

    user_id = resolve_fingerprint(
        connection,
        terminal_uid,
        fingerprint_id,
    )

    crypto.require(
        type(user_id) is int and user_id > 0
    )

    require_employee_attendance_allowed(
        connection,
        user_id=user_id,
    )

    rows = connection.execute("""
        SELECT id
        FROM employee_time_shifts
        WHERE user_id=?
          AND ended_at IS NULL
        ORDER BY id
        LIMIT 2
    """, (user_id,)).fetchall()

    crypto.require(len(rows) <= 1)

    shift_id = rows[0][0] if rows else None

    if shift_id is not None:
        crypto.require(
            type(shift_id) is int and shift_id > 0
        )

    return {
        "user_id": user_id,
        "clocked_in": shift_id is not None,
        "shift_id": shift_id,
        "available_action": (
            "out" if shift_id is not None else "in"
        ),
    }



# WCCR_EMPLOYEE_NAME_V1
def _attendance_display_identity(connection, identity):
    import unicodedata

    row = connection.execute(
        'SELECT username FROM "user" WHERE id=?',
        (identity["user_id"],),
    ).fetchone()

    # Preserve the legacy response if a usable name is absent.
    if row is None or type(row[0]) is not str:
        return identity

    name = row[0].strip()

    if not name:
        return identity

    try:
        length = len(name.encode("utf-16-le")) // 2
    except UnicodeError:
        return identity

    if length > 120:
        return identity

    forbidden = {"Cc", "Cf", "Cs", "Zl", "Zp"}

    if any(
        unicodedata.category(char) in forbidden
        for char in name
    ):
        return identity

    result = dict(identity)
    result["employee_name"] = name

    return result



# WCCR_TERMINAL_EMPLOYEE_PHOTO_V1
# Optional presentation data after verified employee identification.
# No public URL, no fingerprint data, no attendance mutation.

def _attendance_photo_identity(connection, identity):
    try:
        import base64
        import io
        import json
        from pathlib import Path
        from PIL import Image
        from services.terminal_employee_photo_v1 import EmployeePhotoStore

        if not isinstance(identity, dict):
            return identity

        user_id = identity.get("user_id")

        if type(user_id) is not int or user_id <= 0:
            return identity

        # Resolve the photo store from the actual SQLite database.
        database_path = None

        for row in connection.execute("PRAGMA database_list"):
            if row[1] == "main":
                database_path = row[2]
                break

        if not database_path:
            return identity

        database = Path(database_path).resolve()

        if database.name.lower() != "inventory.db":
            return identity

        photo_store = EmployeePhotoStore(database.parent)
        raw = photo_store.read(user_id)

        if not raw or len(raw) > 8 * 1024 * 1024:
            return identity

        with Image.open(io.BytesIO(raw)) as opened:
            if opened.format != "JPEG":
                return identity

            width, height = opened.size

            if not (32 <= width <= 512 and 32 <= height <= 512):
                return identity

            if getattr(opened, "n_frames", 1) != 1:
                return identity

            opened.load()
            image = opened.convert("RGB")

        for size in (256, 192, 160):
            thumbnail = image.copy()

            thumbnail.thumbnail(
                (size, size),
                Image.Resampling.LANCZOS,
            )

            if min(thumbnail.size) < 32:
                continue

            for quality in (85, 75, 65, 55, 45, 35):
                buffer = io.BytesIO()

                thumbnail.save(
                    buffer,
                    format="JPEG",
                    quality=quality,
                    optimize=True,
                )

                jpeg = buffer.getvalue()

                if not (4 <= len(jpeg) <= 10240):
                    continue

                encoded = base64.b64encode(jpeg).decode("ascii")

                if len(encoded) > 13656:
                    continue

                result = dict(identity)
                result["employee_photo"] = encoded

                # Conservative response size check for Android decoder.
                wire = json.dumps(
                    result,
                    ensure_ascii=True,
                    sort_keys=True,
                ).encode("utf-8")

                if len(wire) > 16384:
                    continue

                return result

        return identity

    except Exception:
        # Optional photo failure must never block attendance.
        return identity


class AttendanceHttpService:

    def execute(self, conn, data, action):

        crypto.require(action in ACTIONS)
        crypto.require(type(data) is dict)

        request = dict(data)

        expected_action = ACTIONS[action]

        crypto.require(
            request.get("action") == expected_action
        )

        def operation(connection, context, signed_payload):

            crypto.require(connection is conn)
            crypto.require(connection.in_transaction)

            crypto.require(
                connection.execute(
                    "PRAGMA foreign_keys"
                ).fetchone()[0] == 1
            )

            crypto.require(
                connection.execute(
                    "PRAGMA recursive_triggers"
                ).fetchone()[0] == 1
            )

            crypto.require(
                context.get("action") == expected_action
            )

            for field in (
                "terminal_uid",
                "scanner_uid",
                "key_id",
                "session_id",
                "request_id",
            ):
                crypto.require(
                    context.get(field) == request[field]
                )

            try:

                payload = decode_signed(
                    action,
                    signed_payload,
                )

                terminal_uid = context["terminal_uid"]
                fingerprint_id = payload["fingerprint_id"]

                identity = identify_employee(
                    connection,
                    terminal_uid=terminal_uid,
                    fingerprint_id=fingerprint_id,
                )

                if action == "attendance.identify":
                    return _attendance_photo_identity(
                        connection,
                        _attendance_display_identity(
                            connection, identity
                        ),
                    )

                direction = (
                    "in"
                    if action == "attendance.clock_in"
                    else "out"
                )

                def authorize(
                    db, *,
                    terminal_uid,
                    fingerprint_id,
                    user_id,
                    action,
                ):
                    return (
                        db is connection
                        and db.in_transaction
                        and terminal_uid == context["terminal_uid"]
                        and fingerprint_id == payload["fingerprint_id"]
                        and user_id == identity["user_id"]
                        and action == direction
                        and context["action"] == expected_action
                    )

                return execute_attendance(
                    connection,
                    terminal_uid=terminal_uid,
                    fingerprint_id=fingerprint_id,
                    action=direction,
                    expected_shift_id=payload.get(
                        "expected_shift_id"
                    ),
                    authorize=authorize,
                )

            except (
                ValueError,
                TypeError,
                KeyError,
                PermissionError,
                sqlite3.IntegrityError,
            ) as exc:

                raise crypto.SessionRejected(
                    "Attendance operation rejected"
                ) from exc

        result = GuardedTerminalSessionAuthorization(
            conn
        ).execute(
            **request,
            expected_action=expected_action,
            operation=operation,
        )

        if action == "attendance.clock_out":
            return _wccr_attach_closed_shift_summary(
                conn,
                result,
            )

        return result

    def dispatch(self, action):

        crypto.require(action in ACTIONS)

        return session_http.dispatch(
            lambda raw: parse_request(raw, action),
            lambda conn, data: self.execute(
                conn,
                data,
                action,
            ),
        )

    def identify_http(self):
        return self.dispatch("attendance.identify")

    def clock_in_http(self):
        return self.dispatch("attendance.clock_in")

    def clock_out_http(self):
        return self.dispatch("attendance.clock_out")



# WCCR_POST_COMMIT_SUMMARY_V1
# Optional display data. Never change attendance results.

def _wccr_summary_runtime():
    from flask import current_app

    app = current_app._get_current_object()
    extension = app.extensions.get("sqlalchemy")

    if extension is None:
        raise RuntimeError("SQLAlchemy unavailable")

    db = getattr(extension, "db", extension)

    if not hasattr(db, "session"):
        raise RuntimeError("SQLAlchemy session unavailable")

    return db, app


def _wccr_summary_calculate(
    db, app, *, user_id, shift_id, started_at, ended_at
):
    from datetime import datetime, timezone
    from services.terminal_shift_summary_erp_v1 import (
        calculate_terminal_summary,
    )

    return calculate_terminal_summary(
        db,
        app,
        user_id=user_id,
        shift_id=shift_id,
        started_at=started_at,
        ended_at=ended_at,
        now=datetime.now(timezone.utc),
    )


def _wccr_attach_closed_shift_summary(conn, result):

    try:
        if conn.in_transaction:
            return result

        if type(result) is not dict:
            return result

        if result.get("action") != "out":
            return result

        if result.get("event_created") is not True:
            return result

        user_id = result.get("user_id")
        shift_id = result.get("shift_id")

        if type(user_id) is not int or user_id <= 0:
            return result

        if type(shift_id) is not int or shift_id <= 0:
            return result

        row = conn.execute(
            """
            SELECT started_at, ended_at
            FROM employee_time_shifts
            WHERE id = ?
              AND user_id = ?
              AND ended_at IS NOT NULL
            """,
            (shift_id, user_id),
        ).fetchone()

        if row is None or conn.in_transaction:
            return result

        db, app = _wccr_summary_runtime()

        summary = _wccr_summary_calculate(
            db,
            app,
            user_id=user_id,
            shift_id=shift_id,
            started_at=row[0],
            ended_at=row[1],
        )

        if type(summary) is not dict:
            return result

        if summary.get("version") != 1:
            return result

        if summary.get("user_id") != user_id:
            return result

        if summary.get("shift_id") != shift_id:
            return result

        if summary.get("calculation_only") is not True:
            return result

        if summary.get("payroll_approved") is not False:
            return result

        if summary.get("scope") != "workday":
            return result

        import json

        encoded = json.dumps(
            summary,
            ensure_ascii=True,
            separators=(",", ":"),
            allow_nan=False,
        )

        if not 0 < len(encoded) <= 2048:
            return result

        enriched = dict(result)
        enriched["shift_summary_v1"] = encoded

        return enriched

    except Exception as exc:
        try:
            from flask import current_app

            current_app.logger.warning(
                "WCCR_TERMINAL_SUMMARY_UNAVAILABLE: %s",
                type(exc).__name__,
            )
        except Exception:
            pass

        return result
