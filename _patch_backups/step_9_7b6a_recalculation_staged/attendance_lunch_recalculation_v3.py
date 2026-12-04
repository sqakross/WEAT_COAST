import json
import hashlib
from datetime import date, datetime, timezone

from services.auto_lunch_policy_v3 import (
    calculate_lunch_estimate,
)
from services.auto_lunch_policy_storage_v3 import (
    load_version,
)

TABLE = "employee_time_lunch_recalculation_v3"


def require_transaction(conn):
    if not conn.in_transaction:
        raise RuntimeError("Active transaction required")


def stamp():
    return datetime.now(timezone.utc).isoformat(
        timespec="microseconds"
    )


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(value):
    return hashlib.sha256(
        canonical(value).encode("utf-8")
    ).hexdigest()


def positive_id(value):
    if type(value) is not int or value <= 0:
        raise ValueError("Invalid ID")
    return value


def create_schema(conn):
    require_transaction(conn)

    conn.execute(
        '''
        CREATE TABLE IF NOT EXISTS
        employee_time_lunch_recalculation_v3 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id TEXT NOT NULL,
            user_id INTEGER NOT NULL CHECK(user_id > 0),
            work_date TEXT NOT NULL,
            policy_version_id INTEGER NOT NULL,
            attendance_fingerprint TEXT NOT NULL,
            recorded_worked_seconds INTEGER NOT NULL
                CHECK(recorded_worked_seconds >= 0),
            recorded_lunch_seconds INTEGER NOT NULL
                CHECK(recorded_lunch_seconds >= 0),
            proposed_lunch_seconds INTEGER NOT NULL
                CHECK(proposed_lunch_seconds >= 0),
            estimated_worked_seconds INTEGER NOT NULL
                CHECK(estimated_worked_seconds >= 0),
            previous_id INTEGER,
            actor_id INTEGER NOT NULL CHECK(actor_id > 0),
            created_at TEXT NOT NULL,
            reason TEXT NOT NULL,
            undone_at TEXT,
            undone_by INTEGER,
            undo_reason TEXT,
            UNIQUE(batch_id, user_id, work_date),
            CHECK(
                estimated_worked_seconds +
                proposed_lunch_seconds =
                recorded_worked_seconds
            ),
            FOREIGN KEY(policy_version_id)
                REFERENCES employee_time_auto_lunch_policy_v3(id),
            FOREIGN KEY(previous_id)
                REFERENCES employee_time_lunch_recalculation_v3(id)
        )
        '''
    )

    conn.execute(
        '''
        CREATE INDEX IF NOT EXISTS
        ix_wccr_lunch_recalc_v3_day
        ON employee_time_lunch_recalculation_v3
        (user_id, work_date, id)
        '''
    )


def current_allocation(conn, user_id, work_date):
    row = conn.execute(
        '''
        SELECT id, policy_version_id,
               attendance_fingerprint,
               proposed_lunch_seconds,
               estimated_worked_seconds
        FROM employee_time_lunch_recalculation_v3
        WHERE user_id=? AND work_date=?
          AND undone_at IS NULL
        ORDER BY id DESC LIMIT 1
        ''',
        (user_id, work_date),
    ).fetchone()

    if row is None:
        return None

    return {
        "id": row[0],
        "policy_version_id": row[1],
        "attendance_fingerprint": row[2],
        "proposed_lunch_seconds": row[3],
        "estimated_worked_seconds": row[4],
    }


def preview_day(conn, day, *, policy_version_id):
    uid = positive_id(day["user_id"])
    work_date = day["work_date"]

    if date.fromisoformat(work_date).isoformat() != work_date:
        raise ValueError("Invalid work date")

    guards = (
        "historical",
        "employee_eligible",
        "payroll_editable",
        "attendance_verified",
        "waivers_resolved",
        "no_pending_correction",
        "no_overlap",
        "no_open_shift",
        "no_idle_review",
    )

    for name in guards:
        if day.get(name) is not True:
            return {
                "status": "skipped",
                "reason": name,
                "user_id": uid,
                "work_date": work_date,
            }

    fingerprint = day["attendance_fingerprint"]

    if (
        not isinstance(fingerprint, str)
        or len(fingerprint) != 64
        or any(c not in "0123456789abcdef"
               for c in fingerprint)
    ):
        raise ValueError("Invalid attendance fingerprint")

    active_ids = day["accepted_shift_ids"]

    if not active_ids:
        return {
            "status": "skipped",
            "reason": "no_active_shifts",
            "user_id": uid,
            "work_date": work_date,
        }

    for shift_id in active_ids:
        positive_id(shift_id)

    if len(active_ids) != len(set(active_ids)):
        raise ValueError("Duplicate active shift ID")

    version = load_version(conn, policy_version_id)

    result = calculate_lunch_estimate(
        worked_seconds=day["recorded_worked_seconds"],
        recorded_lunch_seconds=day["recorded_lunch_seconds"],
        enabled=True,
        policy=version["policy"],
    )

    current = current_allocation(conn, uid, work_date)

    previous = day["previous_estimate_seconds"]

    if current is not None:
        if current["attendance_fingerprint"] != fingerprint:
            return {
                "status": "skipped",
                "reason": "attendance_changed",
                "user_id": uid,
                "work_date": work_date,
            }

        previous = current["proposed_lunch_seconds"]

    if (
        type(previous) is not int
        or not 0 <= previous <= result["recorded_worked_seconds"]
    ):
        raise ValueError("Invalid previous estimate")

    return {
        "status": "ready",
        "user_id": uid,
        "work_date": work_date,
        "policy_version_id": policy_version_id,
        "attendance_fingerprint": fingerprint,
        "accepted_shift_ids": sorted(active_ids),
        "previous_id": current["id"] if current else None,
        "previous_estimate_seconds": previous,
        "recorded_worked_seconds":
            result["recorded_worked_seconds"],
        "recorded_lunch_seconds":
            result["recorded_lunch_seconds"],
        "proposed_lunch_seconds":
            result["proposed_lunch_seconds"],
        "estimated_worked_seconds":
            result["estimated_worked_seconds"],
        "calculation_only": True,
        "payroll_approved": False,
    }


def preview_batch(conn, days, *, policy_version_id):
    results = [
        preview_day(
            conn, day,
            policy_version_id=policy_version_id,
        )
        for day in days
    ]

    results.sort(
        key=lambda item: (
            item["user_id"], item["work_date"]
        )
    )

    keys = [
        (item["user_id"], item["work_date"])
        for item in results
    ]

    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate employee workday")

    payload = {
        "policy_version_id": policy_version_id,
        "days": results,
    }

    return {
        "payload": payload,
        "preview_digest": digest(payload),
    }


def validate_write(actor_id, reason, verified_authorized):
    if verified_authorized is not True:
        raise PermissionError("Recalculation denied")

    positive_id(actor_id)

    if (
        not isinstance(reason, str)
        or not reason.strip()
        or len(reason.strip()) > 1000
    ):
        raise ValueError("Invalid reason")


def apply_batch(
    conn,
    *,
    days,
    policy_version_id,
    expected_digest,
    batch_id,
    actor_id,
    reason,
    verified_authorized,
):
    require_transaction(conn)

    validate_write(
        actor_id, reason, verified_authorized
    )

    if (
        not isinstance(batch_id, str)
        or not batch_id.strip()
        or len(batch_id) > 128
    ):
        raise ValueError("Invalid batch ID")

    existing = conn.execute(
        '''
        SELECT COUNT(*)
        FROM employee_time_lunch_recalculation_v3
        WHERE batch_id=?
        ''',
        (batch_id,),
    ).fetchone()[0]

    if existing:
        raise RuntimeError("Batch already applied")

    fresh = preview_batch(
        conn, days,
        policy_version_id=policy_version_id,
    )

    if fresh["preview_digest"] != expected_digest:
        raise RuntimeError("Preview is stale")

    conn.execute("SAVEPOINT wccr_lunch_apply_v3")

    inserted = 0

    try:
        for item in fresh["payload"]["days"]:
            if item["status"] != "ready":
                continue

            if (
                item["previous_estimate_seconds"] ==
                item["proposed_lunch_seconds"]
            ):
                continue

            conn.execute(
                '''
                INSERT INTO employee_time_lunch_recalculation_v3
                (
                    batch_id, user_id, work_date,
                    policy_version_id,
                    attendance_fingerprint,
                    recorded_worked_seconds,
                    recorded_lunch_seconds,
                    proposed_lunch_seconds,
                    estimated_worked_seconds,
                    previous_id, actor_id,
                    created_at, reason
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''',
                (
                    batch_id,
                    item["user_id"],
                    item["work_date"],
                    policy_version_id,
                    item["attendance_fingerprint"],
                    item["recorded_worked_seconds"],
                    item["recorded_lunch_seconds"],
                    item["proposed_lunch_seconds"],
                    item["estimated_worked_seconds"],
                    item["previous_id"],
                    actor_id,
                    stamp(),
                    reason.strip(),
                ),
            )

            inserted += 1

        conn.execute("RELEASE wccr_lunch_apply_v3")

    except Exception:
        conn.execute("ROLLBACK TO wccr_lunch_apply_v3")
        conn.execute("RELEASE wccr_lunch_apply_v3")
        raise

    return inserted


def undo_batch(
    conn,
    *,
    batch_id,
    actor_id,
    reason,
    verified_authorized,
    day_is_editable,
):
    require_transaction(conn)

    validate_write(
        actor_id, reason, verified_authorized
    )

    rows = conn.execute(
        '''
        SELECT id, user_id, work_date
        FROM employee_time_lunch_recalculation_v3
        WHERE batch_id=? AND undone_at IS NULL
        ORDER BY id
        ''',
        (batch_id,),
    ).fetchall()

    if not rows:
        raise ValueError("No active batch records")

    for allocation_id, uid, work_date in rows:
        if day_is_editable(uid, work_date) is not True:
            raise PermissionError("Protected payroll day")

        current = current_allocation(
            conn, uid, work_date
        )

        if current is None or current["id"] != allocation_id:
            raise RuntimeError("Newer recalculation exists")

    conn.execute("SAVEPOINT wccr_lunch_undo_v3")

    try:
        cursor = conn.execute(
            '''
            UPDATE employee_time_lunch_recalculation_v3
            SET undone_at=?, undone_by=?, undo_reason=?
            WHERE batch_id=? AND undone_at IS NULL
            ''',
            (
                stamp(), actor_id,
                reason.strip(), batch_id,
            ),
        )

        if cursor.rowcount != len(rows):
            raise RuntimeError("Undo count mismatch")

        conn.execute("RELEASE wccr_lunch_undo_v3")

    except Exception:
        conn.execute("ROLLBACK TO wccr_lunch_undo_v3")
        conn.execute("RELEASE wccr_lunch_undo_v3")
        raise

    return len(rows)
