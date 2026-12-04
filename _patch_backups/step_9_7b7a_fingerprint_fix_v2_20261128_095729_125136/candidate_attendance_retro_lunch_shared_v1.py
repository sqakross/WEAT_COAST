"""Shared attendance integration for saved Auto Lunch estimates."""

import hashlib
import json

from datetime import datetime, timezone

from services.attendance_retro_lunch_reader_v1 import (
    load_allocations,
    apply_saved_allocation,
)

# Remains disabled until the complete write path is verified.
RETRO_LUNCH_ENABLED = True

FINGERPRINT_TABLE = "employee_time_retro_lunch_fingerprint_v1"

ALLOCATION_KEY = "_wccr_retro_lunch_allocation_v1"
FINGERPRINT_KEY = "_wccr_retro_lunch_fingerprint_v1"

PART_KEYS = (
    "shift_id",
    "user_id",
    "date",
    "daily_start",
    "daily_end",
    "status",
    "approved_effective",
    "auto_lunch_enabled",
    "worked",
    "lunch",
    "break",
    "paid_break",
    "unpaid_break",
    "actual_work",
    "paid_time",
    "total",
    "open",
    "requires_review",
    "unverified",
    "has_idle",
    "active_pause",
)


def normalize(value):
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError("Naive attendance timestamp")

        return value.astimezone(
            timezone.utc
        ).isoformat()

    if value is None or type(value) in (
        str, int, bool
    ):
        return value

    raise ValueError("Unsupported attendance fingerprint value")


# WCCR_VOIDED_FINGERPRINT_FIX_V2
def attendance_fingerprint(row):
    parts = []

    for part in row["parts"]:
        item = {
            key: normalize(
                part[key]
                if key in part
                else (
                    None
                    if (
                        part.get("status") == "voided"
                        and key in (
                            "approved_effective",
                            "auto_lunch_enabled",
                            "paid_break",
                            "unpaid_break",
                            "actual_work",
                            "paid_time",
                        )
                    )
                    else part[key]
                )
            )
            for key in PART_KEYS
        }

        parts.append(item)

    parts.sort(
        key=lambda item: (
            item["shift_id"],
            str(item["daily_start"]),
            str(item["daily_end"])
        )
    )

    payload = {
        "version": 2,
        "revision_digest": row[REVISION_KEY],
        "user_id": row["user_id"],
        "date": row["date"],
        "needs_review": bool(row.get("needs_review")),
        "overlap": bool(row.get("overlap")),
        "unverified": bool(row.get("unverified")),
        "open": bool(row.get("open")),
        "parts": parts,
    }

    raw = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True
    ).encode("utf-8")

    return hashlib.sha256(raw).hexdigest()


def create_fingerprint_schema(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS
        employee_time_retro_lunch_fingerprint_v1 (
            allocation_id INTEGER PRIMARY KEY,
            fingerprint TEXT NOT NULL
                CHECK(length(fingerprint)=64)
        )
    """)


def save_fingerprint(conn, allocation_id, row):
    if not conn.in_transaction:
        raise RuntimeError("Active transaction required")

    fingerprint = attendance_fingerprint(row)

    existing = conn.execute(
        """
        SELECT fingerprint
        FROM employee_time_retro_lunch_fingerprint_v1
        WHERE allocation_id=?
        """,
        (allocation_id,)
    ).fetchone()

    if existing is not None:
        if existing[0] != fingerprint:
            raise RuntimeError(
                "Attendance changed; Undo required"
            )

        return fingerprint

    conn.execute(
        """
        INSERT INTO
        employee_time_retro_lunch_fingerprint_v1 (
            allocation_id,
            fingerprint
        )
        VALUES (?, ?)
        """,
        (allocation_id, fingerprint)
    )

    return fingerprint


def attach_allocations(conn, rows):
    if not RETRO_LUNCH_ENABLED or not rows:
        return rows

    dates = [row["date"] for row in rows]

    allocations = load_allocations(
        conn,
        first=min(dates),
        last=max(dates)
    )

    if not allocations:
        return rows

    exists = conn.execute(
        """
        SELECT 1 FROM sqlite_master
        WHERE type='table' AND name=?
        """,
        (FINGERPRINT_TABLE,)
    ).fetchone()

    if exists is None:
        fingerprints = {}
    else:
        fingerprints = dict(conn.execute(
            """
            SELECT f.allocation_id, f.fingerprint
            FROM employee_time_retro_lunch_fingerprint_v1 f
            JOIN employee_time_retro_lunch_v1 a
                ON a.id=f.allocation_id
            WHERE a.work_date BETWEEN ? AND ?
            """,
            (min(dates), max(dates))
        ).fetchall())

    selected_rows = [
        row for row in rows
        if (row["user_id"], row["date"])
        in allocations
    ]

    load_revision_context(conn, selected_rows)
    load_pending_corrections(conn, selected_rows)

    for row in rows:
        allocation = allocations.get(
            (row["user_id"], row["date"])
        )

        if allocation is not None:
            row[ALLOCATION_KEY] = allocation
            row[FINGERPRINT_KEY] = fingerprints.get(
                allocation["id"]
            )

    return rows


def project_daily_report(row, daily, *, today):
    if (
        RETRO_LUNCH_ENABLED
        and row.get(ALLOCATION_KEY) is not None
        and row.get(PENDING_KEY) is not False
    ):
        # WCCR_RETRO_PENDING_ESTIMATE_FIX_V1
        result = dict(daily)

        # An unavailable result must remain unavailable.
        # None is not equivalent to zero worked hours.
        if result.get("available") is False:
            result["partial"] = True
            result["status"] = "Review Required"
            result["retro_lunch_status"] = "pending_correction"
            return result

        recorded_work = result.get(
            "recorded_worked_seconds"
        )

        recorded_lunch = result.get(
            "recorded_lunch_seconds"
        )

        if (
            type(recorded_work) is not int
            or recorded_work < 0
            or type(recorded_lunch) is not int
            or recorded_lunch < 0
        ):
            raise ValueError(
                "Invalid recorded attendance totals"
            )

        # Suppress estimates, not recorded lunch.
        result["worked_seconds"] = recorded_work
        result["lunch_seconds"] = recorded_lunch
        result["auto_lunch_seconds"] = 0
        result["partial"] = True
        result["status"] = "Partial / Review"
        result["retro_lunch_status"] = "pending_correction"
        result["payroll_approved"] = False
        result["calculation_only"] = True

        return result

    if not RETRO_LUNCH_ENABLED:
        return daily

    allocation = row.get(ALLOCATION_KEY)

    if allocation is None:
        return daily

    try:
        fingerprint = attendance_fingerprint(row)
    except (KeyError, ValueError, TypeError):
        fingerprint = None

    if (
        fingerprint is None
        or fingerprint != row.get(FINGERPRINT_KEY)
    ):
        output = dict(daily)
        output["partial"] = True
        output["status"] = "Partial / Review"
        output["retro_lunch_status"] = "attendance_changed"
        return output

    if any(
        part.get("has_idle")
        for part in row["parts"]
    ):
        output = dict(daily)
        output["partial"] = True
        output["status"] = "Partial / Review"
        output["retro_lunch_status"] = "idle_review"
        return output

    output, status = apply_saved_allocation(
        daily,
        allocation,
        today=today
    )

    output["retro_lunch_status"] = status

    if status in ("applied", "already_included"):
        output["status"] = "Auto Lunch Estimate"
    else:
        output["partial"] = True
        output["status"] = "Partial / Review"

    return output


# WCCR_RETRO_REVISION_GUARD_V1

REVISION_KEY = "_wccr_retro_revision_digest_v1"


def load_revision_context(conn, rows):
    shift_ids = sorted({
        int(part["shift_id"])
        for row in rows
        for part in row["parts"]
    })

    revisions = {}
    periods = {}
    events = {}

    for offset in range(0, len(shift_ids), 400):
        batch = shift_ids[offset:offset + 400]

        marks = ",".join("?" for _ in batch)

        cursor = conn.execute(
            "SELECT * FROM employee_time_review_revisions "
            "WHERE shift_id IN (" + marks + ") "
            "ORDER BY id",
            batch
        )

        names = [
            item[0] for item in cursor.description
        ]

        for record in cursor.fetchall():
            item = dict(zip(names, record))

            revisions.setdefault(
                item["shift_id"], []
            ).append(item)

        cursor = conn.execute(
            "SELECT * FROM employee_time_events "
            "WHERE shift_id IN (" + marks + ") "
            "ORDER BY id",
            batch
        )

        names = [
            item[0] for item in cursor.description
        ]

        for record in cursor.fetchall():
            item = dict(zip(names, record))

            events.setdefault(
                item["shift_id"], []
            ).append(item)

    revision_ids = sorted({
        item["id"]
        for records in revisions.values()
        for item in records
    })

    for offset in range(0, len(revision_ids), 400):
        batch = revision_ids[offset:offset + 400]

        marks = ",".join("?" for _ in batch)

        cursor = conn.execute(
            "SELECT * FROM employee_time_review_periods "
            "WHERE revision_id IN (" + marks + ") "
            "ORDER BY id",
            batch
        )

        names = [
            item[0] for item in cursor.description
        ]

        for record in cursor.fetchall():
            item = dict(zip(names, record))

            periods.setdefault(
                item["revision_id"], []
            ).append(item)

    for row in rows:
        payload = []

        ids = sorted({
            int(part["shift_id"])
            for part in row["parts"]
        })

        for shift_id in ids:
            shift_revisions = revisions.get(
                shift_id, []
            )

            payload.append({
                "shift_id": shift_id,
                "events": events.get(shift_id, []),
                "revisions": shift_revisions,
                "periods": [
                    period
                    for revision in shift_revisions
                    for period in periods.get(
                        revision["id"], []
                    )
                ],
            })

        raw = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")

        row[REVISION_KEY] = (
            hashlib.sha256(raw).hexdigest()
        )

    return rows


# WCCR_RETRO_PENDING_GUARD_V1

PENDING_KEY = "_wccr_retro_pending_corrections_v1"

PENDING_TABLES = (
    "employee_time_review_revisions",
    "employee_time_correction_requests",
    "employee_time_interval_proposals",
    "employee_time_targeted_proposals",
)


def load_pending_corrections(conn, rows):
    shift_ids = sorted({
        int(part["shift_id"])
        for row in rows
        for part in row["parts"]
    })

    pending = set()

    if shift_ids:
        for table in PENDING_TABLES:

            for offset in range(
                0, len(shift_ids), 400
            ):
                batch = shift_ids[
                    offset:offset + 400
                ]

                marks = ",".join(
                    "?" for _ in batch
                )

                records = conn.execute(
                    "SELECT DISTINCT shift_id "
                    "FROM " + table +
                    " WHERE status=? "
                    "AND shift_id IN (" +
                    marks + ")",
                    ["pending"] + batch
                ).fetchall()

                pending.update(
                    int(record[0])
                    for record in records
                )

    for row in rows:
        row[PENDING_KEY] = any(
            int(part["shift_id"]) in pending
            for part in row["parts"]
        )

    return rows
