"""Shared attendance integration for saved Auto Lunch estimates."""

import hashlib
import json

from datetime import datetime, timezone

from services.attendance_retro_lunch_reader_v1 import (
    load_allocations,
    apply_saved_allocation,
)

# Remains disabled until the complete write path is verified.
RETRO_LUNCH_ENABLED = False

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


def attendance_fingerprint(row):
    parts = []

    for part in row["parts"]:
        item = {
            key: normalize(part[key])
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
        "version": 1,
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
