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


# WCCR_SHARED_LUNCH_READER_V3

_V3_ALLOCATION_KEY = "_wccr_lunch_allocation_v3"

_attach_allocations_legacy_v1 = attach_allocations
_project_daily_report_legacy_v1 = project_daily_report


def attach_allocations(conn, rows):
    from services.attendance_lunch_recalculation_v3 import (
        current_allocation,
    )

    rows = _attach_allocations_legacy_v1(conn, rows)

    if not rows:
        return rows

    selected = []

    for row in rows:
        row.pop(_V3_ALLOCATION_KEY, None)

        allocation = current_allocation(
            conn,
            row["user_id"],
            row["date"],
        )

        if allocation is not None:
            row[_V3_ALLOCATION_KEY] = allocation
            selected.append(row)

    if selected:
        load_revision_context(conn, selected)
        load_pending_corrections(conn, selected)

    return rows


def project_daily_report(row, daily, *, today):
    allocation = row.get(_V3_ALLOCATION_KEY)

    if allocation is None:
        return _project_daily_report_legacy_v1(
            row, daily, today=today
        )

    result = dict(daily)

    recorded = result.get("recorded_worked_seconds")
    recorded_lunch = result.get("recorded_lunch_seconds")

    def review(reason):
        if (
            type(recorded) is int
            and recorded >= 0
            and type(recorded_lunch) is int
            and recorded_lunch >= 0
        ):
            result["worked_seconds"] = recorded
            result["lunch_seconds"] = recorded_lunch
            result["auto_lunch_seconds"] = 0

        result["partial"] = True
        result["status"] = "Partial / Review"
        result["lunch_v3_status"] = reason
        result["calculation_only"] = True
        result["payroll_approved"] = False

        return result

    if (
        result.get("available") is not True
        or result.get("partial")
        or result.get("open")
        or row.get(PENDING_KEY) is not False
        or row["date"] >= today.isoformat()
    ):
        return review("attendance_review_required")

    try:
        fingerprint = attendance_fingerprint(row)
    except (KeyError, TypeError, ValueError):
        return review("invalid_attendance")

    if fingerprint != allocation["attendance_fingerprint"]:
        return review("attendance_changed")

    proposed = allocation["proposed_lunch_seconds"]
    estimated = allocation["estimated_worked_seconds"]

    if (
        type(recorded) is not int
        or type(recorded_lunch) is not int
        or type(proposed) is not int
        or type(estimated) is not int
        or recorded < 0
        or recorded_lunch < 0
        or not 0 <= proposed <= recorded
        or estimated != recorded - proposed
    ):
        return review("invalid_allocation")

    accepted_ids = set(result["accepted_shift_ids"])

    if not accepted_ids:
        return review("no_active_shifts")

    if any(
        part.get("has_idle")
        or part.get("requires_review")
        or part.get("unverified")
        or part.get("open")
        for part in row["parts"]
        if part["shift_id"] in accepted_ids
    ):
        return review("shift_review_required")

    result.update({
        "worked_seconds": estimated,
        "lunch_seconds": recorded_lunch + proposed,
        "auto_lunch_seconds": proposed,
        "lunch_v3_status": "applied",
        "lunch_v3_allocation_id": allocation["id"],
        "lunch_v3_policy_version_id":
            allocation["policy_version_id"],
        "status": (
            "Auto Lunch Estimate"
            if proposed else "Calculated"
        ),
        "calculation_only": True,
        "payroll_approved": False,
    })

    return result

# END WCCR_SHARED_LUNCH_READER_V3


# WCCR_SHIFT_POLICY_ACTIVATION_V3

_attach_allocations_with_v3 = attach_allocations
_project_daily_report_with_v3 = project_daily_report

_SHIFT_POLICY_KEY = "_wccr_shift_policy_versions_v3"


def attach_allocations(conn, rows):
    from services.auto_lunch_policy_storage_v3 import load_version

    rows = _attach_allocations_with_v3(conn, rows)

    if not rows:
        return rows

    shift_ids = sorted({
        part["shift_id"]
        for row in rows
        for part in row["parts"]
        if part.get("status") != "voided"
    })

    snapshots = {}
    policies = {}

    for offset in range(0, len(shift_ids), 500):
        chunk = shift_ids[offset:offset + 500]
        placeholders = ",".join("?" for _ in chunk)

        records = conn.execute(
            "SELECT shift_id, policy_version_id "
            "FROM employee_time_shift_lunch_policy_v3 "
            "WHERE shift_id IN (" + placeholders + ")",
            chunk,
        ).fetchall()

        for shift_id, version_id in records:
            if version_id not in policies:
                policies[version_id] = load_version(
                    conn, version_id
                )["policy"]

            snapshots[shift_id] = (
                version_id, policies[version_id]
            )

    selected = []

    for row in rows:
        row[_SHIFT_POLICY_KEY] = {
            part["shift_id"]: snapshots[part["shift_id"]]
            for part in row["parts"]
            if part["shift_id"] in snapshots
        }

        if row[_SHIFT_POLICY_KEY]:
            selected.append(row)

    if selected:
        load_pending_corrections(conn, selected)

    return rows


def project_daily_report(row, daily, *, today):
    from services.auto_lunch_policy_v3 import (
        calculate_lunch_estimate,
    )

    # Explicit historical allocations always take priority.
    if (
        row.get(_V3_ALLOCATION_KEY) is not None
        or row.get(ALLOCATION_KEY) is not None
    ):
        return _project_daily_report_with_v3(
            row, daily, today=today
        )

    snapshots = row.get(_SHIFT_POLICY_KEY, {})

    if not snapshots:
        return _project_daily_report_with_v3(
            row, daily, today=today
        )

    result = dict(daily)

    if result.get("available") is not True:
        return result

    recorded = result["recorded_worked_seconds"]
    lunch = result["recorded_lunch_seconds"]

    if (
        type(recorded) is not int
        or recorded < 0
        or type(lunch) is not int
        or lunch < 0
    ):
        raise ValueError("Invalid recorded attendance")

    # Reset the legacy estimate before calculating V3.
    result.update({
        "worked_seconds": recorded,
        "lunch_seconds": lunch,
        "auto_lunch_seconds": 0,
        "calculation_only": True,
        "payroll_approved": False,
    })

    accepted_ids = set(result["accepted_shift_ids"])

    parts = [
        part for part in row["parts"]
        if part["shift_id"] in accepted_ids
        and part.get("status") != "voided"
    ]

    if not parts:
        return result

    def review(reason):
        result["partial"] = True
        result["status"] = "Partial / Review"
        result["lunch_v3_status"] = reason
        return result

    if (
        result.get("partial")
        or result.get("open")
        or row.get(PENDING_KEY) is not False
        or any(
            part.get("has_idle")
            or part.get("requires_review")
            or part.get("unverified")
            or part.get("open")
            for part in parts
        )
    ):
        return review("attendance_review_required")

    # WCCR_CLOSED_TODAY_AUTO_LUNCH_V1
    if row["date"] > today.isoformat():
        result["status"] = "Preliminary"
        return result

    if not all(
        part["shift_id"] in snapshots
        for part in parts
    ):
        return review("mixed_legacy_and_v3_shifts")

    if not all(
        part.get("auto_lunch_enabled")
        for part in parts
    ):
        result["status"] = "Calculated"
        return result

    first = min(
        parts,
        key=lambda part: (
            part["daily_start"],
            part["shift_id"],
        )
    )

    version_id, policy = snapshots[first["shift_id"]]

    estimate = calculate_lunch_estimate(
        worked_seconds=recorded,
        recorded_lunch_seconds=lunch,
        enabled=True,
        policy=policy,
    )

    proposed = estimate["proposed_lunch_seconds"]

    result.update({
        "worked_seconds":
            estimate["estimated_worked_seconds"],
        "lunch_seconds":
            estimate["estimated_total_lunch_seconds"],
        "auto_lunch_seconds": proposed,
        "lunch_v3_policy_version_id": version_id,
        "lunch_v3_status": "policy_estimate",
        "status": (
            "Auto Lunch Estimate"
            if proposed else "Calculated"
        ),
        "calculation_only": True,
        "payroll_approved": False,
    })

    return result

# END WCCR_SHIFT_POLICY_ACTIVATION_V3
