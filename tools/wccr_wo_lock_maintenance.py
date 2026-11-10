
import argparse
import sqlite3
import sys
from pathlib import Path
from datetime import datetime, timezone, timedelta

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "instance" / "inventory.db"
LOG_PATH = ROOT / "WCCR_WO_LOCK_MAINTENANCE.log"

LOCK_TIMEOUT_SECONDS = 150


def utc_now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def log(message):
    line = f"{datetime.now().isoformat()} | {message}"

    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(dry_run=True):
    if not DB_PATH.exists():
        log("ERROR: inventory.db not found")
        return 2

    cutoff = (
        utc_now() - timedelta(seconds=LOCK_TIMEOUT_SECONDS)
    ).strftime("%Y-%m-%d %H:%M:%S.%f")

    con = sqlite3.connect(
        str(DB_PATH),
        timeout=2
    )

    try:
        con.execute("PRAGMA busy_timeout=2000")

        if dry_run:
            con.execute("BEGIN")
        else:
            con.execute("BEGIN IMMEDIATE")

        total = con.execute("""
            SELECT COUNT(*)
            FROM work_order_edit_session
        """).fetchone()[0]

        stale = con.execute("""
            SELECT COUNT(*)
            FROM work_order_edit_session
            WHERE last_seen_at < ?
        """, (cutoff,)).fetchone()[0]

        if dry_run:
            con.rollback()

            log(
                f"DRY RUN | total={total} "
                f"stale={stale} deleted=0"
            )

            return 0

        cursor = con.execute("""
            DELETE FROM work_order_edit_session
            WHERE last_seen_at < ?
        """, (cutoff,))

        deleted = cursor.rowcount
        con.commit()

        log(
            f"CLEANUP PASS | total_before={total} "
            f"stale={stale} deleted={deleted}"
        )

        return 0

    except sqlite3.OperationalError as exc:
        con.rollback()
        log(f"SQLITE BUSY/ERROR | {exc}")
        return 3

    except Exception as exc:
        con.rollback()
        log(f"ERROR | {type(exc).__name__}: {exc}")
        return 4

    finally:
        con.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true"
    )

    parser.add_argument(
        "--cleanup",
        action="store_true"
    )

    args = parser.parse_args()

    if args.cleanup == args.dry_run:
        parser.error(
            "Specify exactly one: --dry-run or --cleanup"
        )

    sys.exit(run(dry_run=args.dry_run))
