
import re
import sqlite3

from services.terminal_admin_v1 import TerminalAdminService


def normalize_terminal(display_name, scanner_uid):
    if not isinstance(display_name, str):
        raise ValueError("Invalid terminal name")

    if not isinstance(scanner_uid, str):
        raise ValueError("Invalid scanner UID")

    name = display_name.strip()
    scanner = scanner_uid.strip().upper().replace("-", ":")

    if not 1 <= len(name) <= 80:
        raise ValueError("Invalid terminal name")

    if any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise ValueError("Invalid terminal name")

    if not re.fullmatch(
        r"[0-9A-F]{2}(?::[0-9A-F]{2}){5}",
        scanner
    ):
        raise ValueError("Invalid scanner MAC address")

    if scanner in (
        "00:00:00:00:00:00",
        "FF:FF:FF:FF:FF:FF"
    ):
        raise ValueError("Invalid scanner MAC address")

    return name, scanner


class TerminalCatalogService(TerminalAdminService):

    def add_terminal(
        self, actor, display_name, scanner_uid
    ):
        name, scanner = normalize_terminal(
            display_name, scanner_uid
        )

        # UID collisions are rejected by the existing
        # atomic registration service and database.
        # Retry only if another registration used
        # the proposed UID.

        for attempt in range(5):

            rows = self.db.execute(
                "SELECT terminal_uid FROM wccr_terminals_v1"
            ).fetchall()

            used = set(row[0] for row in rows)

            number = 1

            while True:
                uid = "WCCR-TERMINAL-%02d" % number

                if uid not in used:
                    break

                number += 1

            try:
                return self.register_terminal(
                    actor,
                    uid,
                    name,
                    scanner,
                    "Device Management registration"
                )

            except sqlite3.IntegrityError:

                scanner_exists = self.db.execute(
                    "SELECT 1 FROM wccr_terminals_v1 "
                    "WHERE scanner_uid=?",
                    (scanner,)
                ).fetchone()

                if scanner_exists:
                    raise ValueError(
                        "Scanner is already registered"
                    )

                uid_exists = self.db.execute(
                    "SELECT 1 FROM wccr_terminals_v1 "
                    "WHERE terminal_uid=?",
                    (uid,)
                ).fetchone()

                if not uid_exists:
                    raise

        raise RuntimeError(
            "Concurrent registration. Try again."
        )
