
"""WCCR persistent terminal activation protection V1.

Windows-only staged server component.

Uses a dedicated SQLite security database for shared
request admission and Windows byte-range file locks
for cross-process activation concurrency.

No ERP database access. No HTTP routes.

The storage directory must be provisioned by trusted
server administration with restricted Windows ACLs.
Never derive its path from an HTTP request.
Never delete or replace live lock files.
"""

import math
import msvcrt
import sqlite3
import time

from pathlib import Path
from contextlib import closing, contextmanager

from services.terminal_activation_gateway_v1 import (
    canonical_ip,
    terminal_identity,
    GatewayRateLimited,
    GatewayBusy,
    RATE_WINDOW_SECONDS,
    IP_REQUEST_LIMIT,
    TERMINAL_REQUEST_LIMIT,
    GLOBAL_REQUEST_LIMIT,
    MAX_PARALLEL_ACTIVATIONS,
)

SCHEMA_VERSION = 1
DATABASE_NAME = "terminal_gateway_v1.sqlite3"
BUSY_TIMEOUT_MS = 2000


class GuardUnavailable(RuntimeError):
    pass


def lock_name(index):
    return "activation_slot_%02d.lock" % index


def initialize_storage(directory):

    directory = Path(directory).resolve(strict=True)

    if not directory.is_dir():
        raise GuardUnavailable(
            "Security storage unavailable"
        )

    db_path = directory / DATABASE_NAME

    if db_path.exists():
        raise GuardUnavailable(
            "Security database already exists"
        )

    for index in range(MAX_PARALLEL_ACTIVATIONS):

        if (directory / lock_name(index)).exists():
            raise GuardUnavailable(
                "Security lock file already exists"
            )

    created = []

    try:

        # Exclusive creation: never replace existing state.
        with db_path.open("xb"):
            pass

        created.append(db_path)

        with closing(sqlite3.connect(
            str(db_path),
            timeout=2
        )) as conn:

            mode = conn.execute(
                "PRAGMA journal_mode=WAL"
            ).fetchone()[0]

            if mode.lower() != "wal":
                raise GuardUnavailable(
                    "Security WAL unavailable"
                )

            conn.execute("PRAGMA synchronous=FULL")

            conn.executescript("""
                BEGIN IMMEDIATE;

                CREATE TABLE guard_meta (
                    id INTEGER PRIMARY KEY CHECK(id=1),
                    last_ms INTEGER NOT NULL
                        CHECK(last_ms>=0)
                );

                INSERT INTO guard_meta VALUES (1,0);

                CREATE TABLE guard_events (
                    id INTEGER PRIMARY KEY,
                    scope TEXT NOT NULL
                        CHECK(scope IN ('peer','terminal')),
                    identity TEXT NOT NULL,
                    occurred_ms INTEGER NOT NULL
                        CHECK(occurred_ms>=0)
                );

                CREATE INDEX guard_events_time
                    ON guard_events(occurred_ms);

                CREATE INDEX guard_events_identity
                    ON guard_events(
                        scope,identity,occurred_ms
                    );

                PRAGMA user_version=1;

                COMMIT;
            """)

        for index in range(MAX_PARALLEL_ACTIVATIONS):

            path = directory / lock_name(index)

            with path.open("xb") as handle:

                created.append(path)

                handle.write(b"\x00")
                handle.flush()

        return db_path

    except Exception:

        # Initialization is an offline administrative operation.
        # Never invoke it while workers are running.

        for path in reversed(created):

            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

        raise


class PersistentActivationGuard:

    def __init__(self, directory, *, clock=None):

        self.directory = Path(directory).resolve(
            strict=True
        )

        self.db_path = (
            self.directory / DATABASE_NAME
        )

        self._clock = (
            clock if clock is not None
            else time.time
        )

        if not self.db_path.is_file():
            raise GuardUnavailable(
                "Security database unavailable"
            )

        for index in range(MAX_PARALLEL_ACTIVATIONS):

            path = self.directory / lock_name(index)

            if (
                not path.is_file()
                or path.stat().st_size != 1
            ):
                raise GuardUnavailable(
                    "Security lock unavailable"
                )

        with closing(self._connect()):
            pass

    def _connect(self):

        conn = None

        try:

            # mode=rw prevents silent database recreation.
            uri = self.db_path.as_uri() + "?mode=rw"

            conn = sqlite3.connect(
                uri,
                uri=True,
                timeout=BUSY_TIMEOUT_MS / 1000,
                isolation_level=None
            )

            conn.execute(
                "PRAGMA busy_timeout=%d"
                % BUSY_TIMEOUT_MS
            )

            conn.execute(
                "PRAGMA synchronous=FULL"
            )

            if conn.execute(
                "PRAGMA journal_mode"
            ).fetchone()[0].lower() != "wal":

                raise GuardUnavailable(
                    "Security database WAL required"
                )

            if conn.execute(
                "PRAGMA user_version"
            ).fetchone()[0] != SCHEMA_VERSION:

                raise GuardUnavailable(
                    "Security schema mismatch"
                )

            return conn

        except Exception as exc:

            if conn is not None:
                conn.close()

            if isinstance(exc, GuardUnavailable):
                raise

            raise GuardUnavailable(
                "Security database unavailable"
            ) from exc

    def _now_ms(self):

        value = self._clock()

        if (
            type(value) not in (int,float)
            or not math.isfinite(value)
            or not 0 <= value <= 253402300799
        ):
            raise GuardUnavailable(
                "Security clock unavailable"
            )

        return int(value * 1000)

    def _admit(
        self, *, scope, identity, limit,
        global_limit=GLOBAL_REQUEST_LIMIT,
        identity_prefix=""
    ):

        denied = False

        try:

            with closing(self._connect()) as conn:

                conn.execute("BEGIN IMMEDIATE")

                try:

                    now = self._now_ms()

                    row = conn.execute(
                        """
                        SELECT last_ms
                        FROM guard_meta
                        WHERE id=1
                        """
                    ).fetchone()

                    if row is None:
                        raise GuardUnavailable(
                            "Security metadata missing"
                        )

                    if now < row[0]:
                        raise GuardUnavailable(
                            "Security clock moved backward"
                        )

                    conn.execute(
                        """
                        UPDATE guard_meta
                        SET last_ms=?
                        WHERE id=1
                        """,
                        (now,)
                    )

                    cutoff = (
                        now - RATE_WINDOW_SECONDS * 1000
                    )

                    conn.execute(
                        """
                        DELETE FROM guard_events
                        WHERE occurred_ms<=?
                        """,
                        (cutoff,)
                    )

                    count = conn.execute(
                        """
                        SELECT COUNT(*)
                        FROM guard_events
                        WHERE scope=?
                          AND identity=?
                        """,
                        (scope,identity)
                    ).fetchone()[0]

                    total = conn.execute(
                        """
                        SELECT COUNT(*)
                        FROM guard_events
                        WHERE scope=?
                          AND (
                            (? = '' AND identity NOT LIKE 'session:%')
                            OR
                            (? = 'session:' AND identity LIKE 'session:%')
                          )
                        """,
                        (scope, identity_prefix, identity_prefix)
                    ).fetchone()[0]

                    denied = (
                        count >= limit
                        or total >= global_limit
                    )

                    if not denied:

                        conn.execute(
                            """
                            INSERT INTO guard_events
                            (
                                scope,
                                identity,
                                occurred_ms
                            )
                            VALUES (?,?,?)
                            """,
                            (scope,identity,now)
                        )

                    conn.commit()

                except Exception:

                    conn.rollback()
                    raise

        except GuardUnavailable:
            raise

        except Exception as exc:

            raise GuardUnavailable(
                "Security admission unavailable"
            ) from exc

        if denied:
            raise GatewayRateLimited(
                "Activation request limit"
            )

    def admit_peer(self, *, peer_ip):

        self._admit(
            scope="peer",
            identity=canonical_ip(peer_ip),
            limit=IP_REQUEST_LIMIT
        )

    # WCCR_SESSION_ADMISSION_BUDGET_V1
    def admit_session_peer(self, *, peer_ip):
        self._admit(
            scope="peer",
            identity="session:" + canonical_ip(peer_ip),
            limit=120,
            global_limit=600,
            identity_prefix="session:"
        )

    def admit_terminal(self, *, terminal_uid):

        self._admit(
            scope="terminal",
            identity=terminal_identity(terminal_uid),
            limit=TERMINAL_REQUEST_LIMIT
        )

    @contextmanager
    def activation_slot(self):

        handle = None

        try:

            for index in range(
                MAX_PARALLEL_ACTIVATIONS
            ):

                path = (
                    self.directory / lock_name(index)
                )

                try:

                    candidate = path.open(
                        "r+b",
                        buffering=0
                    )

                except OSError as exc:

                    raise GuardUnavailable(
                        "Security lock unavailable"
                    ) from exc

                try:

                    candidate.seek(0)

                    msvcrt.locking(
                        candidate.fileno(),
                        msvcrt.LK_NBLCK,
                        1
                    )

                except OSError as exc:

                    candidate.close()

                    # Windows ERROR_LOCK_VIOLATION is 33.
                    # CRT commonly maps lock contention to EACCES.
                    if (
                        getattr(exc,"winerror",None) == 33
                        or exc.errno == 13
                    ):
                        continue

                    raise GuardUnavailable(
                        "Security lock failure"
                    ) from exc

                except BaseException:

                    candidate.close()
                    raise

                handle = candidate
                break

            if handle is None:
                raise GatewayBusy(
                    "Activation temporarily unavailable"
                )

            yield

        finally:

            if handle is not None:

                try:

                    handle.seek(0)

                    msvcrt.locking(
                        handle.fileno(),
                        msvcrt.LK_UNLCK,
                        1
                    )

                finally:

                    handle.close()
