"""Controlled WCCR terminal trust administration.

Internal server component.
All administrative session enable and trust changes
must use this coordinator and the same protected lock.
"""

import os
import json
import stat
import time
import hashlib
import ctypes
import msvcrt

from ctypes import wintypes
from pathlib import Path
from contextlib import contextmanager

from services import terminal_session_policy_v1 as policy
from services import terminal_session_runtime_guard_v1 as guard


class TrustChangeRejected(ValueError):
    pass


def require(condition):
    if not condition:
        raise TrustChangeRejected(
            "Controlled trust operation rejected"
        )


def digest(data):
    return hashlib.sha256(data).hexdigest().upper()


def unique_pairs(pairs):
    result = {}

    for key, value in pairs:
        require(key not in result)
        result[key] = value

    return result


def decode_policy(raw):
    require(type(raw) is bytes)
    require(0 < len(raw) <= 16384)

    try:
        value = json.loads(
            raw.decode("utf-8-sig"),
            object_pairs_hook=unique_pairs
        )
    except (ValueError, UnicodeError) as exc:
        raise TrustChangeRejected(
            "Invalid trust configuration"
        ) from exc

    require(type(value) is dict)

    require(set(value) == {
        "schema_version",
        "enabled",
        "package",
        "signer_sha256",
        "minimum_version",
    })

    require(type(value["schema_version"]) is int)
    require(value["schema_version"] == 1)
    require(type(value["enabled"]) is bool)

    require(
        value["package"] ==
        "com.wccr.mytime.terminal"
    )

    require(
        value["signer_sha256"] ==
        "6C5A14FF8EC6891E9800873647317B1AFE5B704C070EE9D372E7C19DF809909A"
    )

    require(type(value["minimum_version"]) is int)
    require(value["minimum_version"] >= 3)

    return value


def encode_policy(value):
    payload = (
        json.dumps(
            value,
            indent=2,
            ensure_ascii=True
        ) + chr(10)
    ).encode("utf-8")

    require(decode_policy(payload) == value)
    return payload


def regular_file(path):
    info = os.lstat(str(path))

    require(stat.S_ISREG(info.st_mode))

    require(
        not (
            getattr(info, "st_file_attributes", 0)
            & 0x400
        )
    )

    require(info.st_nlink == 1)


def safe_directory(path):
    info = os.lstat(str(path))

    require(stat.S_ISDIR(info.st_mode))

    require(
        not (
            getattr(info, "st_file_attributes", 0)
            & 0x400
        )
    )


@contextmanager
def administrative_lock(path, timeout=15):
    path = Path(path)

    safe_directory(path.parent)

    if os.path.lexists(path):
        regular_file(path)

    fd = os.open(
        str(path),
        os.O_RDWR | os.O_CREAT | os.O_BINARY,
        0o600
    )

    locked = False

    try:
        regular_file(path)

        require(
            os.path.samestat(
                os.fstat(fd),
                os.stat(str(path))
            )
        )

        deadline = time.monotonic() + timeout

        while True:
            os.lseek(fd, 0, os.SEEK_SET)

            try:
                msvcrt.locking(
                    fd, msvcrt.LK_NBLCK, 1
                )
                locked = True
                break

            except OSError:
                if time.monotonic() >= deadline:
                    raise TrustChangeRejected(
                        "Administrative policy busy"
                    )

                time.sleep(0.05)

        yield

    finally:
        try:
            if locked:
                os.lseek(fd, 0, os.SEEK_SET)

                msvcrt.locking(
                    fd, msvcrt.LK_UNLCK, 1
                )
        finally:
            os.close(fd)


@contextmanager
def exclusive_policy_file(path):
    path = Path(path)

    safe_directory(path.parent)
    regular_file(path)

    kernel = ctypes.WinDLL(
        "kernel32",
        use_last_error=True
    )

    create = kernel.CreateFileW

    create.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]

    create.restype = wintypes.HANDLE

    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL

    handle = create(
        str(path),
        0xC0000000,
        0,
        None,
        3,
        0x00200000,
        None
    )

    invalid = ctypes.c_void_p(-1).value

    if handle == invalid or handle is None:
        raise ctypes.WinError(
            ctypes.get_last_error()
        )

    try:
        fd = msvcrt.open_osfhandle(
            handle,
            os.O_RDWR | os.O_BINARY
        )

    except BaseException:
        close(handle)
        raise

    with os.fdopen(fd, "r+b", buffering=0) as stream:

        info = os.fstat(stream.fileno())

        require(stat.S_ISREG(info.st_mode))
        require(info.st_nlink == 1)

        require(
            not (
                getattr(info, "st_file_attributes", 0)
                & 0x400
            )
        )

        yield stream


def read_exact(stream):
    stream.seek(0)
    raw = stream.read(16385)

    require(0 < len(raw) <= 16384)

    return raw


def write_exact(stream, raw):
    stream.seek(0)

    require(stream.write(raw) == len(raw))

    stream.truncate(len(raw))
    stream.flush()
    os.fsync(stream.fileno())

    require(read_exact(stream) == raw)


class ControlledTrustAdministration:

    def __init__(
        self,
        conn,
        *,
        authorize,
        config_path,
        lock_path
    ):
        require(callable(authorize))

        self.conn = conn
        self.authorize = authorize
        self.config_path = Path(config_path)
        self.lock_path = Path(lock_path)

        require(
            self.config_path.parent ==
            self.lock_path.parent
        )

        require(
            self.config_path != self.lock_path
        )

    def _authorized(self):
        require(self.authorize() is True)

    def change_trust(
        self,
        *,
        enabled,
        expected_generation,
        expected_sha256
    ):
        require(type(enabled) is bool)
        require(type(expected_generation) is int)

        require(
            type(expected_sha256) is str
            and len(expected_sha256) == 64
            and all(
                c in "0123456789ABCDEF"
                for c in expected_sha256
            )
        )

        require(not self.conn.in_transaction)

        self._authorized()

        with administrative_lock(self.lock_path):

            self._authorized()

            with exclusive_policy_file(
                self.config_path
            ) as stream:

                original = read_exact(stream)

                require(
                    digest(original) ==
                    expected_sha256
                )

                old = decode_policy(original)

            candidate = dict(old)
            candidate["enabled"] = enabled

            if old["enabled"] is enabled:
                payload = original
            else:
                payload = encode_policy(candidate)

            require(
                decode_policy(payload) == candidate
            )

            result = guard.prepare_trust_change(
                self.conn,
                authorize=self.authorize,
                expected_generation=expected_generation
            )

            require(result["enabled"] is False)
            require(not self.conn.in_transaction)

            self._authorized()

            with exclusive_policy_file(
                self.config_path
            ) as stream:

                require(
                    read_exact(stream) == original
                )

                current = policy.read_state(self.conn)

                require(current["enabled"] is False)

                require(
                    current["generation"] ==
                    result["generation"]
                )

                self._authorized()

                if payload != original:

                    try:
                        write_exact(stream, payload)

                        self._authorized()

                        require(
                            decode_policy(
                                read_exact(stream)
                            ) == candidate
                        )

                    except BaseException:
                        write_exact(stream, original)
                        raise

            return {
                "trust_enabled": enabled,
                "session_enabled": False,
                "generation": result["generation"],
                "sha256": digest(payload),
            }

    def set_sessions_enabled(
        self,
        *,
        enabled,
        expected_generation
    ):
        require(type(enabled) is bool)
        require(not self.conn.in_transaction)

        self._authorized()

        with administrative_lock(self.lock_path):

            self._authorized()

            controller = (
                policy.GlobalSessionPolicyController(
                    self.conn,
                    authorize=self.authorize
                )
            )

            if enabled:
                regular_file(self.config_path)

                with open(
                    self.config_path, "rb"
                ) as stream:
                    raw = stream.read(16385)

                require(
                    decode_policy(raw)["enabled"]
                    is True
                )

            return controller.set_enabled(
                enabled=enabled,
                expected_generation=expected_generation
            )
