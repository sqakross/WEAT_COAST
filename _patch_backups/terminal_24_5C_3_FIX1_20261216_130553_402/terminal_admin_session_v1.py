"""WCCR terminal administration session lifecycle.

Internal service, not an HTTP authentication boundary.

All callers must authenticate the terminal using the
existing signed terminal protocol.

A challenge is not proof of physical biometric capture.
Android must obtain a fresh scanner match after receiving
the challenge.

Sessions are process-local and fail closed on restart.
"""

import hashlib
import secrets
import threading
import time

from services.terminal_admin_identity_v1 import (
    resolve_admin_identity,
    AdminIdentityRejected,
)


# WCCR_TERMINAL_ADMIN_SESSION_V1

CHALLENGE_TTL = 30
IDLE_TTL = 30
ABSOLUTE_TTL = 900
MAX_TERMINALS = 256


def reject():

    raise AdminIdentityRejected(
        "Terminal administration session denied"
    )


def digest(value):

    if type(value) is not str:
        reject()

    if len(value) != 64:
        reject()

    if any(
        c not in "0123456789abcdef"
        for c in value
    ):
        reject()

    return hashlib.sha256(
        value.encode("ascii")
    ).hexdigest()


def terminal_key(value):

    if type(value) is not str:
        reject()

    if not value or len(value) > 128:
        reject()

    if value != value.strip():
        reject()

    return value


class TerminalAdminSessions:

    def __init__(self, *, clock=time.monotonic):

        self._clock = clock
        self._lock = threading.RLock()
        self._challenges = {}
        self._sessions = {}

    def _prune(self, now):

        for uid, record in list(
            self._challenges.items()
        ):

            if now >= record["expires"]:
                del self._challenges[uid]

        for uid, record in list(
            self._sessions.items()
        ):

            if (
                now >= record["idle_expires"]
                or now >= record["absolute_expires"]
            ):

                del self._sessions[uid]

    def begin(self, *, terminal_uid):

        uid = terminal_key(terminal_uid)

        with self._lock:

            now = self._clock()

            self._prune(now)

            if (
                uid not in self._challenges
                and len(self._challenges) >= MAX_TERMINALS
            ):
                reject()

            # A new authentication attempt invalidates
            # any previous admin session on this terminal.

            self._sessions.pop(uid, None)

            challenge = secrets.token_hex(32)

            self._challenges[uid] = {
                "digest": digest(challenge),
                "expires": now + CHALLENGE_TTL,
            }

            return {
                "challenge": challenge,
                "expires_in": CHALLENGE_TTL,
            }

    def complete(
        self,
        connection,
        *,
        terminal_uid,
        challenge,
        fingerprint_id,
        account_active,
    ):

        uid = terminal_key(terminal_uid)

        supplied = digest(challenge)

        with self._lock:

            now = self._clock()

            self._prune(now)

            record = self._challenges.get(uid)

            if record is None:
                reject()

            if not secrets.compare_digest(
                record["digest"],
                supplied,
            ):
                reject()

            # Consume before resolving identity.
            # Failed authentication cannot reuse
            # a valid challenge.

            del self._challenges[uid]

            identity = resolve_admin_identity(
                connection,
                terminal_uid=uid,
                fingerprint_id=fingerprint_id,
                account_active=account_active,
            )

            if self._clock() >= record["expires"]:
                reject()

            if (
                uid not in self._sessions
                and len(self._sessions) >= MAX_TERMINALS
            ):
                reject()

            now = self._clock()

            token = secrets.token_hex(32)

            self._sessions[uid] = {
                "digest": digest(token),
                "user_id": identity["user_id"],
                "fingerprint_id": fingerprint_id,
                "idle_expires": now + IDLE_TTL,
                "absolute_expires": now + ABSOLUTE_TTL,
            }

            return {
                "session_token": token,
                "user_id": identity["user_id"],
                "idle_timeout": IDLE_TTL,
                "absolute_timeout": ABSOLUTE_TTL,
            }

    def authorize(
        self,
        connection,
        *,
        terminal_uid,
        session_token,
        account_active,
    ):

        uid = terminal_key(terminal_uid)

        supplied = digest(session_token)

        with self._lock:

            now = self._clock()

            self._prune(now)

            record = self._sessions.get(uid)

            if record is None:
                reject()

            if not secrets.compare_digest(
                record["digest"],
                supplied,
            ):
                reject()

            try:

                # Recheck the fingerprint binding,
                # account status and ERP permissions.

                identity = resolve_admin_identity(
                    connection,
                    terminal_uid=uid,
                    fingerprint_id=record[
                        "fingerprint_id"
                    ],
                    account_active=account_active,
                )

                if (
                    identity["user_id"]
                    != record["user_id"]
                ):
                    reject()

                now = self._clock()

                if (
                    now >= record["idle_expires"]
                    or now >= record["absolute_expires"]
                ):
                    reject()

            except Exception:

                self._sessions.pop(uid, None)

                raise

            # Refresh idle timeout only after successful
            # authorization. Never extend absolute lifetime.

            record["idle_expires"] = min(
                now + IDLE_TTL,
                record["absolute_expires"],
            )

            # This returns identity only.
            # Every administrative operation must check
            # its own existing ERP permission.

            return identity

    def close(
        self,
        *,
        terminal_uid,
        session_token,
    ):

        uid = terminal_key(terminal_uid)

        supplied = digest(session_token)

        with self._lock:

            self._prune(self._clock())

            record = self._sessions.get(uid)

            if record is None:
                return False

            if not secrets.compare_digest(
                record["digest"],
                supplied,
            ):
                reject()

            del self._sessions[uid]

            return True


admin_sessions = TerminalAdminSessions()