"""WCCR administration session binding.

Only trusted, verified terminal authorization contexts
may be passed to this internal service.

No HTTP authentication boundary is implemented here.
No attendance operations.
No production database connection.
"""

import threading
import time
import secrets
import hashlib

from services import terminal_session_crypto_v1 as crypto

from services.terminal_admin_identity_v1 import (
    resolve_admin_identity,
    AdminIdentityRejected,
)

from services.terminal_admin_session_v1 import (
    CHALLENGE_TTL,
    IDLE_TTL,
    ABSOLUTE_TTL,
    MAX_TERMINALS,
    digest,
)


# WCCR_ADMIN_SIGNED_SESSION_BINDING_V1


def require(condition):

    if condition is not True:

        raise AdminIdentityRejected(
            "Administration authorization denied"
        )


def binding(context):

    require(type(context) is dict)

    required = {
        "terminal_id",
        "terminal_uid",
        "scanner_uid",
        "key_id",
        "session_id",
    }

    require(required.issubset(context))

    terminal_id = context["terminal_id"]

    require(
        type(terminal_id) is int
        and terminal_id > 0
    )

    try:

        terminal_uid = crypto.terminal_identity(
            context["terminal_uid"]
        )

        scanner_uid = crypto.scanner_identity(
            context["scanner_uid"]
        )

        key_id = crypto.canonical_uuid(
            context["key_id"]
        )

        session_id = crypto.canonical_uuid(
            context["session_id"]
        )

    except crypto.SessionRejected as exc:

        raise AdminIdentityRejected(
            "Invalid terminal context"
        ) from exc

    return (
        terminal_id,
        terminal_uid,
        scanner_uid,
        key_id,
        session_id,
    )


class BoundAdminSessions:

    def __init__(self, *, clock=time.monotonic):

        self._clock = clock
        self._lock = threading.RLock()
        self._challenges = {}
        self._sessions = {}

    def _prune(self, now):

        for uid, item in list(
            self._challenges.items()
        ):

            if now >= item["expires"]:

                del self._challenges[uid]

        for uid, item in list(
            self._sessions.items()
        ):

            if (
                now >= item["idle_expires"]
                or now >= item["absolute_expires"]
            ):

                del self._sessions[uid]

    def begin(self, *, context):

        scope = binding(context)
        uid = scope[1]

        with self._lock:

            now = self._clock()

            self._prune(now)

            require(
                uid in self._challenges
                or len(self._challenges) < MAX_TERMINALS
            )

            self._sessions.pop(uid, None)

            challenge = secrets.token_hex(32)

            self._challenges[uid] = {
                "binding": scope,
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
        context,
        challenge,
        fingerprint_id,
        account_active,
    ):

        scope = binding(context)
        uid = scope[1]

        supplied = digest(challenge)

        with self._lock:

            now = self._clock()

            self._prune(now)

            item = self._challenges.get(uid)

            require(item is not None)

            require(item["binding"] == scope)

            require(
                secrets.compare_digest(
                    item["digest"],
                    supplied,
                )
            )

            del self._challenges[uid]

            identity = resolve_admin_identity(
                connection,
                terminal_uid=uid,
                fingerprint_id=fingerprint_id,
                account_active=account_active,
            )

            now = self._clock()

            require(now < item["expires"])

            require(
                uid in self._sessions
                or len(self._sessions) < MAX_TERMINALS
            )

            token = secrets.token_hex(32)

            self._sessions[uid] = {
                "binding": scope,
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
        context,
        session_token,
        account_active,
        activity=False,
    ):

        require(type(activity) is bool)

        scope = binding(context)
        uid = scope[1]

        supplied = digest(session_token)

        with self._lock:

            now = self._clock()

            self._prune(now)

            item = self._sessions.get(uid)

            require(item is not None)

            require(item["binding"] == scope)

            require(
                secrets.compare_digest(
                    item["digest"],
                    supplied,
                )
            )

            try:

                identity = resolve_admin_identity(
                    connection,
                    terminal_uid=uid,
                    fingerprint_id=item["fingerprint_id"],
                    account_active=account_active,
                )

                require(
                    identity["user_id"] == item["user_id"]
                )

                now = self._clock()

                require(now < item["idle_expires"])

                require(now < item["absolute_expires"])

            except Exception:

                self._sessions.pop(uid, None)

                raise

            # Background requests must never extend
            # the administration inactivity timeout.

            if activity:

                item["idle_expires"] = min(
                    now + IDLE_TTL,
                    item["absolute_expires"],
                )

            return {
                **identity,
                "terminal_id": scope[0],
            }

    def close(
        self,
        *,
        context,
        session_token,
    ):

        scope = binding(context)
        uid = scope[1]

        supplied = digest(session_token)

        with self._lock:

            self._prune(self._clock())

            item = self._sessions.get(uid)

            if item is None:

                return False

            require(item["binding"] == scope)

            require(
                secrets.compare_digest(
                    item["digest"],
                    supplied,
                )
            )

            del self._sessions[uid]

            return True


bound_admin_sessions = BoundAdminSessions()