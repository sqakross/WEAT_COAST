import re
import hashlib

from services import terminal_session_crypto_v1 as crypto

from services.terminal_session_service_v1 import (
    TerminalSessionService,
    SessionRejected,
    require,
)

DOMAIN = crypto.DOMAIN + b"\nACTION-REQUEST"

MAX_PAYLOAD_BYTES = 65536

MAX_ACTION_LENGTH = 64


def payload_digest(payload):
    require(type(payload) is bytes)
    require(len(payload)<=MAX_PAYLOAD_BYTES)

    return hashlib.sha256(payload).hexdigest()


def action_identity(action):
    require(type(action) is str)

    require(
        re.fullmatch(
            r"[A-Z][A-Z0-9_]{0,63}",
            action
        ) is not None
    )

    return action


def action_message(
    *,
    session_id,
    terminal_uid,
    scanner_uid,
    key_id,
    session_token,
    request_id,
    issued_at,
    action,
    payload
):
    crypto.canonical_uuid(session_id)
    crypto.terminal_identity(terminal_uid)
    crypto.scanner_identity(scanner_uid)
    crypto.canonical_uuid(key_id)
    crypto.canonical_uuid(request_id)
    crypto.positive_time(issued_at)

    action_identity(action)

    token_hash = crypto.token_digest(session_token)
    body_hash = payload_digest(payload)

    return b"\n".join((
        DOMAIN,
        session_id.encode("ascii"),
        terminal_uid.encode("ascii"),
        scanner_uid.encode("ascii"),
        key_id.encode("ascii"),
        token_hash.encode("ascii"),
        request_id.encode("ascii"),
        str(issued_at).encode("ascii"),
        action.encode("ascii"),
        body_hash.encode("ascii"),
    ))


class TerminalSessionAuthorization(
    TerminalSessionService
):

    def execute(
        self,
        *,
        session_id,
        terminal_uid,
        scanner_uid,
        key_id,
        session_token,
        request_id,
        issued_at,
        action,
        payload,
        signature_der,
        expected_action,
        operation
    ):
        require(callable(operation))

        action_identity(expected_action)

        require(action==expected_action)

        message = action_message(
            session_id=session_id,
            terminal_uid=terminal_uid,
            scanner_uid=scanner_uid,
            key_id=key_id,
            session_token=session_token,
            request_id=request_id,
            issued_at=issued_at,
            action=action,
            payload=payload
        )

        def authorized_operation():
            now = self._now()

            require(
                now-30<=issued_at<=now+5
            )

            row = self.conn.execute("""
                SELECT
                    terminal_id,
                    terminal_uid,
                    scanner_uid,
                    key_id,
                    key_sha256,
                    token_sha256,
                    issued_at,
                    expires_at,
                    revoked_at
                FROM wccr_terminal_sessions_v1
                WHERE session_id=?
            """,(session_id,)).fetchone()

            require(row is not None)

            (
                terminal_id,
                saved_terminal,
                saved_scanner,
                saved_key_id,
                key_sha256,
                token_hash,
                session_issued,
                session_expires,
                revoked_at
            ) = row

            require(revoked_at is None)

            require(
                session_issued<=now<session_expires
            )

            require(
                session_expires-session_issued
                ==crypto.SESSION_TTL
            )

            require(saved_terminal==terminal_uid)
            require(saved_scanner==scanner_uid)
            require(saved_key_id==key_id)

            require(
                crypto.token_matches(
                    session_token,
                    token_hash
                )
            )

            key = self._active_key(
                terminal_uid,
                scanner_uid,
                key_sha256
            )

            require(key[0]==terminal_id)
            require(key[1]==key_id)

            crypto.verify_signature(
                public_key_der=key[2],
                expected_key_sha256=key[3],
                message=message,
                signature_der=signature_der
            )

            final_now = self._now()

            require(final_now>=now)

            require(
                session_issued
                <=final_now
                <session_expires
            )

            require(
                final_now-30
                <=issued_at
                <=final_now+5
            )

            existing = self.conn.execute("""
                SELECT 1
                FROM wccr_terminal_session_requests_v1
                WHERE request_id=?
            """,(request_id,)).fetchone()

            require(existing is None)

            self.conn.execute("""
                INSERT INTO
                    wccr_terminal_session_requests_v1
                (
                    request_id,
                    session_id,
                    issued_at,
                    accepted_at
                )
                VALUES (?,?,?,?)
            """,(
                request_id,
                session_id,
                issued_at,
                final_now
            ))

            self._advance(final_now)

            context = {
                "terminal_id":terminal_id,
                "terminal_uid":terminal_uid,
                "scanner_uid":scanner_uid,
                "key_id":key_id,
                "session_id":session_id,
                "request_id":request_id,
                "action":action,
                "accepted_at":final_now,
            }

            # Only trusted server-side operations.
            # No commit, rollback, external side effects
            # or independent database connections.

            result = operation(
                self.conn,
                context,
                payload
            )

            require(self.conn.in_transaction)

            end_now = self._now()

            require(end_now>=final_now)

            require(
                session_issued
                <=end_now
                <session_expires
            )

            require(
                end_now-30
                <=issued_at
                <=end_now+5
            )

            current = self._active_key(
                terminal_uid,
                scanner_uid,
                key_sha256
            )

            require(current[0]==terminal_id)
            require(current[1]==key_id)

            state = self.conn.execute("""
                SELECT revoked_at
                FROM wccr_terminal_sessions_v1
                WHERE session_id=?
            """,(session_id,)).fetchone()

            require(state==(None,))

            self._advance(end_now)

            return result

        return self._transaction(
            authorized_operation
        )
