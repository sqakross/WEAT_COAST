import time
import sqlite3

from services import terminal_session_crypto_v1 as crypto
from services.terminal_device_trust_v1 import (
    production_policy,
    TerminalTrustPolicy,
)

SessionRejected = crypto.SessionRejected


def require(condition):
    if not condition:
        raise SessionRejected(
            "Terminal session unavailable"
        )


def request_message(
    *,
    terminal_uid,
    scanner_uid,
    key_sha256,
    request_id,
    issued_at
):
    crypto.terminal_identity(terminal_uid)
    crypto.scanner_identity(scanner_uid)
    crypto.key_fingerprint(key_sha256)
    crypto.canonical_uuid(request_id)
    crypto.positive_time(issued_at)

    return b"\n".join((
        crypto.DOMAIN,
        b"CHALLENGE-REQUEST",
        terminal_uid.encode("ascii"),
        scanner_uid.encode("ascii"),
        key_sha256.encode("ascii"),
        request_id.encode("ascii"),
        str(issued_at).encode("ascii"),
    ))


class TerminalSessionService:

    def __init__(self, conn, *, clock=None):
        self.conn = conn
        self.clock = time.time if clock is None else clock

    def _policy(self):
        policy = production_policy()

        require(
            type(policy) is TerminalTrustPolicy
            and policy.enabled is True
        )

    def _now(self):
        now = int(self.clock())

        crypto.positive_time(now)

        row = self.conn.execute("""
            SELECT last_seen
            FROM wccr_terminal_session_clock_v1
            WHERE id=1
        """).fetchone()

        require(row is not None)
        require(now >= row[0])

        return now

    def _advance(self, now):
        cursor = self.conn.execute("""
            UPDATE wccr_terminal_session_clock_v1
            SET last_seen=?
            WHERE id=1 AND last_seen<=?
        """, (now,now))

        require(cursor.rowcount == 1)

    def _transaction(self, operation):
        require(not self.conn.in_transaction)

        self._policy()

        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA recursive_triggers=ON")

        require(
            self.conn.execute(
                "PRAGMA foreign_keys"
            ).fetchone()[0] == 1
        )

        require(
            self.conn.execute(
                "PRAGMA recursive_triggers"
            ).fetchone()[0] == 1
        )

        self.conn.execute("BEGIN IMMEDIATE")

        try:
            result = operation()

            self._policy()

            self.conn.commit()

            return result

        except sqlite3.IntegrityError:
            self.conn.rollback()

            raise SessionRejected(
                "Terminal session unavailable"
            ) from None

        except BaseException:
            self.conn.rollback()
            raise

    def _active_key(
        self,
        terminal_uid,
        scanner_uid,
        key_sha256
    ):
        rows = self.conn.execute("""
            SELECT
                t.id,
                k.key_id,
                k.public_key_der,
                k.public_key_sha256
            FROM wccr_terminals_v1 AS t
            JOIN wccr_terminal_device_keys_v1 AS k
              ON k.terminal_id=t.id
            WHERE t.terminal_uid=?
              AND t.scanner_uid=?
              AND t.enabled=1
              AND k.status='active'
              AND k.revoked_at IS NULL
              AND k.public_key_sha256=?
        """, (
            terminal_uid,
            scanner_uid,
            key_sha256
        )).fetchall()

        require(len(rows)==1)

        row = rows[0]

        crypto.canonical_uuid(row[1])

        return row

    def challenge(
        self,
        *,
        terminal_uid,
        scanner_uid,
        key_sha256,
        request_id,
        issued_at,
        signature_der
    ):
        message = request_message(
            terminal_uid=terminal_uid,
            scanner_uid=scanner_uid,
            key_sha256=key_sha256,
            request_id=request_id,
            issued_at=issued_at
        )

        def operation():
            now = self._now()

            require(
                now-30 <= issued_at <= now+5
            )

            key = self._active_key(
                terminal_uid,
                scanner_uid,
                key_sha256
            )

            terminal_id,key_id,der,digest = key

            crypto.verify_signature(
                public_key_der=der,
                expected_key_sha256=digest,
                message=message,
                signature_der=signature_der
            )

            # The signed request UUID is also the challenge ID.
            # Consumed challenges remain permanently linked
            # to their resulting sessions.

            existing = self.conn.execute("""
                SELECT 1
                FROM wccr_terminal_session_challenges_v1
                WHERE challenge_id=?
            """, (request_id,)).fetchone()

            require(existing is None)

            final_now = self._now()

            require(final_now >= now)

            require(
                final_now-30 <= issued_at <= final_now+5
            )

            self.conn.execute("""
                DELETE FROM wccr_terminal_session_challenges_v1
                WHERE terminal_id=?
                  AND consumed_at IS NULL
                  AND expires_at<=?
            """, (terminal_id,final_now))

            pending = self.conn.execute("""
                SELECT 1
                FROM wccr_terminal_session_challenges_v1
                WHERE terminal_id=?
                  AND consumed_at IS NULL
            """, (terminal_id,)).fetchone()

            require(pending is None)

            nonce = crypto.new_nonce()

            expires = final_now + crypto.CHALLENGE_TTL

            fields = {
                "challenge_id":request_id,
                "terminal_uid":terminal_uid,
                "scanner_uid":scanner_uid,
                "key_id":key_id,
                "key_sha256":key_sha256,
                "nonce":nonce,
                "issued_at":final_now,
                "expires_at":expires,
            }

            crypto.challenge_message(**fields)

            self.conn.execute("""
                INSERT INTO
                    wccr_terminal_session_challenges_v1
                (
                    challenge_id,terminal_id,key_id,
                    terminal_uid,scanner_uid,key_sha256,
                    nonce,issued_at,expires_at
                )
                VALUES (?,?,?,?,?,?,?,?,?)
            """, (
                request_id,terminal_id,key_id,
                terminal_uid,scanner_uid,key_sha256,
                nonce,final_now,expires
            ))

            self._advance(final_now)

            result = dict(fields)

            result.pop("nonce")
            result["nonce_hex"] = nonce.hex()

            return result

        return self._transaction(operation)

    def complete(
        self,
        *,
        terminal_uid,
        challenge_id,
        signature_der
    ):
        crypto.terminal_identity(terminal_uid)
        crypto.canonical_uuid(challenge_id)

        def operation():
            now = self._now()

            row = self.conn.execute("""
                SELECT
                    terminal_id,key_id,terminal_uid,
                    scanner_uid,key_sha256,nonce,
                    issued_at,expires_at,consumed_at
                FROM wccr_terminal_session_challenges_v1
                WHERE challenge_id=?
                  AND terminal_uid=?
            """, (
                challenge_id,terminal_uid
            )).fetchone()

            require(row is not None)

            (
                terminal_id,key_id,saved_terminal,
                scanner_uid,key_sha256,nonce,
                issued_at,expires_at,consumed_at
            ) = row

            require(consumed_at is None)

            require(
                crypto.challenge_is_current(
                    issued_at=issued_at,
                    expires_at=expires_at,
                    now=now
                )
            )

            key = self._active_key(
                saved_terminal,
                scanner_uid,
                key_sha256
            )

            require(key[0]==terminal_id)
            require(key[1]==key_id)

            message = crypto.challenge_message(
                challenge_id=challenge_id,
                terminal_uid=saved_terminal,
                scanner_uid=scanner_uid,
                key_id=key_id,
                key_sha256=key_sha256,
                nonce=nonce,
                issued_at=issued_at,
                expires_at=expires_at
            )

            crypto.verify_signature(
                public_key_der=key[2],
                expected_key_sha256=key[3],
                message=message,
                signature_der=signature_der
            )

            final_now = self._now()

            require(final_now>=now)

            require(
                crypto.challenge_is_current(
                    issued_at=issued_at,
                    expires_at=expires_at,
                    now=final_now
                )
            )

            token = crypto.new_session_token()
            token_hash = crypto.token_digest(token)

            session_id = crypto.new_challenge_id()

            session_expires = (
                final_now + crypto.SESSION_TTL
            )

            crypto.positive_time(session_expires)

            cursor = self.conn.execute("""
                UPDATE
                    wccr_terminal_session_challenges_v1
                SET consumed_at=?
                WHERE challenge_id=?
                  AND consumed_at IS NULL
            """, (final_now,challenge_id))

            require(cursor.rowcount==1)

            self.conn.execute("""
                UPDATE wccr_terminal_sessions_v1
                SET revoked_at=?
                WHERE terminal_id=?
                  AND revoked_at IS NULL
            """, (final_now,terminal_id))

            self.conn.execute("""
                INSERT INTO wccr_terminal_sessions_v1
                (
                    session_id,challenge_id,terminal_id,
                    key_id,terminal_uid,scanner_uid,
                    key_sha256,token_sha256,
                    issued_at,expires_at
                )
                VALUES (?,?,?,?,?,?,?,?,?,?)
            """, (
                session_id,challenge_id,terminal_id,
                key_id,saved_terminal,scanner_uid,
                key_sha256,token_hash,
                final_now,session_expires
            ))

            self._advance(final_now)

            return {
                "status":"active",
                "session_id":session_id,
                "session_token":token,
                "terminal_uid":saved_terminal,
                "key_id":key_id,
                "issued_at":final_now,
                "expires_at":session_expires,
            }

        return self._transaction(operation)
