"""WCCR persistent global terminal session policy controller.

Internal server component. No HTTP exposure.
Administrative authorization must be supplied by a trusted caller.
"""

import sqlite3

from services import terminal_device_trust_v1 as trust

POLICY = "wccr_terminal_session_policy_v1"
MAX_GENERATION = 9223372036854775807


class PolicyRejected(ValueError):
    pass


def require(condition):
    if not condition:
        raise PolicyRejected("Session policy rejected")


def read_state(conn):
    try:
        rows = conn.execute(
            "SELECT id,enabled,generation FROM " + POLICY
        ).fetchall()

        require(len(rows)==1)

        identity,enabled,generation = rows[0]

        require(type(identity) is int and identity==1)
        require(type(enabled) is int and enabled in (0,1))

        require(
            type(generation) is int
            and 0<=generation<=MAX_GENERATION
        )

        return {
            "enabled":bool(enabled),
            "generation":generation,
        }

    except sqlite3.Error as exc:
        raise PolicyRejected(
            "Session policy unavailable"
        ) from exc


def trust_enabled():
    try:
        policy = trust.production_policy()

        return (
            type(policy) is trust.TerminalTrustPolicy
            and policy.enabled is True
        )

    except Exception:
        return False


def require_enabled(conn,expected_generation=None):
    state = read_state(conn)

    require(state["enabled"] is True)
    require(trust_enabled())

    if expected_generation is not None:
        require(type(expected_generation) is int)

        require(
            state["generation"]==expected_generation
        )

    return state["generation"]


class GlobalSessionPolicyController:

    def __init__(self,conn,*,authorize):
        require(callable(authorize))
        self.conn = conn
        self.authorize = authorize

    def _authorized(self):
        require(self.authorize() is True)

    def _begin(self):
        require(not self.conn.in_transaction)

        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA recursive_triggers=ON")

        require(
            self.conn.execute(
                "PRAGMA foreign_keys"
            ).fetchone()==(1,)
        )

        require(
            self.conn.execute(
                "PRAGMA recursive_triggers"
            ).fetchone()==(1,)
        )

        self.conn.execute("BEGIN IMMEDIATE")

    def _transition(self,state,enabled):
        require(
            state["generation"]<MAX_GENERATION
        )

        cursor = self.conn.execute(
            "UPDATE " + POLICY +
            " SET enabled=?,generation=generation+1 "
            "WHERE id=1 AND enabled=? AND generation=?",
            (
                int(enabled),
                int(state["enabled"]),
                state["generation"],
            )
        )

        require(cursor.rowcount==1)

        updated = read_state(self.conn)

        require(updated["enabled"] is enabled)

        require(
            updated["generation"]
            ==state["generation"]+1
        )

        return updated

    def set_enabled(self,*,enabled,expected_generation):
        require(type(enabled) is bool)

        require(
            type(expected_generation) is int
            and 0<=expected_generation<=MAX_GENERATION
        )

        require(not self.conn.in_transaction)

        self._authorized()

        try:
            self._begin()

            self._authorized()

            state = read_state(self.conn)

            require(
                state["generation"]==expected_generation
            )

            if enabled:
                require(trust_enabled())

            changed = state["enabled"] is not enabled

            if changed:
                state = self._transition(
                    state,enabled
                )

            self._authorized()

            if enabled:
                require(trust_enabled())

            self.conn.commit()

            return {
                "enabled":state["enabled"],
                "generation":state["generation"],
                "changed":changed,
            }

        except sqlite3.Error as exc:
            if self.conn.in_transaction:
                self.conn.rollback()

            raise PolicyRejected(
                "Session policy transaction rejected"
            ) from exc

        except BaseException:
            if self.conn.in_transaction:
                self.conn.rollback()

            raise

    def reconcile_disabled_trust(self):
        """Permanently revoke sessions when disabled trust is observed.

        This operation can only disable session access.
        It never enables sessions or modifies JSON configuration.
        """

        require(not self.conn.in_transaction)

        try:
            self._begin()

            state = read_state(self.conn)
            changed = False

            if not trust_enabled():
                if state["enabled"]:
                    state = self._transition(
                        state,False
                    )
                    changed = True

            self.conn.commit()

            return {
                "enabled":state["enabled"],
                "generation":state["generation"],
                "changed":changed,
            }

        except sqlite3.Error as exc:
            if self.conn.in_transaction:
                self.conn.rollback()

            raise PolicyRejected(
                "Session policy reconciliation rejected"
            ) from exc

        except BaseException:
            if self.conn.in_transaction:
                self.conn.rollback()

            raise
