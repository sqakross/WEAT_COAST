"""WCCR terminal session runtime policy guard.

All production session endpoints must use the guarded classes.
Administrative trust changes must revoke sessions first.
No HTTP routes are registered by this module.
"""

from services import terminal_session_crypto_v1 as crypto
from services import terminal_session_policy_v1 as policy
from services.terminal_session_service_v1 import TerminalSessionService
from services.terminal_session_authorization_v1 import TerminalSessionAuthorization


class _RuntimePolicyGuard:

    def _policy(self):
        try:
            generation = policy.require_enabled(self.conn)

        except policy.PolicyRejected as exc:
            raise crypto.SessionRejected(
                "Session policy rejected"
            ) from exc

        expected = getattr(
            self,"_wccr_policy_generation",None
        )

        if expected is not None:
            crypto.require(generation==expected)

        return super()._policy()

    def _transaction(self,operation):
        crypto.require(not self.conn.in_transaction)

        crypto.require(
            getattr(
                self,"_wccr_policy_generation",None
            ) is None
        )

        controller = policy.GlobalSessionPolicyController(
            self.conn,
            authorize=lambda:False
        )

        try:
            # Reconciliation can only revoke access.
            # It cannot enable sessions.
            controller.reconcile_disabled_trust()

            self._wccr_policy_generation = (
                policy.require_enabled(self.conn)
            )

        except policy.PolicyRejected as exc:
            self._wccr_policy_generation = None

            raise crypto.SessionRejected(
                "Session policy rejected"
            ) from exc

        try:
            return super()._transaction(operation)

        except BaseException:
            # Parent transaction must already have rolled back.
            # Persist revocation if a trust failure was observed.
            if (
                not self.conn.in_transaction
                and not policy.trust_enabled()
            ):
                controller.reconcile_disabled_trust()

            raise

        finally:
            self._wccr_policy_generation = None


class GuardedTerminalSessionService(
    _RuntimePolicyGuard,
    TerminalSessionService
):
    pass


class GuardedTerminalSessionAuthorization(
    _RuntimePolicyGuard,
    TerminalSessionAuthorization
):
    pass


def prepare_trust_change(
    conn,
    *,
    authorize,
    expected_generation
):
    """Commit session disable before any JSON trust change.

    This is a preparation barrier, not a JSON file writer.
    The caller must serialize the complete administrative
    workflow and must not enable sessions during the change.
    """

    controller = policy.GlobalSessionPolicyController(
        conn,
        authorize=authorize
    )

    result = controller.set_enabled(
        enabled=False,
        expected_generation=expected_generation
    )

    state = policy.read_state(conn)

    policy.require(state["enabled"] is False)

    policy.require(
        state["generation"]==result["generation"]
    )

    return result
