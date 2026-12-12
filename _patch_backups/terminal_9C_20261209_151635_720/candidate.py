"""WCCR secure enrollment HTTP integration.

Uses existing HTTPS admission and guarded ECDSA sessions.

Production dependencies must be explicitly supplied by trusted
ERP runtime. No permissive authorization or evidence defaults.
"""

import json
import hmac
import logging

from services import terminal_session_http_v1 as session_http
from services import terminal_session_crypto_v1 as crypto

from services.terminal_session_runtime_guard_v1 import (
    GuardedTerminalSessionAuthorization,
)

from services.terminal_enrollment_payload_v2 import (
    normalize,
    canonical_bytes,
    EnrollmentPayloadRejected,
)

from services.terminal_enrollment_operations_v1 import (
    EnrollmentRejected,
)

from services.terminal_enrollment_completion_v1 import (
    UnifiedEnrollmentCompletion,
)


GET_PATH = "/api/mobile/v2/terminal/enrollment/get"
CONFIRM_PATH = "/api/mobile/v2/terminal/enrollment/confirm"
RECOVERY_PATH = "/api/mobile/v2/terminal/enrollment/recovery"

ACTIONS = {
    "enrollment.get": "ENROLLMENT_GET",
    "enrollment.confirm": "ENROLLMENT_CONFIRM",
    "enrollment.recovery": "ENROLLMENT_RECOVERY",
}

SESSION_FIELDS = frozenset((
    "session_id",
    "terminal_uid",
    "scanner_uid",
    "key_id",
    "session_token",
    "request_id",
    "issued_at",
    "signature_hex",
))


def parse_request(raw, action):

    session_http.require(action in ACTIONS)

    value = session_http.decode_json(
        raw,
        max_bytes=session_http.MAX_REQUEST_BYTES
    )

    session_http.exact_fields(
        value,
        SESSION_FIELDS | {"payload"}
    )

    envelope = {
        key: value[key]
        for key in SESSION_FIELDS
    }

    # Reuse the existing session envelope validation.
    data = session_http.parse_status(
        json.dumps(
            envelope,
            separators=(",", ":"),
            allow_nan=False
        ).encode("utf-8")
    )

    try:
        payload = normalize(
            action,
            value["payload"]
        )

        if action == "enrollment.confirm":
            session_http.require(
                1 <= payload["fingerprint_id"] <= 65534
            )

        data["payload"] = canonical_bytes(
            action,
            payload
        )

    except EnrollmentPayloadRejected as exc:
        raise crypto.SessionRejected(
            "Enrollment payload rejected"
        ) from exc

    data["action"] = ACTIONS[action]

    return data


# WCCR_ENROLLMENT_GET_TRACE_V1
_wccr_get_logger = logging.getLogger(__name__)


def _wccr_get_trace(action, stage, exc=None, status=None):
    if action != "enrollment.get":
        return

    try:
        error_type = "-"
        error_origin = "-"
        cause_type = "-"
        cause_origin = "-"

        if exc is not None:
            error_type = type(exc).__name__

            tb = exc.__traceback__
            while tb is not None and tb.tb_next is not None:
                tb = tb.tb_next

            if tb is not None:
                error_origin = "{}:{}:{}".format(
                    tb.tb_frame.f_globals.get("__name__", "?"),
                    tb.tb_frame.f_code.co_name,
                    tb.tb_lineno
                )

            cause = exc.__cause__
            if cause is not None:
                cause_type = type(cause).__name__
                tb = cause.__traceback__

                while tb is not None and tb.tb_next is not None:
                    tb = tb.tb_next

                if tb is not None:
                    cause_origin = "{}:{}:{}".format(
                        tb.tb_frame.f_globals.get("__name__", "?"),
                        tb.tb_frame.f_code.co_name,
                        tb.tb_lineno
                    )

        _wccr_get_logger.warning(
            "WCCR_ENROLLMENT_GET_TRACE stage=%s "
            "status=%s error_type=%s origin=%s "
            "cause_type=%s cause_origin=%s",
            stage,
            status if status is not None else "-",
            error_type,
            error_origin,
            cause_type,
            cause_origin
        )
    except Exception:
        pass


def _wccr_traced_parse(raw, action):
    _wccr_get_trace(action, "PARSE_BEGIN")

    try:
        result = parse_request(raw, action)
    except Exception as exc:
        _wccr_get_trace(action, "PARSE_REJECTED", exc)
        raise

    _wccr_get_trace(action, "PARSE_ACCEPTED")
    return result


def _wccr_traced_execute(service, conn, data, action):
    _wccr_get_trace(action, "GUARD_BEGIN")

    try:
        result = service.execute(conn, data, action)
    except Exception as exc:
        _wccr_get_trace(action, "EXECUTE_REJECTED", exc)
        raise

    _wccr_get_trace(action, "EXECUTE_RETURNED")
    return result


class EnrollmentHttpService:

    def __init__(
        self,
        authorization_factory,
        evidence_factory
    ):

        if not callable(authorization_factory):
            raise TypeError(
                "ERP authorization factory required"
            )

        if not callable(evidence_factory):
            raise TypeError(
                "Scanner evidence factory required"
            )

        self.authorization_factory = authorization_factory
        self.evidence_factory = evidence_factory

    def execute(self, conn, data, action):

        session_http.require(action in ACTIONS)

        expected_action = ACTIONS[action]

        def operation(connection, context, signed_payload):

            _wccr_get_trace(action, "GUARDED_OPERATION_ENTERED")

            session_http.require(
                connection is conn
                and connection.in_transaction
            )

            session_http.require(
                context["action"] == expected_action
            )

            terminal_id = context["terminal_id"]

            session_http.require(
                type(terminal_id) is int
                and terminal_id > 0
            )

            try:
                document = json.loads(
                    signed_payload.decode("ascii")
                )

                session_http.require(
                    type(document) is dict
                    and set(document) == {
                        "version", "action", "payload"
                    }
                )

                session_http.require(
                    type(document["version"]) is int
                    and document["version"] == 2
                    and document["action"] == action
                )

                payload = normalize(
                    action,
                    document["payload"]
                )

                session_http.require(
                    hmac.compare_digest(
                        signed_payload,
                        canonical_bytes(action, payload)
                    )
                )

                _wccr_get_trace(action, "CANONICAL_PAYLOAD_ACCEPTED")

                authorize = self.authorization_factory(
                    connection
                )

                verify_evidence = self.evidence_factory(
                    connection,
                    dict(context)
                )

                _wccr_get_trace(action, "FACTORIES_RETURNED")

                service = UnifiedEnrollmentCompletion(
                    connection,
                    authorize,
                    verify_evidence
                )

                if action == "enrollment.get":
                    from services.terminal_recovery_get_v1 import (
                        process_verified_get,
                    )
                    # WCCR_ADDRESSED_RECOVERY_GET_V1
                    if "recovery_binding_id" in payload:

                        receipt = process_verified_get(
                            connection,
                            context,
                            payload["physical_inventory"],
                            issued_at=data["issued_at"],
                            recovery_binding_id=payload[
                                "recovery_binding_id"
                            ]
                        )

                        # Addressed recovery never reserves
                        # another enrollment job.

                        return {
                            "job": None,
                            "server_time": context["accepted_at"],
                            "recovery": receipt or None
                        }

                    _wccr_get_trace(action, "RECOVERY_CHECK_BEGIN")

                    recovery_receipt = process_verified_get(
                        connection,
                        context,
                        payload["physical_inventory"],
                        issued_at=data["issued_at"],
                    )

                    if recovery_receipt:
                        return {
                            "job": None,
                            "server_time": context["accepted_at"],
                            "recovery": recovery_receipt
                        }

                    _wccr_get_trace(action, "RESERVE_BEGIN")

                    job = service.reserve_next(
                        context,
                        payload["physical_inventory"]
                    )

                    _wccr_get_trace(
                        action,
                        "RESERVE_JOB_RETURNED"
                        if job is not None
                        else "RESERVE_NO_JOB"
                    )

                    return {
                        "job": job,
                        "server_time": context["accepted_at"]
                    }

                if action == "enrollment.confirm":
                    return service.confirm(
                        context,
                        payload["binding_id"],
                        payload["nonce"],
                        payload["fingerprint_id"],
                        payload["scanner_result"]
                    )

                return service.require_recovery(
                    context,
                    payload["binding_id"],
                    payload["nonce"],
                    payload["reason"]
                )

            except (
                EnrollmentPayloadRejected,
                EnrollmentRejected,
                ValueError,
                PermissionError
            ) as exc:

                _wccr_get_trace(
                    action,
                    "OPERATION_REJECTED",
                    exc
                )

                raise crypto.SessionRejected(
                    "Enrollment operation rejected"
                ) from exc

        return GuardedTerminalSessionAuthorization(
            conn
        ).execute(
            **data,
            expected_action=expected_action,
            operation=operation
        )

    def dispatch(self, action):

        session_http.require(action in ACTIONS)

        if action != "enrollment.get":
            return session_http.dispatch(
                lambda raw: parse_request(raw, action),
                lambda conn, data: self.execute(
                    conn, data, action
                )
            )

        _wccr_get_trace(action, "HTTP_BEGIN")

        try:
            response = session_http.dispatch(
                lambda raw: _wccr_traced_parse(raw, action),
                lambda conn, data: _wccr_traced_execute(
                    self, conn, data, action
                )
            )
        except Exception as exc:
            _wccr_get_trace(action, "HTTP_EXCEPTION", exc)
            raise

        _wccr_get_trace(
            action,
            "HTTP_RESPONSE",
            status=getattr(response, "status_code", None)
        )

        return response

    def get_http(self):
        return self.dispatch("enrollment.get")

    def confirm_http(self):
        return self.dispatch("enrollment.confirm")

    def recovery_http(self):
        return self.dispatch("enrollment.recovery")
