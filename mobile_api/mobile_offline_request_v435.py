"""WCCR V4.35 offline attendance REQUEST policy.

This is an isolated staging component.
It does not create, approve, or modify attendance.
Device-provided timestamps and GPS are untrusted.
"""

from dataclasses import dataclass
from enum import Enum

class RequestState(str, Enum):
    PENDING_SYNC = "PENDING_SYNC"
    PENDING_VERIFICATION = "PENDING_VERIFICATION"
    REJECTED = "REJECTED"
    APPROVED = "APPROVED"

@dataclass(frozen=True)
class Evidence:
    schema_valid: bool
    device_signature_valid: bool
    registered_device_active: bool
    biometric_proof_valid: bool
    geofence_evidence_valid: bool
    trusted_time_valid: bool
    sequence_valid: bool
    operation_id_unique: bool

def evaluate_request(evidence: Evidence) -> RequestState:
    """Return an advisory state, never authorization to write attendance."""
    if not isinstance(evidence, Evidence):
        raise TypeError("Evidence required")

    if not evidence.schema_valid:
        return RequestState.REJECTED

    if not evidence.device_signature_valid:
        return RequestState.REJECTED

    if not evidence.registered_device_active:
        return RequestState.REJECTED

    if not evidence.operation_id_unique:
        return RequestState.REJECTED

    if not evidence.biometric_proof_valid:
        return RequestState.REJECTED

    if not evidence.geofence_evidence_valid:
        return RequestState.REJECTED

    if not evidence.sequence_valid:
        return RequestState.PENDING_VERIFICATION

    if not evidence.trusted_time_valid:
        return RequestState.PENDING_VERIFICATION

    # A validated offline request is still not attendance.
    # Final approval requires server-side transactional processing.
    return RequestState.PENDING_VERIFICATION