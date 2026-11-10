import unittest
import uuid
from types import SimpleNamespace

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from mobile_api.enrollment_service_v1 import (
    EnrollmentError,
    EnrollmentServiceV1,
)


class EnrollmentServiceTests(unittest.TestCase):
    def setUp(self):
        self.service = EnrollmentServiceV1()
        self.actor = SimpleNamespace(
            id=1, role="superadmin", is_authenticated=True
        )
        self.user_id = 101
        self.device_id = str(uuid.uuid4())
        self.private = ec.generate_private_key(ec.SECP256R1())
        self.public = self.private.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )

    def begin(self):
        return self.service.begin(
            self.actor, self.user_id,
            self.device_id, self.public
        )

    def sign(self, challenge):
        return self.private.sign(
            self.service.signing_bytes(challenge),
            ec.ECDSA(hashes.SHA256()),
        )

    def confirm(self, challenge, signature):
        return self.service.confirm(
            self.actor, challenge.challenge_id,
            self.user_id, self.device_id,
            self.public, signature,
        )

    def test_valid_enrollment_proof(self):
        challenge = self.begin()
        result = self.confirm(challenge, self.sign(challenge))
        self.assertTrue(result["proof_verified"])

    def test_replay_rejected(self):
        challenge = self.begin()
        signature = self.sign(challenge)
        self.confirm(challenge, signature)
        with self.assertRaises(EnrollmentError):
            self.confirm(challenge, signature)

    def test_wrong_signature(self):
        challenge = self.begin()
        wrong = self.private.sign(
            b"wrong-message", ec.ECDSA(hashes.SHA256())
        )
        with self.assertRaises(EnrollmentError):
            self.confirm(challenge, wrong)

    def test_wrong_device(self):
        challenge = self.begin()
        self.device_id = str(uuid.uuid4())
        with self.assertRaises(EnrollmentError):
            self.confirm(challenge, self.sign(challenge))

    def test_wrong_employee(self):
        challenge = self.begin()
        self.user_id = 102
        with self.assertRaises(EnrollmentError):
            self.confirm(challenge, self.sign(challenge))

    def test_wrong_key(self):
        challenge = self.begin()
        other = ec.generate_private_key(ec.SECP256R1())
        self.public = other.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        with self.assertRaises(EnrollmentError):
            self.confirm(challenge, self.sign(challenge))

    def test_expired_challenge(self):
        challenge = self.begin()
        from dataclasses import replace
        import time
        self.service._pending[challenge.challenge_id] = replace(
            challenge, expires_at=time.monotonic() - 1
        )
        with self.assertRaises(EnrollmentError):
            self.confirm(challenge, self.sign(challenge))

    def test_admin_denied(self):
        self.actor.role = "admin"
        with self.assertRaises(PermissionError):
            self.begin()

    def test_technician_denied(self):
        self.actor.role = "technician"
        with self.assertRaises(PermissionError):
            self.begin()

    def test_self_enrollment_denied(self):
        self.user_id = 1
        with self.assertRaises(PermissionError):
            self.begin()

    def test_invalid_uuid_denied(self):
        self.device_id = "invalid"
        with self.assertRaises(EnrollmentError):
            self.begin()

    def test_distinct_nonces(self):
        first = self.begin()
        second = self.begin()
        self.assertNotEqual(first.nonce, second.nonce)


if __name__ == "__main__":
    unittest.main()
