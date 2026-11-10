import unittest

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519

from mobile_api.device_crypto_v2 import (
    ALGORITHM,
    DeviceCryptoError,
    load_p256_public_key,
    verify_p256_signature,
    verify_versioned_signature,
)


class AndroidDeviceCryptoV2Tests(unittest.TestCase):

    def setUp(self):
        self.private = ec.generate_private_key(ec.SECP256R1())
        self.public = self.private.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        self.message = b"WCCR-MOBILE-CLOCK-V1\x00test-event"
        self.signature = self.private.sign(
            self.message, ec.ECDSA(hashes.SHA256())
        )

    def test_valid_signature(self):
        self.assertTrue(verify_p256_signature(
            self.public, self.message, self.signature
        ))

    def test_tampered_message(self):
        self.assertFalse(verify_p256_signature(
            self.public, self.message + b"!", self.signature
        ))

    def test_wrong_device_key(self):
        other = ec.generate_private_key(ec.SECP256R1())
        other_der = other.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        self.assertFalse(verify_p256_signature(
            other_der, self.message, self.signature
        ))

    def test_modified_signature(self):
        modified = self.private.sign(
            b"different-event", ec.ECDSA(hashes.SHA256())
        )
        self.assertFalse(verify_p256_signature(
            self.public, self.message, modified
        ))

    def test_malformed_signature(self):
        with self.assertRaises(DeviceCryptoError):
            verify_p256_signature(
                self.public, self.message, b"invalid"
            )

    def test_empty_message(self):
        with self.assertRaises(DeviceCryptoError):
            verify_p256_signature(
                self.public, b"", self.signature
            )

    def test_invalid_public_key(self):
        with self.assertRaises(DeviceCryptoError):
            load_p256_public_key(b"invalid")

    def test_wrong_curve(self):
        other = ec.generate_private_key(ec.SECP384R1())
        other_der = other.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        with self.assertRaises(DeviceCryptoError):
            load_p256_public_key(other_der)

    def test_ed25519_key_rejected(self):
        key = ed25519.Ed25519PrivateKey.generate()
        der = key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        with self.assertRaises(DeviceCryptoError):
            load_p256_public_key(der)

    def test_unsupported_algorithm(self):
        with self.assertRaises(DeviceCryptoError):
            verify_versioned_signature(
                "none", self.public, self.message, self.signature
            )

    def test_versioned_valid_signature(self):
        self.assertTrue(verify_versioned_signature(
            ALGORITHM, self.public, self.message, self.signature
        ))

    def test_boolean_key_rejected(self):
        with self.assertRaises(DeviceCryptoError):
            load_p256_public_key(True)


if __name__ == "__main__":
    unittest.main()
