import unittest
from types import SimpleNamespace

from mobile_api.enrollment_policy import (
    EnrollmentAccessDenied,
    require_distinct_target,
    require_enrollment_admin,
)


class EnrollmentPolicyTests(unittest.TestCase):
    def actor(self, role="superadmin", authenticated=True, uid=1):
        return SimpleNamespace(
            role=role,
            is_authenticated=authenticated,
            id=uid,
        )

    def test_superadmin_register(self):
        self.assertEqual(
            require_enrollment_admin(self.actor(), "register"), 1
        )

    def test_superadmin_revoke(self):
        self.assertEqual(
            require_enrollment_admin(self.actor(), "revoke"), 1
        )

    def test_superadmin_replace(self):
        self.assertEqual(
            require_enrollment_admin(self.actor(), "replace"), 1
        )

    def test_admin_denied(self):
        with self.assertRaises(EnrollmentAccessDenied):
            require_enrollment_admin(self.actor("admin"), "register")

    def test_technician_denied(self):
        with self.assertRaises(EnrollmentAccessDenied):
            require_enrollment_admin(self.actor("technician"), "register")

    def test_unauthenticated_denied(self):
        with self.assertRaises(EnrollmentAccessDenied):
            require_enrollment_admin(
                self.actor(authenticated=False), "register"
            )

    def test_missing_actor_denied(self):
        with self.assertRaises(EnrollmentAccessDenied):
            require_enrollment_admin(None, "register")

    def test_unknown_action_denied(self):
        with self.assertRaises(EnrollmentAccessDenied):
            require_enrollment_admin(self.actor(), "delete_all")

    def test_boolean_id_denied(self):
        with self.assertRaises(EnrollmentAccessDenied):
            require_enrollment_admin(
                self.actor(uid=True), "register"
            )

    def test_distinct_target_allowed(self):
        self.assertEqual(require_distinct_target(1, 101), 101)

    def test_self_enrollment_denied(self):
        with self.assertRaises(EnrollmentAccessDenied):
            require_distinct_target(1, 1)

    def test_invalid_target_denied(self):
        with self.assertRaises(EnrollmentAccessDenied):
            require_distinct_target(1, True)


if __name__ == "__main__":
    unittest.main()