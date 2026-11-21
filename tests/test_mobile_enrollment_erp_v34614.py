import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mobile_api.enrollment_policy import (
    EnrollmentAccessDenied,
    require_enrollment_admin,
    require_distinct_target,
)

CODE = "erp.time_tracking.manage_device_enrollment"
CHECKER = (
    "services.erp_access_service."
    "ErpAccessService.get_override"
)


class MobileERPEnrollmentTests(unittest.TestCase):

    def actor(self, role="admin", uid=25, authenticated=True):
        return SimpleNamespace(
            role=role,
            id=uid,
            is_authenticated=authenticated,
        )

    def test_superadmin_bypass(self):
        actor = self.actor(role="superadmin")
        with patch(CHECKER, side_effect=RuntimeError("DB down")):
            self.assertEqual(
                require_enrollment_admin(actor, "register"), 25
            )

    def test_explicit_allow_register(self):
        actor = self.actor()
        with patch(CHECKER, return_value="ALLOW") as checker:
            self.assertEqual(
                require_enrollment_admin(actor, "register"), 25
            )
            checker.assert_called_once_with(actor, CODE)

    def test_explicit_allow_revoke(self):
        with patch(CHECKER, return_value="ALLOW"):
            self.assertEqual(
                require_enrollment_admin(
                    self.actor("technician"), "revoke"
                ), 25
            )

    def test_explicit_allow_replace(self):
        with patch(CHECKER, return_value="ALLOW"):
            self.assertEqual(
                require_enrollment_admin(
                    self.actor("manager"), "replace"
                ), 25
            )

    def test_default_denied(self):
        with patch(CHECKER, return_value=None):
            with self.assertRaises(EnrollmentAccessDenied):
                require_enrollment_admin(self.actor(), "register")

    def test_deny_denied(self):
        with patch(CHECKER, return_value="DENY"):
            with self.assertRaises(EnrollmentAccessDenied):
                require_enrollment_admin(self.actor(), "register")

    def test_unexpected_effect_denied(self):
        for effect in (True, 1, "allow", "", "UNKNOWN"):
            with self.subTest(effect=effect):
                with patch(CHECKER, return_value=effect):
                    with self.assertRaises(EnrollmentAccessDenied):
                        require_enrollment_admin(
                            self.actor(), "register"
                        )

    def test_db_error_denied(self):
        with patch(
            CHECKER, side_effect=RuntimeError("DB unavailable")
        ):
            with self.assertRaises(EnrollmentAccessDenied):
                require_enrollment_admin(self.actor(), "register")

    def test_anonymous_denied(self):
        with patch(CHECKER, return_value="ALLOW"):
            with self.assertRaises(EnrollmentAccessDenied):
                require_enrollment_admin(
                    self.actor(authenticated=False), "register"
                )

    def test_invalid_actor_id_denied(self):
        with patch(CHECKER, return_value="ALLOW"):
            with self.assertRaises(EnrollmentAccessDenied):
                require_enrollment_admin(
                    self.actor(uid=True), "register"
                )

    def test_invalid_action_denied(self):
        with patch(CHECKER, return_value="ALLOW"):
            with self.assertRaises(EnrollmentAccessDenied):
                require_enrollment_admin(
                    self.actor(), "delete_all"
                )

    def test_self_enrollment_denied(self):
        with self.assertRaises(EnrollmentAccessDenied):
            require_distinct_target(25, 25)

    def test_other_employee_allowed(self):
        self.assertEqual(require_distinct_target(25, 26), 26)

    def test_legacy_grant_cannot_authorize(self):
        with patch(
            "services.access_control_service."
            "AccessControlService.has_permission",
            return_value=True,
        ) as legacy:
            with patch(CHECKER, return_value=None):
                with self.assertRaises(EnrollmentAccessDenied):
                    require_enrollment_admin(
                        self.actor(), "register"
                    )
            legacy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
