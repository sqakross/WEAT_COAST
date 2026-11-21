import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mobile_api.enrollment_policy import (
    EnrollmentAccessDenied,
    require_enrollment_admin,
    require_distinct_target,
)


class MobileEnrollmentPermissionTests(unittest.TestCase):

    def actor(self, role="admin", uid=25, authenticated=True):
        return SimpleNamespace(
            role=role,
            id=uid,
            is_authenticated=authenticated,
        )

    def test_superadmin_default_access(self):
        actor = self.actor("superadmin")
        self.assertEqual(
            require_enrollment_admin(actor, "register"), 25
        )

    def test_delegated_admin_allowed(self):
        actor = self.actor("admin")
        with patch(
            "services.erp_access_service."
            "ErpAccessService.get_override",
            return_value="ALLOW",
        ) as checker:
            self.assertEqual(
                require_enrollment_admin(actor, "register"), 25
            )
            checker.assert_called_once_with(
                actor, "erp.time_tracking.manage_device_enrollment"
            )

    def test_delegated_technician_allowed(self):
        actor = self.actor("technician")
        with patch(
            "services.erp_access_service."
            "ErpAccessService.get_override",
            return_value="ALLOW",
        ):
            self.assertEqual(
                require_enrollment_admin(actor, "revoke"), 25
            )

    def test_permission_denied(self):
        with patch(
            "services.erp_access_service."
            "ErpAccessService.get_override",
            return_value=None,
        ):
            with self.assertRaises(EnrollmentAccessDenied):
                require_enrollment_admin(
                    self.actor(), "register"
                )

    def test_permission_error_denied(self):
        with patch(
            "services.erp_access_service."
            "ErpAccessService.get_override",
            side_effect=RuntimeError("DB unavailable"),
        ):
            with self.assertRaises(EnrollmentAccessDenied):
                require_enrollment_admin(
                    self.actor(), "register"
                )

    def test_non_boolean_result_denied(self):
        with patch(
            "services.erp_access_service."
            "ErpAccessService.get_override",
            return_value=1,
        ):
            with self.assertRaises(EnrollmentAccessDenied):
                require_enrollment_admin(
                    self.actor(), "register"
                )

    def test_unauthenticated_denied(self):
        with self.assertRaises(EnrollmentAccessDenied):
            require_enrollment_admin(
                self.actor(authenticated=False), "register"
            )

    def test_invalid_id_denied(self):
        with self.assertRaises(EnrollmentAccessDenied):
            require_enrollment_admin(
                self.actor(uid=True), "register"
            )

    def test_unknown_action_denied(self):
        with self.assertRaises(EnrollmentAccessDenied):
            require_enrollment_admin(
                self.actor(), "delete_all"
            )

    def test_self_enrollment_denied(self):
        with self.assertRaises(EnrollmentAccessDenied):
            require_distinct_target(25, 25)

    def test_other_employee_allowed(self):
        self.assertEqual(
            require_distinct_target(25, 26), 26
        )


if __name__ == "__main__":
    unittest.main()
