import unittest
from types import SimpleNamespace

from mobile_api.employee_auth_v2 import (
    authenticate_employee,
    MobileAuthenticationError,
)


class MobileAuthTests(unittest.TestCase):

    def setUp(self):
        self.calls = []

        class User:
            id = 12

            def check_password(self, password):
                return password == "correct-password"

        self.user = User()

    def lookup(self, username):
        self.calls.append(username)
        return self.user if username == "employee" else None

    def eligible(self, user):
        return user is self.user

    def test_valid_employee(self):
        result = authenticate_employee(
            "employee", "correct-password",
            self.lookup, self.eligible
        )
        self.assertIs(result, self.user)

    def test_wrong_password(self):
        with self.assertRaises(MobileAuthenticationError):
            authenticate_employee(
                "employee", "wrong",
                self.lookup, self.eligible
            )

    def test_unknown_employee(self):
        with self.assertRaises(MobileAuthenticationError):
            authenticate_employee(
                "unknown", "correct-password",
                self.lookup, self.eligible
            )

    def test_ineligible_employee(self):
        with self.assertRaises(MobileAuthenticationError):
            authenticate_employee(
                "employee", "correct-password",
                self.lookup, lambda user: False
            )

    def test_invalid_username(self):
        with self.assertRaises(MobileAuthenticationError):
            authenticate_employee(
                " employee", "correct-password",
                self.lookup, self.eligible
            )

    def test_empty_password(self):
        with self.assertRaises(MobileAuthenticationError):
            authenticate_employee(
                "employee", "",
                self.lookup, self.eligible
            )

    def test_invalid_user_id(self):
        self.user.id = True
        with self.assertRaises(MobileAuthenticationError):
            authenticate_employee(
                "employee", "correct-password",
                self.lookup, self.eligible
            )


if __name__ == "__main__":
    unittest.main()