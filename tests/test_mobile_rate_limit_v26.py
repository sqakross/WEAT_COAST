import os
import sqlite3
from contextlib import closing
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

from mobile_api.mobile_rate_limit_v26 import (
    check_and_record,
    create_schema,
    identity_key,
)


class RateLimiterV26Tests(unittest.TestCase):

    def setUp(self):
        handle, self.path = tempfile.mkstemp(suffix=".sqlite3")
        os.close(handle)
        with closing(sqlite3.connect(self.path)) as conn:
            create_schema(conn)

    def tearDown(self):
        if os.path.exists(self.path):
            os.remove(self.path)

    def attempt(self, ip="192.0.2.10", user="employee", now=1000):
        return check_and_record(
            self.path, ip, user, now=now
        )

    def test_five_attempts_allowed(self):
        self.assertEqual(
            [self.attempt() for _ in range(5)],
            [False] * 5,
        )

    def test_sixth_attempt_blocked(self):
        for _ in range(5):
            self.attempt()
        self.assertTrue(self.attempt())

    def test_window_expiration(self):
        for _ in range(5):
            self.attempt()
        self.assertTrue(self.attempt(now=1299))
        self.assertFalse(self.attempt(now=1300))

    def test_username_case_insensitive(self):
        for _ in range(5):
            self.attempt(user="Employee")
        self.assertTrue(self.attempt(user="employee"))

    def test_separate_ip(self):
        for _ in range(5):
            self.attempt()
        self.assertFalse(self.attempt(ip="192.0.2.11"))

    def test_no_raw_identity_stored(self):
        self.attempt()
        with closing(sqlite3.connect(self.path)) as conn:
            rows = conn.execute(
                "SELECT identity_hash "
                "FROM mobile_login_limits_v26"
            ).fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(rows[0][0]), 64)
        self.assertNotIn("employee", rows[0][0])

    def test_concurrent_limit(self):
        def worker(_):
            return self.attempt()

        with ThreadPoolExecutor(max_workers=10) as pool:
            results = list(pool.map(worker, range(12)))

        self.assertEqual(results.count(False), 5)
        self.assertEqual(results.count(True), 7)

    def test_database_failure_not_allowed(self):
        with closing(sqlite3.connect(self.path)) as conn:
            conn.execute("DROP TABLE mobile_login_limits_v26")
            conn.commit()

        with self.assertRaises(sqlite3.Error):
            self.attempt()

    def test_identity_validation(self):
        with self.assertRaises(ValueError):
            identity_key("", "employee")
        with self.assertRaises(ValueError):
            identity_key("192.0.2.10", "")


if __name__ == "__main__":
    unittest.main()