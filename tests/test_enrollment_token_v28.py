
import sqlite3, tempfile, unittest
from contextlib import closing
from pathlib import Path
from mobile_api.enrollment_token_v28 import create_schema,issue,valid,revoke_user

class TokenV28Tests(unittest.TestCase):
    def test_lifecycle(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"test.db"
            with closing(sqlite3.connect(path)) as conn:
                create_schema(conn)
            issue(path,"secret-token",7)
            self.assertTrue(valid(path,"secret-token",7))
            self.assertFalse(valid(path,"secret-token",8))
            self.assertEqual(revoke_user(path,7),1)
            self.assertFalse(valid(path,"secret-token",7))
            with closing(sqlite3.connect(path)) as conn:
                stored=conn.execute(
                    "SELECT token_hash FROM mobile_enrollment_tokens_v28"
                ).fetchone()[0]
            self.assertNotEqual(stored,"secret-token")

    def test_expiry(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"test.db"
            with closing(sqlite3.connect(path)) as conn:
                create_schema(conn)
            with patch("mobile_api.enrollment_token_v28.time.time",return_value=100):
                issue(path,"short-token",7,1)
            with patch("mobile_api.enrollment_token_v28.time.time",return_value=102):
                self.assertFalse(valid(path,"short-token",7))

    def test_missing_schema_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"test.db"
            with self.assertRaises(sqlite3.Error):
                valid(path,"token",7)
