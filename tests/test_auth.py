import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import auth


class AuthUnitTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "users.sqlite"
        self.secret_patch = mock.patch.dict("os.environ", {"JWT_SECRET": "test-secret-key-for-unit-tests"})
        self.secret_patch.start()

    def tearDown(self):
        self.secret_patch.stop()
        self._tmp.cleanup()

    def test_password_hash_and_verify(self):
        pw_hash = auth.hash_password("S3cur3P@ss!")
        self.assertTrue(pw_hash.startswith("$2"))
        self.assertTrue(auth.verify_password("S3cur3P@ss!", pw_hash))
        self.assertFalse(auth.verify_password("wrong-password", pw_hash))

    def test_init_seeds_default_users_and_authenticates(self):
        auth.init_users_db(self.db_path)
        users = auth.list_users(self.db_path)
        self.assertEqual([u.username for u in users], ["admin", "researcher", "viewer"])

        admin = auth.authenticate_user("admin", "admin123", self.db_path)
        self.assertIsNotNone(admin)
        self.assertEqual(admin.role, "admin")
        self.assertIsNone(auth.authenticate_user("admin", "badpass", self.db_path))

    def test_create_user_and_duplicate_rejected(self):
        created = auth.create_user("alice", "alicepass1", role="researcher", db_path=self.db_path)
        self.assertEqual(created.username, "alice")
        self.assertEqual(created.role, "researcher")
        with self.assertRaises(sqlite3.IntegrityError):
            auth.create_user("alice", "alicepass2", role="viewer", db_path=self.db_path)
        with self.assertRaises(ValueError):
            auth.create_user("bob", "bobpass1", role="superuser", db_path=self.db_path)

    def test_jwt_create_decode_and_tamper_detection(self):
        user = auth.create_user("bob", "bobpass1", role="viewer", db_path=self.db_path)
        token = auth.create_access_token(user, expires_minutes=15)
        payload = auth.decode_access_token(token)
        self.assertEqual(payload["sub"], "bob")
        self.assertEqual(payload["role"], "viewer")

        parts = token.split(".")
        tampered = f"{parts[0]}.{parts[1]}.invalid_signature"
        with self.assertRaises(ValueError):
            auth.decode_access_token(tampered)

    def test_jwt_expired_token_rejected(self):
        user = auth.create_user("eve", "evepass1", role="viewer", db_path=self.db_path)
        with mock.patch("auth.time.time", return_value=1000):
            token = auth.create_access_token(user, expires_minutes=1)
        with mock.patch("auth.time.time", return_value=1061):
            with self.assertRaises(ValueError):
                auth.decode_access_token(token)


if __name__ == "__main__":
    unittest.main()
