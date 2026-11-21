
"""Revocable enrollment bearer tokens; only SHA256 hashes are stored."""
import hashlib
import sqlite3
import time
from contextlib import closing

def create_schema(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS mobile_enrollment_tokens_v28 (
            token_hash TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            expires_at INTEGER NOT NULL,
            revoked INTEGER NOT NULL DEFAULT 0
                CHECK(revoked IN (0,1))
        )
    """)
    conn.commit()

def _hash(token):
    if type(token) is not str or not token or len(token)>4096:
        raise ValueError("Invalid token")
    return hashlib.sha256(token.encode("utf-8")).hexdigest()

def issue(path,token,user_id,lifetime=900):
    if type(user_id) is not int or user_id<=0 or type(lifetime) is not int or lifetime<=0:
        raise ValueError("Invalid token parameters")
    with closing(sqlite3.connect(str(path),timeout=10)) as conn:
        with conn:
            conn.execute(
                "INSERT INTO mobile_enrollment_tokens_v28 "
                "(token_hash,user_id,expires_at,revoked) VALUES (?,?,?,0)",
                (_hash(token),user_id,int(time.time())+lifetime)
            )

def valid(path,token,user_id):
    if type(user_id) is not int or user_id<=0:
        return False
    with closing(sqlite3.connect(str(path),timeout=10)) as conn:
        return conn.execute(
            "SELECT 1 FROM mobile_enrollment_tokens_v28 "
            "WHERE token_hash=? AND user_id=? AND revoked=0 AND expires_at>?",
            (_hash(token),user_id,int(time.time()))
        ).fetchone() is not None

def revoke_user(path,user_id):
    if type(user_id) is not int or user_id<=0:
        raise ValueError("Invalid user")
    with closing(sqlite3.connect(str(path),timeout=10)) as conn:
        with conn:
            result=conn.execute(
                "UPDATE mobile_enrollment_tokens_v28 SET revoked=1 "
                "WHERE user_id=? AND revoked=0",(user_id,)
            )
            return result.rowcount
