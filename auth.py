import os
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from config import CACHE

USERS_DB = CACHE / "users.sqlite"
SECRET_FILE = CACHE / ".jwt_secret"
VALID_ROLES = ("viewer", "researcher", "admin")
JWT_ALGORITHM = "HS256"
JWT_EXPIRES_MINUTES = int(os.environ.get("JWT_EXPIRES_MINUTES", "60"))

_user_lock = threading.Lock()
_secret_lock = threading.Lock()
_cached_secret: str | None = None

bearer_scheme = HTTPBearer(auto_error=False)


@dataclass
class User:
    id: int
    username: str
    role: str
    is_active: bool
    created_at: str


def get_jwt_secret() -> str:
    env_secret = os.environ.get("JWT_SECRET")
    if env_secret:
        return env_secret
    global _cached_secret
    with _secret_lock:
        if _cached_secret:
            return _cached_secret
        if SECRET_FILE.exists():
            _cached_secret = SECRET_FILE.read_text(encoding="utf-8").strip()
            if _cached_secret:
                return _cached_secret
        SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
        _cached_secret = secrets.token_urlsafe(48)
        SECRET_FILE.write_text(_cached_secret, encoding="utf-8")
        return _cached_secret


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    hashed = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())
    return hashed.decode("utf-8")


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    try:
        return bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8"))
    except Exception:
        return False


def create_access_token(user: User, expires_minutes: int = JWT_EXPIRES_MINUTES) -> str:
    """Create an HS256 JWT access token using PyJWT."""
    now = int(time.time())
    payload = {
        "sub": user.username,
        "uid": user.id,
        "role": user.role,
        "iat": now,
        "exp": now + max(1, expires_minutes) * 60,
    }
    token = jwt.encode(payload, get_jwt_secret(), algorithm=JWT_ALGORITHM)
    return token if isinstance(token, str) else token.decode("utf-8")


def decode_access_token(token: str) -> dict:
    """Validate an HS256 JWT using PyJWT and return its payload, or raise ValueError."""
    try:
        payload = jwt.decode(
            token,
            get_jwt_secret(),
            algorithms=[JWT_ALGORITHM],
            options={"require": ["exp", "sub", "role"]},
        )
    except jwt.PyJWTError as exc:
        raise ValueError(str(exc)) from exc

    if payload.get("role") not in VALID_ROLES:
        raise ValueError("Invalid role in token")
    return payload


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = Path(db_path or USERS_DB)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_users_db(db_path: Path | None = None) -> None:
    """Create the users table and seed default demo accounts if empty."""
    with _user_lock:
        conn = _connect(db_path)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                )
                """
            )
            count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            if count == 0 and os.environ.get("SEED_DEFAULT_USERS", "1") != "0":
                now = datetime.now().isoformat(timespec="seconds")
                defaults = [
                    ("admin", os.environ.get("DEFAULT_ADMIN_PASSWORD", "admin123"), "admin"),
                    ("researcher", os.environ.get("DEFAULT_RESEARCHER_PASSWORD", "researcher123"), "researcher"),
                    ("viewer", os.environ.get("DEFAULT_VIEWER_PASSWORD", "viewer123"), "viewer"),
                ]
                for username, raw_pw, role in defaults:
                    conn.execute(
                        "INSERT INTO users (username, password_hash, role, is_active, created_at) VALUES (?, ?, ?, 1, ?)",
                        (username, hash_password(raw_pw), role, now),
                    )
            conn.commit()
        finally:
            conn.close()


def _row_to_user(row: sqlite3.Row | None) -> User | None:
    if row is None:
        return None
    return User(
        id=int(row["id"]),
        username=row["username"],
        role=row["role"],
        is_active=bool(row["is_active"]),
        created_at=row["created_at"],
    )


def get_user_by_username(username: str, db_path: Path | None = None) -> tuple[User, str] | None:
    init_users_db(db_path)
    with _user_lock:
        conn = _connect(db_path)
        try:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            if row is None:
                return None
            return _row_to_user(row), row["password_hash"]
        finally:
            conn.close()


def create_user(username: str, password: str, role: str = "viewer", db_path: Path | None = None) -> User:
    if role not in VALID_ROLES:
        raise ValueError(f"Role must be one of: {', '.join(VALID_ROLES)}")
    init_users_db(db_path)
    now = datetime.now().isoformat(timespec="seconds")
    pw_hash = hash_password(password)
    with _user_lock:
        conn = _connect(db_path)
        try:
            cur = conn.execute(
                "INSERT INTO users (username, password_hash, role, is_active, created_at) VALUES (?, ?, ?, 1, ?)",
                (username, pw_hash, role, now),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
            return _row_to_user(row)
        finally:
            conn.close()


def list_users(db_path: Path | None = None) -> list[User]:
    init_users_db(db_path)
    with _user_lock:
        conn = _connect(db_path)
        try:
            rows = conn.execute("SELECT * FROM users ORDER BY id ASC").fetchall()
            return [_row_to_user(r) for r in rows]
        finally:
            conn.close()


def authenticate_user(username: str, password: str, db_path: Path | None = None) -> User | None:
    found = get_user_by_username(username, db_path)
    if found is None:
        return None
    user, pw_hash = found
    if not user.is_active or not verify_password(password, pw_hash):
        return None
    return user


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = decode_access_token(credentials.credentials)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    found = get_user_by_username(payload["sub"])
    if found is None or not found[0].is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or inactive",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return found[0]


def require_role(*allowed_roles: str):
    """FastAPI dependency enforcing that the authenticated user has one of allowed_roles."""
    def _checker(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Requires role: {', '.join(allowed_roles)}",
            )
        return current_user

    return _checker
