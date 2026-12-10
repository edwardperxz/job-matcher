"""Usuarios y perfiles en SQLite, con tokens JWT."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt

TOKEN_HOURS = 24


class UserStore:
    def __init__(self, data_dir: Path):
        data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = data_dir / "users.db"
        self.secret = os.environ.get("JWT_SECRET") or self._local_secret(data_dir)
        with self._conn() as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS users ("
                " email TEXT PRIMARY KEY, password_hash TEXT NOT NULL, salt TEXT NOT NULL,"
                " profile_json TEXT, created_at TEXT NOT NULL)"
            )

    @staticmethod
    def _local_secret(data_dir: Path) -> str:
        path = data_dir / ".jwt_secret"
        if not path.exists():
            path.write_text(secrets.token_urlsafe(48))
        return path.read_text().strip()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    @staticmethod
    def _hash(password: str, salt: str) -> str:
        return hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000).hex()

    # ----------------------------------------------------------------- auth
    def login_or_register(self, email: str, password: str) -> tuple[bool, bool]:
        """Devuelve (ok, creado). Si el email no existe se registra (comportamiento de la demo)."""
        with self._conn() as c:
            row = c.execute("SELECT password_hash, salt FROM users WHERE email=?", (email,)).fetchone()
            if row is None:
                salt = secrets.token_hex(16)
                c.execute(
                    "INSERT INTO users (email, password_hash, salt, created_at) VALUES (?,?,?,?)",
                    (email, self._hash(password, salt), salt, datetime.now(timezone.utc).isoformat()),
                )
                return True, True
            return hmac.compare_digest(row[0], self._hash(password, row[1])), False

    def register(self, email: str, password: str) -> bool:
        with self._conn() as c:
            if c.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
                return False
        self.login_or_register(email, password)
        return True

    def create_token(self, email: str) -> str:
        now = datetime.now(timezone.utc)
        payload = {"sub": email, "iat": now, "exp": now + timedelta(hours=TOKEN_HOURS)}
        return jwt.encode(payload, self.secret, algorithm="HS256")

    def verify_token(self, token: str) -> str | None:
        try:
            return jwt.decode(token, self.secret, algorithms=["HS256"]).get("sub")
        except jwt.PyJWTError:
            return None

    # -------------------------------------------------------------- profile
    def get_profile(self, email: str) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT profile_json FROM users WHERE email=?", (email,)).fetchone()
        return json.loads(row[0]) if row and row[0] else None

    def save_profile(self, email: str, profile: dict) -> None:
        with self._conn() as c:
            c.execute("UPDATE users SET profile_json=? WHERE email=?", (json.dumps(profile), email))
