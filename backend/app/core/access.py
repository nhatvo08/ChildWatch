"""One-camera identities, revocable sessions and tamper-evident access log."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import secrets
import struct
import threading
import time
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, SecretStr
from starlette.requests import HTTPConnection
from backend.app.core.lan import topic_url

router = APIRouter(prefix="/api/v1")
COOKIE = "cw_session"
TTL = 8 * 3600


class Login(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: SecretStr = Field(max_length=512)
    otp: str = Field(default="", max_length=8)


class Account(BaseModel):
    username: str = Field(pattern=r"^[a-zA-Z0-9_.-]{2,48}$")
    role: Literal["operator", "admin", "board"]
    enabled: bool = True
    camera_access: bool = True
    clear_live: bool = False
    password: SecretStr | None = Field(default=None, min_length=12, max_length=256)
    totp_secret: SecretStr | None = Field(default=None, min_length=32, max_length=64)


def otp_at(secret: str, step: int) -> str:
    key = base64.b32decode(secret.upper(), casefold=True)
    digest = hmac.digest(key, struct.pack(">Q", step), "sha1")
    offset = digest[-1] & 15
    return f"{(int.from_bytes(digest[offset : offset + 4], 'big') & 0x7FFFFFFF) % 1000000:06d}"


def derive(password: str, salt: str) -> str:
    return hashlib.scrypt(
        password.encode(), salt=bytes.fromhex(salt), n=32768, r=8, p=1, maxmem=64 * 1024 * 1024
    ).hex()


def public(row):
    return dict(
        username=row["username"],
        role=row["role"],
        enabled=bool(row["enabled"]),
        camera_access=bool(row["camera_access"]),
        clear_live=bool(row["clear_live"]),
        mfa=bool(row["otp"]),
    )


def chain_hash(prev, fields):
    return hashlib.sha256((prev + json.dumps(fields, ensure_ascii=True)).encode()).hexdigest()


class Access:
    def __init__(self, db):
        self.db = db
        self.sessions = {}
        self.attempts = {}
        self.lock = threading.RLock()
        self._scrypt_sem = threading.BoundedSemaphore(2)
        with db.tx() as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS accounts(
                  username TEXT PRIMARY KEY, role TEXT, enabled INTEGER, camera_access INTEGER,
                  salt TEXT, password_hash TEXT, otp TEXT, last_step INTEGER DEFAULT -1);
                CREATE TABLE IF NOT EXISTS audit(
                  id INTEGER PRIMARY KEY, at_utc TEXT, actor TEXT, action TEXT, target TEXT,
                  result TEXT, digest TEXT);
            """)
            if "clear_live" not in {row[1] for row in c.execute("PRAGMA table_info(accounts)")}:
                c.execute("ALTER TABLE accounts ADD COLUMN clear_live INTEGER NOT NULL DEFAULT 0")
            self.accounts = bool(c.execute("SELECT 1 FROM accounts LIMIT 1").fetchone())
        seed = os.getenv("CHILDWATCH_ADMIN_PASSWORD")
        if not self.accounts and seed:
            self.save(
                Account(
                    username="admin",
                    role="admin",
                    password=seed,
                    totp_secret=os.getenv("CHILDWATCH_ADMIN_TOTP"),
                )
            )

    @property
    def mode(self):
        if self.accounts:
            return "accounts"
        if os.getenv("CHILDWATCH_AUTH_TOKEN", "").strip() and os.getenv("CHILDWATCH_SCHOOL_MODE") != "1":
            return "token"
        return "demo"

    def log(self, actor, action, target, result="ok"):
        # No query string, note, password, clip path or camera URI in the audit.
        fields = [datetime.now(timezone.utc).isoformat(), actor, action, target, result]
        with self.db.tx() as c:
            prev = c.execute("SELECT digest FROM audit ORDER BY id DESC LIMIT 1").fetchone()
            c.execute(
                "INSERT INTO audit VALUES(NULL,?,?,?,?,?,?)",
                (*fields, chain_hash(prev[0] if prev else "", fields)),
            )

    def save(self, data):
        if data.clear_live and (data.role != "admin" or not data.camera_access):
            raise HTTPException(422, "Chỉ quản trị viên có quyền camera mới được xem riêng.")
        if data.totp_secret:
            try:
                otp_at(data.totp_secret.get_secret_value(), 1)
            except ValueError as exc:
                raise HTTPException(422, "Khóa xác thực không hợp lệ.") from exc

        new_salt: str | None = None
        new_digest: str | None = None
        if data.password:
            new_salt = secrets.token_hex(16)
            # Run CPU/memory-heavy scrypt outside both access.lock and db._lock.
            with self._scrypt_sem:
                new_digest = derive(data.password.get_secret_value(), new_salt)

        with self.lock, self.db.tx() as c:
            old = c.execute("SELECT * FROM accounts WHERE username=?", (data.username,)).fetchone()
            if not old and not data.password:
                raise HTTPException(422, "Cần mật khẩu cho tài khoản mới.")
            if new_salt is not None and new_digest is not None:
                salt, digest = new_salt, new_digest
            else:
                salt, digest = old["salt"], old["password_hash"]
            secret = data.totp_secret.get_secret_value() if data.totp_secret else (old["otp"] if old else "")
            if data.role == "admin" and not secret:
                raise HTTPException(422, "Quản trị viên cần mã thiết lập xác thực hai bước.")
            if secret:
                try:
                    otp_at(secret, 1)
                except ValueError as exc:
                    raise HTTPException(422, "Khóa xác thực không hợp lệ.") from exc
            if data.role != "admin" or not data.enabled:
                if not c.execute(
                    "SELECT 1 FROM accounts WHERE enabled AND role='admin' AND username<>?", (data.username,)
                ).fetchone():
                    raise HTTPException(409, "Cần giữ một quản trị viên đang hoạt động.")
            c.execute(
                "INSERT OR REPLACE INTO accounts VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    data.username,
                    data.role,
                    data.enabled,
                    data.camera_access,
                    salt,
                    digest,
                    secret,
                    old["last_step"] if old and secret == old["otp"] else -1,
                    data.clear_live,
                ),
            )
            self.sessions = {
                k: v for k, v in self.sessions.items() if v[0]["username"] != data.username and self.accounts
            }
            self.accounts = True
            return public(c.execute("SELECT * FROM accounts WHERE username=?", (data.username,)).fetchone())

    def identify(self, req: HTTPConnection):
        mode = self.mode
        if mode == "demo":
            if (
                os.getenv("CHILDWATCH_SCHOOL_MODE") == "1"
                or os.getenv("CHILDWATCH_REQUIRE_AUTH") == "1"
                or not req.client
                or req.client.host not in ("127.0.0.1", "::1", "testclient")
            ):
                return None
            return self.local_user()
        auth = req.headers.get("authorization", "")
        if mode == "token" and auth.startswith("Bearer ") and self.token_ok(auth[7:].strip()):
            return self.local_user()
        sid = req.cookies.get(COOKIE)
        sess = self.sessions.get(sid)
        if sess and sess[1] > time.monotonic() and sess[2] == mode:
            return sess[0]
        return None

    @staticmethod
    def local_user():
        return dict(username="admin", role="admin", enabled=True, camera_access=True, clear_live=False, mfa=False)

    @staticmethod
    def token_ok(value):
        token = os.getenv("CHILDWATCH_AUTH_TOKEN", "").strip()
        return bool(token and hmac.compare_digest(value.encode(), token.encode()))

    def login(self, req, data, *, recheck=False):
        key = req.client.host if req.client else "-"
        now = time.monotonic()
        req_step = int(time.time() // 30)
        password = data.password.get_secret_value()
        token_matched = False
        row_snapshot: dict[str, str] | None = None

        # Phase 1 (< 1 ms): rate-limit check & read salt/hash, then release both locks.
        with self.lock:
            attempts = [a for a in self.attempts.get(key, []) if now - a < 60]
            if len(attempts) >= 8:
                raise HTTPException(429, "Vui lòng thử lại sau một phút.")
            self.attempts[key] = attempts + [now]
            mode_snapshot = self.mode
            if mode_snapshot == "token" and self.token_ok(password):
                token_matched = True
            elif self.accounts:
                with self.db.tx() as c:
                    r = c.execute(
                        "SELECT username, salt, password_hash FROM accounts WHERE username=? AND enabled",
                        (data.username,),
                    ).fetchone()
                    if r is not None:
                        row_snapshot = {
                            "username": r["username"],
                            "salt": r["salt"],
                            "password_hash": r["password_hash"],
                        }

        # Phase 2 (outside all locks): bounded scrypt derivation (always runs with dummy salt if user missing).
        password_ok = False
        if not token_matched and mode_snapshot == "accounts":
            salt_for_kdf = row_snapshot["salt"] if row_snapshot is not None else "00" * 16
            with self._scrypt_sem:
                candidate = derive(password, salt_for_kdf)
            if row_snapshot is not None and hmac.compare_digest(candidate, row_snapshot["password_hash"]):
                password_ok = True

        # Phase 3 (< 1 ms): re-verify enabled state, atomic TOTP anti-replay update, issue session.
        user = None
        if token_matched:
            with self.lock:
                if self.mode == "token":
                    user = self.local_user()
        elif password_ok and row_snapshot is not None:
            with self.lock, self.db.tx() as c:
                row = c.execute(
                    "SELECT * FROM accounts WHERE username=? AND enabled", (data.username,)
                ).fetchone()
                if row is not None and hmac.compare_digest(row["password_hash"], row_snapshot["password_hash"]):
                    if not row["otp"]:
                        user = public(row)
                    else:
                        for slot in (req_step, req_step - 1, req_step + 1):
                            if slot > row["last_step"] and hmac.compare_digest(
                                data.otp.encode(), otp_at(row["otp"], slot).encode()
                            ):
                                cur = c.execute(
                                    "UPDATE accounts SET last_step=? WHERE username=? AND last_step < ?",
                                    (slot, data.username, slot),
                                )
                                if cur.rowcount == 1:
                                    user = public(row)
                                break

        if not user:
            self.log("anonymous", "login", "session", "denied")
            raise HTTPException(401, "Kiểm tra tài khoản, mật khẩu và mã xác thực.")

        with self.lock:
            self.attempts.pop(key, None)
            if recheck:
                if self.mode != "accounts" or user != self.identify(req) or not user["clear_live"]:
                    raise HTTPException(403)
                return None, user
            sid = secrets.token_urlsafe(32)
            now_after = time.monotonic()
            self.sessions = {k: v for k, v in self.sessions.items() if v[1] > now_after}
            self.sessions[sid] = (user, now_after + TTL, self.mode)
            return sid, user

    def can_stream(self, req):
        user = self.identify(req)
        return bool(user and user["camera_access"] and same_origin(req))


def same_origin(req):
    origin = req.headers.get("origin")
    return not origin or origin in ("http://" + req.headers["host"], "https://" + req.headers["host"])


def allowed(user, method, path):
    admin = user["role"] == "admin"
    board = admin or user["role"] == "board"
    if path.startswith(("/reports", "/duty", "/auth/operators")):
        return board
    if path.startswith(("/auth/", "/audit")):
        return admin
    if not user["camera_access"]:
        return False
    if path.startswith(("/stream/", "/events")) and path not in ("/stream/upload", "/stream/privacy"):
        return method == "GET" or user["role"] != "board"
    return admin


async def guard(req, call_next):
    path = req.url.path
    access = req.app.state.access
    user = access.identify(req)
    req.state.user = user
    if not path.startswith("/api/"):
        return await call_next(req)
    if req.method not in ("GET", "HEAD") and not same_origin(req):
        return JSONResponse({"detail": "Nguồn yêu cầu không hợp lệ."}, status_code=403)
    sub = path.removeprefix("/api/v1/").rstrip("/")
    key = "/" + sub
    if key in ("/auth/me", "/auth/login", "/auth/logout"):
        return await call_next(req)
    if not user or not allowed(user, req.method, key):
        await asyncio.to_thread(
            access.log, user["username"] if user else "anonymous", req.method, key[:130], "denied"
        )
        return JSONResponse({"detail": "Không có quyền truy cập."}, status_code=403 if user else 401)
    if (
        os.getenv("CHILDWATCH_SCHOOL_MODE") == "1"
        and req.method == "POST"
        and (key in ("/notifications/test", "/training/datasets/pull", "/training/jobs", "/stream/upload"))
    ):
        return JSONResponse({"detail": "Thao tác này chỉ dùng trên máy phát triển."}, status_code=403)
    response = await call_next(req)
    skip_duplicate_privacy_log = (
        req.method == "POST" and key == "/stream/privacy" and response.status_code == 200
    )
    if not skip_duplicate_privacy_log and (
        req.method != "GET"
        or "/keyframe/" in path
        or path.endswith(("/clip", "/mjpeg"))
        or key.startswith("/events/")
        or key.startswith("/reports")
    ):
        await asyncio.to_thread(access.log, user["username"], req.method, key[:130], str(response.status_code))
    return response


def session_payload(request, user):
    school = os.getenv("CHILDWATCH_SCHOOL_MODE") == "1"
    admin = bool(user and user["role"] == "admin" and user["camera_access"])
    dev = admin and not school
    capabilities = dict(
        upload_video=dev, test_notification=dev,
        train=dev and (request.app.state.paths.repo_root / "training/scripts/train_fusion.py").is_file(),
    )
    route = "none"
    if user and user["camera_access"] and user["role"] == "operator":
        if topic_url("user:" + user["username"]):
            route = "personal"
        elif topic_url("desk"):
            route = "desk"
        else:
            route = "missing"
    return {"mode": request.app.state.access.mode, "user": user, "capabilities": capabilities, "lan_route": route}


@router.get("/auth/me")
def me(request: Request):
    return session_payload(request, request.state.user)


@router.post("/auth/login")
def login(data: Login, request: Request, response: Response):
    access = request.app.state.access
    sid, user = access.login(request, data)
    response.set_cookie(
        COOKIE,
        sid,
        max_age=TTL,
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https" or os.getenv("CHILDWATCH_SECURE_COOKIE") == "1",
    )
    access.log(user["username"], "login", "session")
    return session_payload(request, user)


@router.post("/auth/logout")
def logout(request: Request, response: Response):
    access = request.app.state.access
    with access.lock:
        access.sessions.pop(request.cookies.get(COOKIE), None)
    if request.state.user:
        access.log(request.state.user["username"], "logout", "session")
    response.delete_cookie(COOKIE)
    return {"ok": True}


@router.get("/auth/users")
def users(request: Request):
    with request.app.state.db.tx() as c:
        return [public(row) for row in c.execute("SELECT * FROM accounts ORDER BY username")]


@router.get("/auth/operators")
def operators(request: Request):
    return [
        u["username"]
        for u in users(request)
        if u["role"] == "operator" and u["enabled"] and u["camera_access"]
    ]


@router.post("/auth/users")
def save(data: Account, request: Request):
    return request.app.state.access.save(data)


@router.get("/audit")
def audit(request: Request, limit: int = Query(50, ge=1, le=500)):
    valid, prev, entries = True, "", []
    with request.app.state.db.tx() as c:
        for row in c.execute("SELECT * FROM audit ORDER BY id"):
            fields = list(row)[1:6]
            valid &= chain_hash(prev, fields) == row["digest"]
            prev = row["digest"]
            entries.append(dict(zip(("at_utc", "actor", "action", "target", "result"), fields)))
    return {"valid": valid, "entries": entries[-limit:][::-1]}
