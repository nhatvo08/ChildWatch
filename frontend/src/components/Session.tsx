"use client";

import { createContext, useContext, useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { LogOut, ShieldCheck } from "lucide-react";
import { getSession, login, logout } from "@/lib/operations";
import { ROLES } from "@/lib/labels";
import type { SessionInfo, User } from "@/lib/types";

const UserContext = createContext<(User & Omit<SessionInfo, "user">) | null>(null);

export function useUser() {
  const user = useContext(UserContext);
  if (!user) throw new Error("Cần đăng nhập.");
  return user;
}

function LoginForm({ mode, onSuccess }: { mode: SessionInfo["mode"]; onSuccess: (s: SessionInfo) => void }) {
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const token = mode === "token";

  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (busy) return;
    const form = new FormData(e.currentTarget);
    const username = token ? "admin" : String(form.get("username")).trim();
    const otp = form.get("otp")?.toString().trim();
    setBusy(true);
    setError("");
    try {
      const session = await login(username, String(form.get("password")), otp || undefined);
      if (!session.user?.enabled) throw new Error();
      onSuccess(session);
    } catch {
      setError("Không đăng nhập được. Kiểm tra thông tin đăng nhập và mã xác thực hoặc liên hệ quản trị viên.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className="cw-card mx-auto w-full max-w-sm space-y-4 p-6">
      <div className="flex items-center gap-2 text-sm font-semibold"><ShieldCheck size={20} /> ChildWatch</div>
      <h1 className="cw-title">Đăng nhập</h1>
      {!token && <label className="cw-field">Tài khoản
        <input name="username" className="cw-input" autoComplete="username" required />
      </label>}
      <label className="cw-field">{token ? "Khóa truy cập" : "Mật khẩu"}
        <input name="password" type="password" className="cw-input" autoComplete="current-password" required />
      </label>
      {!token && <label className="cw-field">Mã xác thực nếu đã thiết lập
        <input name="otp" className="cw-input" autoComplete="one-time-code" inputMode="numeric" pattern="[0-9]{6}" maxLength={6} placeholder="6 chữ số" />
      </label>}
      {error && <p className="cw-error" role="alert">{error}</p>}
      <button type="submit" className="cw-primary w-full" disabled={busy}>{busy ? "Đang kiểm tra…" : "Đăng nhập"}</button>
    </form>
  );
}

export function Session({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<SessionInfo | null>(null);
  const [unreachable, setUnreachable] = useState(false);
  const [logoutFailed, setLogoutFailed] = useState(false);
  const [signingOut, setSigningOut] = useState(false);
  const serial = useRef(0);
  const user = session?.user?.enabled ? session.user : null;

  useEffect(() => {
    if (signingOut || logoutFailed) return;
    async function check() {
      const current = ++serial.current;
      try {
        const data = await getSession();
        if (serial.current !== current) return;
        setUnreachable(false);
        setSession(data);
      } catch {
        if (serial.current !== current) return;
        setSession(null);
        setUnreachable(true);
      }
    }
    function expired() {
      setSession(null);
      void check();
    }
    void check();
    const timer = window.setInterval(check, 10000);
    window.addEventListener("focus", check);
    window.addEventListener("pageshow", check);
    window.addEventListener("childwatch-expired", expired);
    return () => {
      serial.current++;
      clearInterval(timer);
      window.removeEventListener("focus", check);
      window.removeEventListener("pageshow", check);
      window.removeEventListener("childwatch-expired", expired);
    };
  }, [signingOut, logoutFailed]);

  async function signOut() {
    serial.current++;
    setSession(null);
    setSigningOut(true);
    setLogoutFailed(false);
    try {
      await logout();
    } catch {
      setLogoutFailed(true);
    } finally {
      setSigningOut(false);
    }
  }

  if (!session || !user) {
    return <main className="grid min-h-screen place-items-center p-4">
      {logoutFailed ? <div className="cw-card space-y-4 p-5">
        <p role="alert">Chưa thể kết thúc phiên trên máy chủ. Vui lòng thử lại trước khi rời máy.</p>
        <button className="cw-primary" onClick={signOut}>Thử đăng xuất lại</button>
      </div> : session && session.mode !== "demo" ?
        <LoginForm mode={session.mode} onSuccess={(value) => { serial.current++; setSession(value); }} /> :
        <p role="status">{signingOut ? "Đang đăng xuất…" : unreachable ? "Chưa kết nối được với thiết bị. Đang thử lại…" : "Đang kiểm tra phiên đăng nhập…"}</p>}
    </main>;
  }

  return (
    <UserContext.Provider key={[session.mode, user.username, user.role, user.camera_access, user.clear_live].join("/")}
      value={{ ...user, mode: session.mode, capabilities: session.capabilities, lan_route: session.lan_route }}>
      <header className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 border-b border-cream-border bg-cream-surface px-4 py-2 text-xs dark:border-graphite-border dark:bg-graphite-surface print:hidden">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <strong className="break-all">{user.username}</strong>
          <span>{ROLES[user.role]}</span>
          <span className="cw-muted">{user.camera_access ? "Khu vực chính · 1 camera" : "Chưa được cấp quyền xem hình"}</span>
        </div>
        {session.mode === "demo" ?
          <span className="font-medium text-amber-800 dark:text-amber-300">Chế độ thử nghiệm · Chưa bảo vệ bằng tài khoản</span> :
          <button className="flex items-center gap-2 py-2 font-medium hover:underline" onClick={signOut}>
            <LogOut size={14} /> Đăng xuất
          </button>}
      </header>
      {children}
    </UserContext.Provider>
  );
}
