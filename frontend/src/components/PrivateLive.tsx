"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { Eye, EyeOff } from "lucide-react";
import { Dialog } from "./Dialog";
import { useUser } from "./Session";

const closed: Record<number, string> = {
  4401: "Chưa xác thực được. Hãy kiểm tra mật khẩu và dùng mã xác thực mới.",
  4403: "Tài khoản hoặc kết nối này chưa được phép xem riêng.",
  4409: "Chưa nhận được hình trực tiếp từ camera.",
  4408: "Đã hết thời gian xem riêng.",
};

// One socket per authorization. The shared, protected stream stays underneath the canvas.
export function PrivateLive() {
  const { username } = useUser();
  const [prompt, setPrompt] = useState(false);
  const [pending, setPending] = useState(false);
  const [remaining, setRemaining] = useState(0);
  const [message, setMessage] = useState("");
  const canvas = useRef<HTMLCanvasElement>(null);
  const channel = useRef<WebSocket | null>(null);
  const timer = useRef<number | undefined>(undefined);

  const close = useCallback((reason: string, detail = "") => {
    const socket = channel.current;
    channel.current = null;
    if (canvas.current) canvas.current.width = 0;
    clearInterval(timer.current);
    if (socket) {
      socket.onopen = socket.onmessage = socket.onerror = socket.onclose = null;
      socket.close(1000, reason);
    }
    setPrompt(false);
    setPending(false);
    setRemaining(0);
    setMessage(detail);
  }, []);

  useEffect(() => {
    function hidden() { if (document.hidden) close("hidden"); }
    function leave() { close("navigation"); }
    function offline() { close("offline"); }
    document.addEventListener("visibilitychange", hidden);
    window.addEventListener("pagehide", leave);
    window.addEventListener("beforeprint", leave);
    window.addEventListener("offline", offline);
    return () => {
      document.removeEventListener("visibilitychange", hidden);
      window.removeEventListener("pagehide", leave);
      window.removeEventListener("beforeprint", leave);
      window.removeEventListener("offline", offline);
      leave();
    };
  }, [close]);

  function authorize(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (channel.current || document.hidden || location.protocol !== "https:") return;
    const form = new FormData(event.currentTarget);
    const reason = String(form.get("reason")).trim();
    if (reason.length < 5) return setMessage("Nêu lý do cụ thể, tối thiểu 5 ký tự.");
    event.currentTarget.reset();
    setMessage("");
    setPending(true);

    let socket: WebSocket;
    try {
      socket = new WebSocket("wss://" + location.host + "/ws/private");
    } catch {
      return close("error", "Chưa mở được kết nối riêng.");
    }
    channel.current = socket;
    let expires = 0;
    let deadline = Date.now() + 10000;
    let decoding = false;
    function check() {
      if (socket !== channel.current) return false;
      if (document.hidden) return close("hidden");
      const now = Date.now();
      if (now >= deadline) return close("timeout", "Mất kết nối xem riêng. Đã che mặt lại.");
      if (expires) {
        if (now >= expires) return close("expired", closed[4408]);
        setRemaining(Math.ceil((expires - now) / 1000));
      }
      return true;
    }
    timer.current = window.setInterval(check, 250);
    socket.onopen = () => {
      socket.onopen = null;
      if (check()) socket.send(JSON.stringify({ password: form.get("password"), otp: form.get("otp"), reason }));
      form.delete("password");
      form.delete("otp");
    };
    socket.onclose = e => close("server", closed[e.code] ?? "Kết nối riêng đã đóng.");
    socket.onerror = () => close("error", "Kết nối riêng bị gián đoạn.");
    socket.onmessage = async e => {
      if (!check()) return;
      try {
        if (!expires) {
          const { expires_at } = JSON.parse(e.data);
          if (!Number.isFinite(expires_at)) throw new Error();
          expires = Math.min(expires_at * 1000, Date.now() + 300000);
          deadline = Date.now() + 3000;
          if (check()) { setPrompt(false); setPending(false); }
          return;
        }
        if (!(e.data instanceof Blob)) throw new Error();
        if (decoding) return;
        decoding = true;
        const frame = await createImageBitmap(e.data);
        try {
          const target = canvas.current;
          if (!check() || !target) return;
          if (target.width !== frame.width) target.width = frame.width;
          if (target.height !== frame.height) target.height = frame.height;
          const context = target.getContext("2d");
          if (!context) throw new Error();
          context.drawImage(frame, 0, 0);
          deadline = Date.now() + 3000;
        } finally {
          frame.close();
          decoding = false;
        }
      } catch {
        if (socket === channel.current) close("decode", "Không đọc được hình riêng. Đã che mặt lại.");
      }
    };
  }

  if (typeof location === "undefined" || location.protocol !== "https:") {
    return <p className="cw-muted px-4 pt-3">Để xem không che mặt, hãy mở trang bằng kết nối nội bộ được bảo vệ.</p>;
  }
  return <div className="space-y-2 px-4 pt-3 print:hidden">
    <canvas className="pointer-events-none absolute inset-x-0 top-0 aspect-video w-full object-contain"
      ref={canvas} aria-label="Hình trực tiếp dành riêng cho quản trị viên" hidden={!remaining} />
    {remaining > 0 ? <div className="cw-warning flex flex-wrap items-center justify-between gap-2">
      <span className="break-all">Đang xem riêng · {username} · <strong className="tabular-nums">
        {Math.floor(remaining / 60)}:{String(remaining % 60).padStart(2, "0")}</strong></span>
      <button className="cw-button text-cream-ink dark:text-graphite-ink" onClick={() => close("manual")}>
        <EyeOff size={15} /> Che mặt lại
      </button>
    </div> : <button className="cw-button" onClick={() => { setMessage(""); setPrompt(true); }}>
      <Eye size={15} /> Xem không che mặt
    </button>}
    {message && !prompt && <p role="status" className="cw-warning">{message}</p>}
    {prompt && <Dialog title="Xác thực để xem riêng" onClose={() => close("cancel")}>
      <form onSubmit={authorize} className="space-y-3">
        <p className="text-sm">Chỉ dùng để xác minh tình huống trực tiếp. Hình rõ chỉ hiện trong thẻ này tối đa 5 phút.
          Hệ thống lưu lý do và thời gian xem. Khi rời thẻ, hình sẽ được che lại.</p>
        <label className="cw-field">Lý do xem
          <input className="cw-input" name="reason" required minLength={5} maxLength={160} autoComplete="off"
            placeholder="Không ghi tên học sinh" />
        </label>
        <label className="cw-field">Mật khẩu của {username}
          <input className="cw-input" name="password" type="password" required maxLength={256} autoComplete="off" />
        </label>
        <label className="cw-field">Mã xác thực mới, chưa dùng khi đăng nhập
          <input className="cw-input" name="otp" autoComplete="one-time-code" inputMode="numeric"
            pattern="[0-9]{6}" maxLength={6} required placeholder="6 chữ số" />
        </label>
        {message && <p role="alert" className="cw-error">{message}</p>}
        <button className="cw-primary" disabled={pending}>{pending ? "Đang xác thực…" : "Xác thực và xem"}</button>
      </form>
    </Dialog>}
  </div>;
}
