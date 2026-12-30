"use client";

import { useEffect, useState, type FormEvent } from "react";
import { Plus, RefreshCw } from "lucide-react";
import { Dialog } from "@/components/Dialog";
import { useUser } from "@/components/Session";
import { formatVietnamTime, ROLES } from "@/lib/labels";
import { getAudit, getUsers, saveUser } from "@/lib/operations";
import type { AuditLog, Role, User } from "@/lib/types";

function UserForm({ account, users, onSaved }: {
  account?: User;
  users: User[];
  onSaved: (user: User) => void;
}) {
  const first = users.length === 0;
  const [role, setRole] = useState<Role>(account?.role ?? (first ? "admin" : "operator"));
  const [camera, setCamera] = useState(account?.camera_access ?? true);
  const [clearLive, setClearLive] = useState(account?.clear_live ?? false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [secret, setSecret] = useState("");
  const [reveal, setReveal] = useState(false);
  const requireKey = role === "admin" && !account?.mfa;

  function generateKey() {
    const chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
    const bytes = crypto.getRandomValues(new Uint8Array(32));
    setSecret(Array.from(bytes, byte => chars[byte % 32]).join(""));
    setReveal(true);
  }

  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    const username = String(form.get("username")).trim();
    const password = String(form.get("password"));
    const enabled = form.has("enabled");
    const camera_access = form.has("camera_access");
    if (!account && users.some(u => u.username === username)) return setError("Tên đăng nhập đã tồn tại. Chọn Sửa trong danh sách.");
    if (account && !enabled && account.enabled && !window.confirm("Khóa tài khoản này và kết thúc các phiên đang mở?")) return;
    setBusy(true);
    setError("");
    try {
      const result = await saveUser({ username, enabled, role, camera_access,
        clear_live: role === "admin" && camera_access && clearLive,
        password: password || undefined, totp_secret: secret || undefined });
      onSaved(result);
    } catch {
      setError("Không lưu được tài khoản. Kiểm tra mật khẩu, khóa xác thực và bảo đảm còn quản trị viên đang hoạt động.");
    } finally { setBusy(false); }
  }

  return <form onSubmit={submit} className="space-y-4">
    {first && <p className="cw-warning">Tạo quản trị viên đầu tiên sẽ kết thúc phiên hiện tại. Hãy lưu khóa vào ứng dụng xác thực trước khi tiếp tục.</p>}
    <div className="grid gap-4 sm:grid-cols-2">
      <label className="cw-field">Tên đăng nhập
        <input className="cw-input" name="username" required autoComplete="off" readOnly={!!account}
          pattern="[A-Za-z0-9_.\-]{2,48}" defaultValue={account?.username} maxLength={48} />
        <span className="cw-muted">2–48 ký tự gồm chữ không dấu, số, dấu chấm, gạch ngang hoặc gạch dưới.</span>
      </label>
      <label className="cw-field">Vai trò
        <select className="cw-input" value={role} disabled={first} onChange={e => {
          setRole(e.target.value as Role);
          setClearLive(false);
        }}>
          {Object.entries(ROLES).map(([id, value]) => <option key={id} value={id}>{value}</option>)}
        </select>
      </label>
      <label className="cw-field sm:col-span-2">{account ? "Đổi mật khẩu · Bỏ trống để giữ nguyên" : "Mật khẩu"}
        <input className="cw-input" name="password" type="password" autoComplete="new-password"
          minLength={12} maxLength={256} required={!account} placeholder="Ít nhất 12 ký tự" />
      </label>
    </div>
    {(role === "admin" || account?.mfa || secret) && <fieldset className="cw-card space-y-2 p-3">
      <label className="cw-field">{account?.mfa ? "Đổi khóa xác thực · Bỏ trống để giữ nguyên" : "Khóa xác thực hai bước"}
        <input type={reveal ? "text" : "password"} className="cw-input font-mono" value={secret}
          onChange={e => setSecret(e.target.value.toUpperCase().replace(/\s/g, ""))}
          required={requireKey} autoComplete="off" spellCheck={false} minLength={32} maxLength={64}
          pattern="[A-Z2-7]{32,64}" />
      </label>
      <div className="flex flex-wrap gap-2">
        <button type="button" className="cw-button" onClick={generateKey}>Tạo khóa ngẫu nhiên</button>
        <button type="button" className="cw-button" onClick={() => setReveal(v => !v)}>{reveal ? "Ẩn khóa" : "Hiện khóa"}</button>
      </div>
      <p className="cw-muted">Nhập khóa gồm 32–64 ký tự A–Z và 2–7 vào ứng dụng xác thực theo thời gian. Khóa chỉ hiển thị trong lần thiết lập này.</p>
      {secret && <label className="flex items-center gap-2 text-sm" key={secret}>
        <input type="checkbox" required /> Đã lưu khóa vào ứng dụng xác thực
      </label>}
    </fieldset>}
    <div className="flex flex-wrap gap-4 text-sm">
      <label className="flex items-center gap-2"><input name="enabled" type="checkbox" required={first} defaultChecked={account?.enabled ?? true} /> Cho phép đăng nhập</label>
      <label className="flex items-center gap-2"><input name="camera_access" type="checkbox" checked={camera}
        onChange={e => { setCamera(e.target.checked); setClearLive(false); }} /> Xem camera và phiếu khu vực chính</label>
    </div>
    {role === "admin" && camera && <div className="cw-card space-y-1 p-3">
      <label className="flex items-center gap-2 text-sm"><input name="clear_live" type="checkbox" checked={clearLive}
        onChange={e => setClearLive(e.target.checked)} /> Cho phép xem trực tiếp không che mặt</label>
      <p className="cw-muted">Phải xác thực lại và nêu lý do mỗi lần xem, tối đa 5 phút. Ảnh và đoạn phim lưu lại vẫn che mặt.</p>
    </div>}
    {error && <p role="alert" className="cw-error">{error}</p>}
    <button className="cw-primary" disabled={busy}>{busy ? "Đang lưu…" : "Lưu tài khoản"}</button>
  </form>;
}

export default function AccountsPage() {
  const current = useUser();
  const [users, setUsers] = useState<User[] | null>(null);
  const [audit, setAudit] = useState<AuditLog | null>(null);
  const [edit, setEdit] = useState<"new" | User | null>(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [query, setQuery] = useState("");
  const [refresh, setRefresh] = useState(0);

  useEffect(() => {
    let active = true;
    setError("");
    Promise.all([getUsers(), getAudit()]).then(([list, log]) => {
      if (!active) return;
      setUsers(list);
      setAudit(log);
    }).catch(() => { if (active) setError("Chưa tải được danh sách và nhật ký. Hãy làm mới."); });
    return () => { active = false; };
  }, [refresh]);

  function saved(user: User) {
    setEdit(null);
    if (!users?.length || user.username === current.username) {
      window.dispatchEvent(new Event("childwatch-expired"));
      return;
    }
    setNotice(`Đã lưu tài khoản ${user.username}.`);
    setRefresh(n => n + 1);
  }

  const entries = audit?.entries.filter(row =>
    [...Object.values(row), formatVietnamTime(row.at_utc)].join(" ").toLowerCase().includes(query.trim().toLowerCase()));
  return <div className="cw-page">
    <header className="cw-header">
      <div><h1 className="cw-title">Tài khoản và phân quyền</h1>
        <p className="cw-muted">Khu vực chính · Thay đổi quyền sẽ kết thúc phiên của tài khoản đó.</p>
      </div>
      <div className="flex flex-wrap gap-2">
        <button className="cw-button" onClick={() => setRefresh(v => v + 1)}><RefreshCw size={14} /> Làm mới</button>
        <button className="cw-primary" disabled={!users || !!error} onClick={() => setEdit("new")}><Plus size={16} /> Tạo tài khoản</button>
      </div>
    </header>
    {notice && <p role="status" className="cw-info">{notice}</p>}
    {error ? <p className="cw-error" role="alert">{error}</p> : !users ? <p>Đang tải tài khoản…</p> :
      !users.length ? <p className="cw-warning">Chưa có tài khoản. Tạo quản trị viên đầu tiên với xác thực hai bước để bắt đầu phân quyền.</p> :
      <div tabIndex={0} className="cw-card overflow-x-auto">
        <table className="cw-table">
          <thead><tr><th>Tài khoản</th><th>Vai trò</th><th>Quyền xem hình</th><th>Xác thực hai bước</th><th>Trạng thái</th><th>Thao tác</th></tr></thead>
          <tbody>{users.map(user => <tr key={user.username}>
            <td className="font-medium">{user.username}</td><td>{ROLES[user.role]}</td>
            <td>{user.camera_access ? "Khu vực chính" : "Không cấp"}
              {user.clear_live && <p className="cw-muted">Được xem trực tiếp không che mặt</p>}</td>
            <td>{user.mfa ? "Đã bật" : "Chưa bật"}</td>
            <td>{user.enabled ? "Đang hoạt động" : "Đã khóa"}</td>
            <td><button className="cw-button" onClick={() => setEdit(user)}>Sửa</button></td>
          </tr>)}</tbody>
        </table>
      </div>}
    {audit && <section className="space-y-3">
      <div className="cw-header">
        <div><h2 className="font-semibold">Nhật ký thao tác</h2>
          <p className="cw-muted">{audit.entries.length} mục gần nhất · Giờ Việt Nam</p></div>
        <label className="cw-field sm:w-80">Tìm trong nhật ký
          <input className="cw-input" type="search" value={query} onChange={e => setQuery(e.target.value)} placeholder="Giờ, tài khoản, thao tác hoặc mã phiếu" />
        </label>
      </div>
      {audit.valid ? <p className="cw-info">Kiểm tra toàn vẹn nhật ký đạt yêu cầu.</p> :
        <p role="alert" className="cw-error">Nhật ký không toàn vẹn. Cần kiểm tra lại nguồn dữ liệu.</p>}
      <div tabIndex={0} className="cw-card max-h-[480px] overflow-auto">
        {!entries?.length ? <p className="cw-muted p-5">Chưa có mục phù hợp.</p> :
          <table className="cw-table">
            <thead><tr><th>Thời điểm</th><th>Tài khoản</th><th>Thao tác</th><th>Đối tượng</th><th>Kết quả</th></tr></thead>
            <tbody>{entries.map((row, index) => <tr key={index}>
              <td className="whitespace-nowrap">{formatVietnamTime(row.at_utc)}</td><td>{row.actor}</td>
              <td>{row.action}</td><td className="break-all">{row.target}</td><td>{row.result}</td>
            </tr>)}</tbody>
          </table>}
      </div>
    </section>}
    {users && edit && <Dialog title={edit === "new" ? "Tạo tài khoản" : "Sửa tài khoản"} onClose={() => setEdit(null)}>
      <UserForm users={users} account={edit === "new" ? undefined : edit} onSaved={saved} />
    </Dialog>}
  </div>;
}
