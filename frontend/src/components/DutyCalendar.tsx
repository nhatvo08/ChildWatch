"use client";

import { useEffect, useState, type FormEvent } from "react";
import { CalendarPlus } from "lucide-react";
import { formatVietnamTime, schoolTimeInput, schoolTimeUtc } from "@/lib/labels";
import { getDuty, getDutyChannels, getOperators, removeDuty, saveDuty } from "@/lib/operations";
import type { Duty, DutyChannels } from "@/lib/types";

export function DutyCalendar() {
  const [routes, setRoutes] = useState<DutyChannels>();
  const [operators, setOperators] = useState<string[]>([]);
  const [shifts, setShifts] = useState<Duty[] | null>(null);
  const [primary, setPrimary] = useState("");
  const [backup, setBackup] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const [clock, setClock] = useState(() => Date.now());

  useEffect(() => {
    let active = true;
    Promise.all([getOperators(), getDuty(), getDutyChannels().catch(() => undefined)]).then(([names, list, channels]) => {
      if (!active) return;
      setRoutes(channels);
      setOperators(names);
      setShifts(list);
    }).catch(() => { if (active) setError("Chưa tải được lịch trực. Hãy làm mới."); });
    const timer = window.setInterval(() => setClock(Date.now()), 30000);
    return () => { active = false; clearInterval(timer); };
  }, [refresh]);

  async function add(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    const starts_at = schoolTimeUtc(String(form.get("start")));
    const ends_at = schoolTimeUtc(String(form.get("end")));
    if (starts_at >= ends_at) return setError("Giờ kết thúc phải sau giờ bắt đầu.");
    if (!primary || !backup || primary === backup) return setError("Chọn hai người khác nhau.");
    setBusy(true);
    setError("");
    try {
      await saveDuty({ starts_at, ends_at, primary, backup });
      setRefresh(v => v + 1);
    } catch { setError("Chưa tạo được ca. Hãy kiểm tra các ca trùng giờ và quyền của người trực."); }
    finally { setBusy(false); }
  }

  async function remove(item: Duty) {
    if (!window.confirm(`Xóa ca của ${item.primary} từ ${formatVietnamTime(item.starts_at)}? Các phiếu chưa kết luận vẫn được giữ.`)) return;
    setError("");
    setBusy(true);
    try {
      await removeDuty(item.id);
      setRefresh(n => n + 1);
    } catch { setError("Không xóa được ca. Hãy làm mới lịch để kiểm tra."); }
    finally { setBusy(false); }
  }

  const active = shifts?.find(s => Date.parse(s.starts_at) <= clock && Date.parse(s.ends_at) > clock);
  const valid = (s: Duty) => operators.includes(s.primary) && operators.includes(s.backup);

  function routing(a: string, b: string) {
    if (!routes) return "Chưa kiểm tra được kênh nhận tin.";
    const x = routes.channels[a], y = routes.channels[b];
    if (!x || !y) return "Cần kiểm tra lại quyền người trực.";
    const warnings = [];
    for (const [name, info] of [[a, x], [b, y]] as const) {
      if (info.route === "desk") warnings.push(name + " thiếu kênh cá nhân, tin chuyển về bàn trực.");
      if (info.route === "missing") warnings.push(name + " chưa có kênh nhận, tin sẽ chờ gửi.");
    }
    if (x.group === y.group && x.route !== "missing") warnings.push("Trùng kênh nhận, chỉ gửi một lời nhắc.");
    return warnings.join(" ");
  }

  return <section className="space-y-4 print:hidden">
    <header className="cw-header">
      <h2 className="text-lg font-semibold">Lịch trực khu vực chính</h2>
      <button className="cw-button" onClick={() => { setError(""); setRefresh(n => n + 1); }}>Làm mới lịch</button>
    </header>
    {error && <p role="alert" className="cw-error">{error}</p>}
    {shifts && <>
      {active && valid(active) ?
        <p className="cw-info">Đang trực · {active.primary} · Dự phòng · {active.backup} · Hết ca lúc {formatVietnamTime(active.ends_at)}</p> :
        <p className="cw-warning">Chưa có đủ người trực hợp lệ vào thời điểm này.</p>}
      {routes && !routes.desk && <p className="cw-warning">Chưa cấu hình kênh bàn trực khi trống ca.</p>}
      {primary && backup && routing(primary, backup) && <p role="status" className="cw-warning">{routing(primary, backup)}</p>}
      {operators.length < 2 ? <p className="cw-muted">Cần ít nhất hai tài khoản giám thị đang hoạt động có quyền xem camera để phân ca.</p> :
        <form className="cw-card grid items-end gap-3 p-4 sm:grid-cols-2 xl:grid-cols-[1fr_1fr_1fr_1fr_auto]" onSubmit={add}>
          <label className="cw-field">Bắt đầu · Giờ Việt Nam
            <input type="datetime-local" className="cw-input" name="start" defaultValue={schoolTimeInput()} required />
          </label>
          <label className="cw-field">Kết thúc
            <input type="datetime-local" className="cw-input" name="end" required />
          </label>
          <label className="cw-field">Người trực chính
            <select className="cw-input" value={primary} onChange={e => { setPrimary(e.target.value); if (backup === e.target.value) setBackup(""); }} required>
              <option value="">Chọn giám thị</option>
              {operators.map(name => <option key={name}>{name}</option>)}
            </select>
          </label>
          <label className="cw-field">Người dự phòng
            <select className="cw-input" value={backup} onChange={e => setBackup(e.target.value)} required>
              <option value="">Chọn dự phòng</option>
              {operators.filter(name => name !== primary).map(name => <option key={name}>{name}</option>)}
            </select>
          </label>
          <button className="cw-primary" disabled={busy}><CalendarPlus size={15} /> Thêm ca</button>
        </form>}
      {shifts.length > 0 && <div className="cw-card max-h-96 overflow-auto">
        <table className="cw-table">
          <thead><tr><th>Bắt đầu</th><th>Kết thúc</th><th>Trực chính</th><th>Dự phòng</th><th>Tình trạng</th><th>Thao tác</th></tr></thead>
          <tbody>{shifts.map((s,i) => <tr key={s.id}>
            <td>{formatVietnamTime(s.starts_at)}</td>
            <td>{formatVietnamTime(s.ends_at)}
              {shifts[i+1] && Date.parse(shifts[i+1].starts_at) > Math.max(clock, Date.parse(s.ends_at)) &&
                <p className="cw-muted">Trống đến {formatVietnamTime(shifts[i+1].starts_at)}</p>}
            </td>
            <td>{s.primary}</td><td>{s.backup}</td>
            <td>{Date.parse(s.ends_at) <= clock ? "Đã kết thúc" : !valid(s) ? "Kiểm tra quyền" : s.id === active?.id ? "Đang trực" : "Sắp tới"}
              {Date.parse(s.ends_at) > clock && routing(s.primary, s.backup) &&
                <p className="cw-warning mt-1">{routing(s.primary, s.backup)}</p>}
            </td>
            <td><button className="cw-button" disabled={busy} onClick={() => remove(s)}>Xóa ca</button></td>
          </tr>)}</tbody>
        </table>
      </div>}
    </>}
  </section>;
}
