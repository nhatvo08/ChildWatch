"use client";

import { useEffect, useState } from "react";
import { ArrowUpRight, Printer, RefreshCw } from "lucide-react";
import { DutyCalendar } from "@/components/DutyCalendar";
import { useUser } from "@/components/Session";
import { formatVietnamTime } from "@/lib/labels";
import { eventQuery, getReport } from "@/lib/operations";
import type { DailyReport, EventFilters, Report } from "@/lib/types";

function duration(seconds: number) {
  const value = Math.floor(seconds);
  return [Math.floor(value / 3600), Math.floor(value / 60) % 60, value % 60]
    .map(n => String(n).padStart(2, "0")).join(":");
}
function date(day: string) { return day.split("-").reverse().join("/"); }
function href(filters: EventFilters) {
  return "/events/?" + eventQuery({ ...filters, report: true });
}

function Statistics({ report }: { report: Report }) {
  const { camera_access } = useUser();
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const all = [...report.rows].sort((a, b) => a.day.localeCompare(b.day));
  const first = all.at(0)?.day;
  const last = all.at(-1)?.day;
  if (!first || !last) return <p className="cw-warning">Chưa có dữ liệu trong kỳ này.</p>;
  const start = from || first;
  const end = to || last;
  const rows = all.filter(r => r.day >= start && r.day <= end);
  const sum = (key: Exclude<keyof DailyReport, "day">) => rows.reduce((total, row) => total + row[key], 0);
  const acked = sum("acked_in_time");
  const due = sum("ack_due");
  const max = Math.max(1, ...rows.map(row => row.total));
  const unknown = rows.filter(r => !r.observed_sec && !r.offline_sec).length;
  const cards: [string, number, EventFilters][] = [
    ["Tổng số phiếu", sum("total"), {}],
    ["Đỏ · Khẩn", sum("red"), { level: "RED_CONFIRMED", origin: "camera" }],
    ["Vàng · Đã xếp hàng", sum("yellow"), { level: "YELLOW_REVIEW", origin: "camera" }],
    ["Đỏ chờ nhận", sum("waiting_ack"), { level: "RED_CONFIRMED", origin: "camera", state: "pending" }],
    ["Chờ kết luận", sum("pending"), { state: "open" }],
    ["Quá hạn", sum("overdue"), { state: "overdue" }],
    ["Xác nhận sự cố", sum("confirmed_violence"), { state: "confirmed_violence" }],
    ["Đùa giỡn", sum("playful"), { state: "playful" }],
    ["Báo nhầm", sum("false_positive"), { state: "false_positive" }],
    ["Bỏ sót đã xác minh", sum("missed"), { origin: "manual", state: "confirmed_violence" }],
  ];

  return <>
    <div className="flex flex-wrap items-end justify-between gap-3">
      <div>
        <h2 className="font-semibold">{date(start)} – {date(end)}</h2>
        <p className="cw-muted">Tổng hợp theo giờ Việt Nam, loại trừ video mẫu và sự cố thiết bị. Chỉ lưu dữ liệu 30 ngày gần nhất.</p>
      </div>
      <div className="flex flex-wrap gap-2 print:hidden">
        <label className="cw-field">Từ ngày
          <input className="cw-input" type="date" min={first} max={end} value={start} onChange={e => setFrom(e.target.value)} />
        </label>
        <label className="cw-field">Đến ngày
          <input className="cw-input" type="date" min={start} max={last} value={end} onChange={e => setTo(e.target.value)} />
        </label>
      </div>
    </div>
    {start < first || end > last || start > end ? <p className="cw-warning">Chọn khoảng ngày hợp lệ trong kỳ đã chọn.</p> :
      <>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5 print:grid-cols-5">
          {cards.map(([label, count, filters]) => {
            const contents = <>
              <span className="cw-muted flex items-center justify-between gap-2">{label}{camera_access && <ArrowUpRight className="shrink-0 print:hidden" size={14} />}</span>
              <strong className="mt-1 block text-2xl font-semibold tabular-nums">{count}</strong>
            </>;
            return camera_access ?
              <a key={label} href={href({ start, end, ...filters })} className="cw-card p-3 hover:border-cream-ink dark:hover:border-graphite-ink">{contents}</a> :
              <div key={label} className="cw-card p-3">{contents}</div>;
          })}
        </div>
        <div className="grid gap-4 xl:grid-cols-[1fr_2fr]">
          <div className="cw-card space-y-3 p-4">
            <div>
              <p className="cw-muted">Nhận cảnh báo đỏ trong 60 giây</p>
              <p className="text-xl font-semibold">{due ?
                `${(100 * acked / due).toLocaleString("vi-VN", { maximumFractionDigits: 1 })}% · ${acked}/${due} ca` : "Chưa có dữ liệu"}</p>
              <p className="cw-muted">Chỉ tính ca đã nhận hoặc đã đến hạn.</p>
            </div>
            <dl className="space-y-2 text-sm tabular-nums">
              {[
                ["Vàng phát hiện", sum("yellow") + sum("limited")],
                ["Vàng bị giới hạn", sum("limited")],
                ["Có hình", duration(sum("observed_sec"))],
                ["Mất giám sát đã ghi nhận", duration(sum("offline_sec"))],
              ].map(([label, value]) => <div key={label} className="flex justify-between gap-2"><dt>{label}</dt><dd className="font-medium">{value}</dd></div>)}
            </dl>
          </div>
          <section className="cw-card space-y-3 p-4">
            <h3 className="text-sm font-semibold">Số phiếu theo ngày</h3>
            <div className="flex flex-wrap gap-4 text-xs">
              <span className="flex items-center gap-1.5"><i className="h-2.5 w-2.5 rounded-sm bg-rose-700" /> Đỏ</span>
              <span className="flex items-center gap-1.5"><i className="h-2.5 w-2.5 rounded-sm bg-amber-500" /> Vàng</span>
              <span className="flex items-center gap-1.5"><i className="h-2.5 w-2.5 rounded-sm bg-stone-500" /> Giáo viên báo</span>
            </div>
            <div className="overflow-x-auto pb-1">
              <div className="flex h-40 items-end gap-1" style={{ minWidth: rows.length * 28 }}>
                {rows.map(row => {
                  const manual = row.total - row.red - row.yellow;
                  const label = `${date(row.day)} · Đỏ ${row.red} · Vàng ${row.yellow} · Giáo viên báo ${manual}`;
                  return <figure key={row.day} className="flex h-full flex-1 flex-col items-center justify-end text-xs" title={label} aria-label={label}>
                    <span className="mb-1 font-medium">{row.total || (row.observed_sec ? "0" : "—")}</span>
                    {([["bg-stone-500", manual], ["bg-amber-500", row.yellow], ["bg-rose-700", row.red]] as const).map(([color, value]) =>
                      <div key={color} className={`w-3/4 max-w-10 ${color}`} style={{ height: 108 * value / max }} />)}
                    <figcaption className="cw-muted w-full border-t border-cream-border pt-1 text-center dark:border-graphite-border">{row.day.slice(-2)}</figcaption>
                  </figure>;
                })}
              </div>
            </div>
          </section>
        </div>
        {unknown > 0 && <p className="cw-warning">Có {unknown} ngày chưa ghi nhận thời lượng giám sát. Không dùng các ngày này để kết luận camera hoạt động ổn định.</p>}
        <div className="cw-card overflow-x-auto print:overflow-visible">
          <table className="cw-table text-right print:text-xs">
            <caption className="p-3 text-left text-sm font-semibold">Đối chiếu từng ngày · Thời lượng tính theo giờ, phút, giây</caption>
            <thead><tr>
              {["Ngày", "Đỏ", "Vàng", "Giới hạn", "Sự cố", "Đùa giỡn", "Báo nhầm", "Chờ", "Quá hạn", "Bỏ sót", "Nhận đúng hạn", "Có hình", "Mất hình"].map(title =>
                <th className="text-right" key={title}>{title}</th>)}
            </tr></thead>
            <tbody>{[...rows].reverse().map(r => <tr key={r.day}>
              <td>{camera_access ? <a className="underline" href={href({ start: r.day, end: r.day })}>{date(r.day)}</a> : date(r.day)}</td>
              <td>{r.red}</td><td>{r.yellow}</td><td>{r.limited}</td><td>{r.confirmed_violence}</td><td>{r.playful}</td>
              <td>{r.false_positive}</td><td>{r.pending}</td><td>{r.overdue}</td><td>{r.missed}</td>
              <td>{r.ack_due ? `${r.acked_in_time}/${r.ack_due}` : "—"}</td>
              <td>{r.observed_sec || r.offline_sec ? duration(r.observed_sec) : "—"}</td>
              <td>{r.observed_sec || r.offline_sec ? duration(r.offline_sec) : "—"}</td>
            </tr>)}</tbody>
          </table>
        </div>
        <p className="cw-muted">Bỏ sót đã xác minh nằm trong nhóm sự cố. Quá hạn nằm trong nhóm chờ kết luận. Dấu gạch ngang biểu thị chưa có dữ liệu.</p>
      </>}
    <section className="cw-card space-y-3 p-4">
      <div className="cw-header">
        <div>
          <h3 className="font-semibold">Vào vùng cấm · Toàn kỳ {date(first)} – {date(last)}</h3>
          <p className="cw-muted">Thống kê riêng theo vùng cho cả kỳ báo cáo. Một lượt có thể liên quan tới phiếu sự cố khác.</p>
        </div>
        {camera_access && <a className="cw-button print:hidden" href={href({ start: first, end: last, kind: "restricted_entry" })}>Xem phiếu vùng cấm</a>}
      </div>
      {!report.zones?.length ? <p className="cw-muted">Chưa có lượt vào vùng cấm trong kỳ.</p> :
        <div className="overflow-x-auto print:overflow-visible">
          <table className="cw-table print:text-xs">
            <thead><tr><th>Tên vùng</th><th>Số lượt</th><th>Xác nhận</th><th>Báo nhầm</th><th>Có liên kết</th><th>Nhận trung bình</th></tr></thead>
            <tbody>{report.zones.map((zone, i) => <tr key={i}>
              <td>{zone.name}</td><td>{zone.total}</td><td>{zone.confirmed}</td><td>{zone.false_positive}</td>
              <td>{zone.linked}</td><td>{zone.mean_ack_sec == null ? "Chưa có dữ liệu" : zone.mean_ack_sec.toLocaleString("vi-VN", { maximumFractionDigits: 1 }) + " giây"}</td>
            </tr>)}</tbody>
          </table>
        </div>}
      <p className="cw-muted">Mất hình đã ghi nhận trên camera trong toàn kỳ · {all.some(r => r.observed_sec || r.offline_sec)
        ? duration(all.reduce((s, r) => s + r.offline_sec, 0)) : "Chưa có dữ liệu"}</p>
    </section>
    <section className="cw-card grid gap-3 p-4 text-sm sm:grid-cols-2">
      <div>
        <h3 className="font-medium">{report.shadow_mode ? "Chạy thử im lặng" : "Đã bật cảnh báo"}</h3>
        <p className="cw-muted">Ghi nhận {report.shadow_days} ngày chạy im lặng trong 30 ngày qua.</p>
        <p className="cw-muted break-all">Phiên bản đang chạy · {report.model_version}</p>
      </div>
      <div>
        <h3 className="font-medium">{report.waiting_delivery} thông báo chờ gửi</h3>
        <p className="cw-muted">Lần thử gửi gần nhất · {report.last_attempt_utc ? formatVietnamTime(report.last_attempt_utc) : "Chưa ghi nhận"}</p>
      </div>
    </section>
  </>;
}

export default function ReportsPage() {
  const [days, setDays] = useState(7);
  const [refresh, setRefresh] = useState(0);
  const [report, setReport] = useState<Report | null>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    let active = true;
    setError(false);
    setReport(null);
    getReport(days).then(data => { if (active) setReport(data); })
      .catch(() => { if (active) setError(true); });
    return () => { active = false; };
  }, [days, refresh]);

  return <div className="cw-page">
    <header className="cw-header">
      <div><h1 className="cw-title">Báo cáo ban giám hiệu</h1>
        <p className="cw-muted">Khu vực chính · 1 camera · Không kèm hình ảnh và ghi chú cá nhân</p>
      </div>
      <div className="flex flex-wrap items-end gap-2 print:hidden">
        <label className="cw-field">Kỳ báo cáo
          <select className="cw-input" value={days} onChange={e => setDays(Number(e.target.value))}>
            {[1, 7, 14, 30].map(n => <option key={n} value={n}>{n === 1 ? "Hôm nay" : n + " ngày gần nhất"}</option>)}
          </select>
        </label>
        <button className="cw-button" onClick={() => setRefresh(v => v + 1)}><RefreshCw size={14} /> Làm mới</button>
        <button className="cw-primary" disabled={!report} onClick={() => window.print()}><Printer size={15} /> In báo cáo</button>
      </div>
    </header>
    {error ? <p role="alert" className="cw-error">Không tải được báo cáo. Hãy làm mới để thử lại.</p> :
      report ? <Statistics report={report} /> : <p role="status">Đang tổng hợp dữ liệu…</p>}
    <DutyCalendar />
  </div>;
}
