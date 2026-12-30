"use client";

import { Plus, RefreshCw } from "lucide-react";
import { useEffect, useState, type FormEvent } from "react";
import { Dialog } from "@/components/Dialog";
import { EventPanel } from "@/components/EventPanel";
import { useUser } from "@/components/Session";
import {
  FILTER_LEVEL_OPTIONS, INCIDENT_KINDS, eventSource, formatVietnamTime, getAlertPresentation,
  getEventKindLabel, getReviewBadgeClass, isOpen, reviewLabel, schoolTimeInput, schoolTimeUtc,
} from "@/lib/labels";
import { getEvent, getEventsPage, PAGE_SIZE, reportMissed } from "@/lib/operations";
import type { EventFilters, EventRecord, EventsPage, IncidentKind } from "@/lib/types";

const statuses = {
  open: "Đang xử lý", closed: "Đã kết luận", pending: "Chờ nhận", acknowledged: "Đã nhận",
  uncertain: "Không chắc", overdue: "Quá hạn", confirmed_violence: "Xác nhận sự cố",
  confirmed_entry: "Xác nhận vào vùng cấm",
  playful: "Đùa giỡn", false_positive: "Báo nhầm",
};
const kinds = [...INCIDENT_KINDS, "restricted_entry", "tamper"] as const;

function MissedForm({ onSaved }: { onSaved: (item: EventRecord) => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    const onset = String(form.get("when"));
    const note = String(form.get("note")).trim();
    if (onset > schoolTimeInput() || !note) return setError("Kiểm tra lại thời điểm và ghi chú.");
    setBusy(true);
    setError("");
    try {
      onSaved(await reportMissed(schoolTimeUtc(onset), form.get("kind") as IncidentKind, note));
    } catch {
      setError("Chưa gửi được phiếu. Kiểm tra thời điểm trong 30 ngày gần nhất và quyền xử lý.");
    } finally {
      setBusy(false);
    }
  }
  return <form onSubmit={submit} className="space-y-4">
    <p className="cw-muted">Khu vực chính · Chọn giờ Việt Nam. Có thể báo khi không có đoạn phim.</p>
    <div className="grid gap-3 sm:grid-cols-2">
      <label className="cw-field">Thời điểm ước tính
        <input name="when" className="cw-input" type="datetime-local" defaultValue={schoolTimeInput()}
          min={schoolTimeInput(new Date(Date.now() - 30 * 86400000))} required />
      </label>
      <label className="cw-field">Loại sự việc
        <select name="kind" className="cw-input">{INCIDENT_KINDS.map(k => <option key={k} value={k}>{getEventKindLabel(k)}</option>)}</select>
      </label>
    </div>
    <label className="cw-field">Mô tả ngắn
      <textarea name="note" className="cw-input" required maxLength={500} rows={3} placeholder="Tránh ghi tên học sinh hoặc thông tin cá nhân." />
    </label>
    {error && <p role="alert" className="cw-error">{error}</p>}
    <button type="submit" className="cw-primary" disabled={busy}>{busy ? "Đang gửi…" : "Gửi báo cáo bỏ sót"}</button>
  </form>;
}

export default function EventsHistoryPage() {
  const user = useUser();
  const [filters, setFilters] = useState<EventFilters | null>(null);
  const [offset, setOffset] = useState(0);
  const [refresh, setRefresh] = useState(0);
  const [page, setPage] = useState<EventsPage | null>(null);
  const [selected, setSelected] = useState<EventRecord | null>(null);
  const [reporting, setReporting] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    const params = new URLSearchParams(location.search);
    const initial: EventFilters = {};
    if (params.get("report") === "true") initial.report = true;
    if (params.size === 0) initial.state = "open";
    const state = params.get("state") ?? "";
    if (Object.hasOwn(statuses, state)) initial.state = state as EventFilters["state"];
    const level = FILTER_LEVEL_OPTIONS.find(opt => opt.value === params.get("level"))?.value;
    if (level) initial.level = level;
    initial.kind = kinds.find(k => k === params.get("kind"));
    const origin = params.get("origin");
    if (origin === "manual" || origin === "camera") initial.origin = origin;
    for (const key of ["start", "end"] as const) {
      const day = params.get(key);
      if (day && /^\d{4}-\d\d-\d\d$/.test(day)) initial[key] = day;
    }
    setFilters(initial);
    const id = params.get("id") ?? params.get("event_id");
    if (id && /^[\w-]+$/.test(id)) {
      getEvent(id).then(item => { if (active) setSelected(item); })
        .catch(() => { if (active) setNotice("Không thể mở phiếu này. Phiếu có thể đã hết hạn hoặc quyền xem đã thay đổi."); });
    }
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (!filters) return;
    if (filters.start && filters.end && filters.start > filters.end) {
      setPage(null);
      setLoading(false);
      setError("Ngày kết thúc phải cùng ngày hoặc sau ngày bắt đầu.");
      return;
    }
    let active = true;
    let fetching = false;
    const load = async () => {
      if (fetching) return;
      fetching = true;
      try {
        const data = await getEventsPage(filters, offset);
        if (!active) return;
        if (!data.items.length && offset > 0) setOffset(Math.max(0, offset - PAGE_SIZE));
        setPage(data);
        setError("");
      } catch {
        if (active) {
          setPage(null);
          setError("Không tải được danh sách sự kiện. Hãy thử làm mới.");
        }
      } finally {
        if (active) setLoading(false);
        fetching = false;
      }
    };
    setLoading(true);
    void load();
    const timer = !offset && !selected && !reporting ? window.setInterval(load, 12000) : undefined;
    return () => { active = false; window.clearInterval(timer); };
  }, [filters, offset, refresh, selected, reporting]);

  function change(updates: EventFilters) {
    setPage(null);
    setOffset(0);
    setFilters({ ...filters, ...updates });
  }

  const summary = page?.summary;
  return <div className="cw-page">
    <header className="cw-header">
      <div>
        <h1 className="cw-title">Sự kiện và lịch sử xử lý</h1>
        <p className="cw-muted">Khu vực chính · Giờ Việt Nam · Tra cứu trong {summary?.retention_days ?? 30} ngày gần nhất</p>
      </div>
      <div className="flex flex-wrap gap-2">
        <button type="button" className="cw-button" disabled={loading} onClick={() => setRefresh(v => v + 1)}>
          <RefreshCw size={14} /> Làm mới
        </button>
        {user.role !== "board" && <button className="cw-primary" onClick={() => setReporting(true)}><Plus size={16} /> Báo bỏ sót</button>}
      </div>
    </header>
    {notice && <div role="status" className="cw-card flex items-center justify-between gap-3 p-3 text-sm">
      <span className="break-all">{notice}</span><button className="shrink-0 underline" onClick={() => setNotice("")}>Đóng</button>
    </div>}
    {filters?.report && <p className="cw-info">Đang đối chiếu báo cáo của ban giám hiệu. Danh sách loại trừ video mẫu và sự cố thiết bị.</p>}
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 xl:grid-cols-7">
      {([
        ["open", page?.open_count], ["closed", page?.closed_count], ["uncertain", summary?.uncertain],
        ["confirmed_entry", summary?.confirmed_entry],
        ["confirmed_violence", summary?.confirmed_violence], ["playful", summary?.playful], ["false_positive", summary?.false_positive],
      ] as const).map(([state, count]) =>
        <button key={state} onClick={() => change({ state })} aria-pressed={filters?.state === state}
          className={`cw-card p-3 text-left hover:shadow-sm ${state === filters?.state ? "border-cream-ink dark:border-graphite-ink" : ""}`}>
          <span className="cw-muted">{statuses[state]}</span><strong className="block text-xl tabular-nums">{count ?? "—"}</strong>
        </button>)}
    </div>
    <div className="cw-card grid grid-cols-2 items-end gap-3 p-3 sm:grid-cols-3 xl:grid-cols-7">
      <label className="cw-field">Từ ngày<input className="cw-input" type="date" value={filters?.start ?? ""} onChange={e => change({ start: e.target.value })} /></label>
      <label className="cw-field">Đến ngày<input className="cw-input" type="date" value={filters?.end ?? ""} onChange={e => change({ end: e.target.value })} /></label>
      <label className="cw-field">Mức cảnh báo
        <select className="cw-input" value={filters?.level ?? ""} onChange={e => change({ level: e.target.value as EventFilters["level"] })}>
          {FILTER_LEVEL_OPTIONS.map(opt => <option key={opt.value} value={opt.value}>{opt.label}</option>)}
        </select>
      </label>
      <label className="cw-field">Loại sự việc
        <select className="cw-input" value={filters?.kind ?? ""} onChange={e => change({ kind: e.target.value as EventFilters["kind"] })}>
          <option value="">Tất cả</option>{kinds.map(k => <option key={k} value={k}>{getEventKindLabel(k)}</option>)}
        </select>
      </label>
      <label className="cw-field">Nguồn
        <select className="cw-input" value={filters?.origin ?? ""} onChange={e => change({ origin: e.target.value as EventFilters["origin"] })}>
          <option value="">Tất cả</option><option value="camera">Camera</option><option value="manual">Giáo viên báo</option>
        </select>
      </label>
      <label className="cw-field">Trạng thái
        <select className="cw-input" value={filters?.state ?? ""} onChange={e => change({ state: e.target.value as EventFilters["state"] })}>
          <option value="">Tất cả</option>{Object.entries(statuses).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
        </select>
      </label>
      <button className="cw-button" onClick={() => { setOffset(0); setFilters({}); setPage(null); }}>Xóa bộ lọc</button>
    </div>
    {error && <p role="alert" className="cw-error">{error}</p>}
    {!page && loading && <p role="status">Đang tải sự kiện…</p>}
    {page && <>
      <div className="cw-card overflow-x-auto" aria-busy={loading}>
        {!page.total ? <p className="cw-muted py-12 text-center">Không có sự kiện khớp với bộ lọc.</p> :
          <table className="cw-table">
            <thead className="hidden md:table-header-group"><tr>
              <th>Thời điểm và nguồn</th><th>Mức độ</th><th>Tình huống</th><th>Xử lý</th><th>Người phụ trách</th><th>Chi tiết</th>
            </tr></thead>
            <tbody>{page.items.map(item => {
              const pres = getAlertPresentation(item.level);
              return <tr key={item.event_id} className="grid grid-cols-2 items-center md:table-row">
                <td><time className="text-xs">{formatVietnamTime(item.timestamps.onset_utc)}</time><p className="cw-muted">{eventSource(item)}</p></td>
                <td>{item.origin === "manual" ? "—" : <span className={`cw-badge ${pres.badgeClass}`}>{pres.label}</span>}</td>
                <td>{getEventKindLabel(item.event_kind)}
                  {item.zone && <p className="cw-muted">{item.zone.name}</p>}
                  {item.review.escalated && <p className="cw-muted">Đã xếp hàng dự phòng</p>}</td>
                <td><span className={`cw-badge ${getReviewBadgeClass(item.review.review_state)}`}>{reviewLabel(item)}</span>
                  {item.review.overdue && <p className="mt-1 text-xs font-semibold text-rose-800 dark:text-rose-300">Quá hạn</p>}
                </td>
                <td className="break-words">{item.review.reviewed_by ?? item.review.ack_by ?? "Chưa nhận"}</td>
                <td><button className="cw-button" onClick={() => setSelected(item)}>{isOpen(item) && user.role !== "board" ? "Xử lý" : "Xem phiếu"}</button></td>
              </tr>;
            })}</tbody>
          </table>}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-3 text-sm">
        <p>{page.total ? `${offset + 1}–${offset + page.items.length} trong ${page.total} sự kiện` : "0 sự kiện"}</p>
        <div className="flex gap-2">
          <button className="cw-button" disabled={!offset || loading} onClick={() => setOffset(offset - PAGE_SIZE)}>Trang trước</button>
          <button className="cw-button" disabled={offset + PAGE_SIZE >= page.total || loading} onClick={() => setOffset(offset + PAGE_SIZE)}>Trang sau</button>
        </div>
      </div>
    </>}
    {reporting && <Dialog title="Báo sự việc bị bỏ sót" onClose={() => setReporting(false)}>
      <MissedForm onSaved={item => {
        setReporting(false);
        setNotice(`Đã ghi nhận phiếu ${item.event_id}. Xem kết quả đối chiếu trong nhóm Giáo viên báo.`);
        setSelected(item);
      }} />
    </Dialog>}
    {selected && <Dialog title="Chi tiết sự kiện" onClose={() => setSelected(null)}>
      <EventPanel key={selected.event_id} initial={selected} full onSaved={updated => {
        setNotice(`Đã lưu phản hồi · ${reviewLabel(updated)}`);
        setSelected(isOpen(updated) ? updated : null);
      }} />
    </Dialog>}
  </div>;
}
