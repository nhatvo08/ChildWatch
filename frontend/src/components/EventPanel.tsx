"use client";

import { useEffect, useRef, useState } from "react";
import { Check, Clock, PencilLine } from "lucide-react";
import { isSafeMediaPath, submitEventReview } from "@/lib/api";
import {
  eventSource, formatVietnamTime, getAlertPresentation, getEventKindLabel,
  getReviewBadgeClass, INCIDENT_KINDS, isOpen, reviewLabel,
} from "@/lib/labels";
import { getEvent, getHistory } from "@/lib/operations";
import type { EventHistoryEntry, EventRecord, EventReviewRequest, IncidentKind } from "@/lib/types";
import { useUser } from "./Session";

function seconds(value: number) {
  return value.toLocaleString("vi-VN", { maximumFractionDigits: 2 });
}

function Evidence({ item }: { item: EventRecord }) {
  const { privacy } = item;
  const images = privacy.keyframes.filter(isSafeMediaPath);
  const [broken, setBroken] = useState<string[]>([]);
  const url = privacy.clip_url;
  const playable = privacy.clip_state === "ready" || privacy.clip_state === "partial";
  const duration = privacy.clip_duration_sec;
  const player = useRef<HTMLVideoElement>(null);
  const before = privacy.clip_before_sec;
  const after = privacy.clip_after_sec;
  const violence = privacy.clip_policy === "violence_8_7";
  const marker = violence && before != null && duration && duration > 0 ? before / duration : null;
  function seek(time: number) {
    const video = player.current;
    if (!video) return;
    video.currentTime = time;
    void video.play().catch(() => { /* Người trực có thể dùng nút phát của trình duyệt. */ });
  }
  if (!privacy.protected_media) return <p className="cw-warning">
    {item.origin === "manual" ? "Không có clip" : "Hình ảnh tạm ẩn"}
  </p>;
  return <div className="space-y-2">
    {images.length > 0 && <>
      <p className="cw-muted">{images.length} ảnh đã che mặt</p>
      <div className="grid grid-cols-3 gap-2">
        {images.map((src, i) => broken.includes(src) ?
          <span key={src} className="cw-muted">Hình ảnh tạm ẩn</span> :
          <img key={src} src={src} alt={`Ảnh sự kiện ${i + 1}`} onError={() => setBroken(prev => [...prev, src])}
            className="aspect-video w-full rounded-lg bg-stone-900 object-contain" />)}
      </div>
    </>}
    {playable && isSafeMediaPath(url) && !broken.includes(url) ? <>
      <p className="cw-muted">
        Đoạn phim đã che mặt{duration != null && ` · ${seconds(duration)}${violence && privacy.clip_state === "partial" ? "/15" : ""} giây`}
        {privacy.clip_state === "partial" && <strong className="ml-2 text-amber-800 dark:text-amber-300">Thiếu đoạn</strong>}
      </p>
      <video key={url} ref={player} controls playsInline muted preload="metadata" src={url} controlsList="nodownload"
        onError={() => setBroken(prev => [...prev, url])}
        className="aspect-video max-h-72 w-full rounded-lg bg-stone-900" />
      {violence && <div className="space-y-2 py-1 text-xs">
        {marker != null && before != null && after != null && <>
          <div className="relative h-1.5 rounded bg-stone-200 dark:bg-stone-600" aria-hidden="true">
            <span className="absolute inset-y-0 left-0 rounded bg-amber-500" style={{ width: Math.min(100, marker * 100) + "%" }} />
            <span className="absolute -inset-y-1 w-0.5 bg-rose-700 dark:bg-rose-300" style={{ left: Math.min(100, marker * 100) + "%" }} />
          </div>
          <div className="flex justify-between gap-2 tabular-nums">
            <span>{seconds(before)} giây trước</span><span>{seconds(after)} giây sau</span>
          </div>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="cw-button" onClick={() => seek(0)}>Xem từ đầu</button>
            <button type="button" className="cw-button" onClick={() => seek(before)}>Mốc máy phát hiện · Giây {seconds(before)}</button>
          </div>
        </>}
        {privacy.clip_start_utc && privacy.clip_end_utc && <p className="cw-muted">
          {formatVietnamTime(privacy.clip_start_utc)} – {formatVietnamTime(privacy.clip_end_utc)}
        </p>}
        {privacy.clip_gaps_sec?.map(([start, end], i) => <p key={i} className="cw-warning">
          Mất hình từ {seconds(start)} đến {seconds(end)} giây so với mốc phát hiện.
        </p>)}
      </div>}
    </> : <p className="cw-muted rounded-lg bg-cream-canvas p-3 text-center dark:bg-graphite-canvas">
      {privacy.clip_state === "building_async" ? "Đang hoàn tất đoạn phim…" :
        item.origin === "manual" ? "Không có clip" : "Chưa thể xem đoạn phim này."}
    </p>}
    {privacy.clip_reason && <p className="cw-muted">{privacy.clip_reason}</p>}
  </div>;
}

function Timeline({ item }: { item: EventRecord }) {
  const [entries, setEntries] = useState<EventHistoryEntry[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    let active = true;
    setFailed(false);
    getHistory(item.event_id).then(rows => {
      if (active) setEntries([...rows].sort((a, b) => Date.parse(a.at_utc) - Date.parse(b.at_utc)));
    }).catch(() => { if (active) setFailed(true); });
    return () => { active = false; };
  }, [item.event_id, item.review.review_state, item.review.reviewed_at_utc, item.review.escalated,
    item.zone?.count, item.zone?.exited_utc, revision]);

  return <details className="cw-card p-3 text-sm">
    <summary className="cursor-pointer font-medium">Diễn biến sự việc</summary>
    <ol className="mt-3 space-y-2 border-l border-cream-border pl-3 text-xs dark:border-graphite-border">
      <li>{formatVietnamTime(item.timestamps.onset_utc)} · {item.zone?.unknown_entry ? "Lần đầu thấy người trong vùng" : "Thời điểm xảy ra"}</li>
      {item.origin === "camera" && item.timestamps.sent_utc && !item.shadow_mode && !item.is_demo &&
        <li>{formatVietnamTime(item.timestamps.sent_utc)} · Ghi nhận cảnh báo</li>}
      {entries?.map((row, i) =>
        <li key={i} className="break-words">
          {formatVietnamTime(row.at_utc)} · {row.actor === "system" ? "Hệ thống" : row.actor} · {historyLabel(row.action)}
          {row.detail && <p className="cw-muted">{historyLabel(row.detail)}</p>}
        </li>)}
      {failed ? <li role="alert">Chưa tải được lịch sử. <button className="underline" onClick={() => setRevision(v => v + 1)}>Thử lại</button></li> :
        !entries ? <li>Đang tải…</li> : !entries.length ? <li>Chưa ghi nhận thao tác khác.</li> : null}
    </ol>
  </details>;
}

function historyLabel(value: string) {
  const names: Record<string, string> = {
    pending: "Chờ nhận", delivered: "Máy chủ đã tiếp nhận", fallback: "Chuyển kênh", reminder: "Nhắc nhận", retry: "Chưa giao được", camera: "Camera", manual: "Giáo viên báo",
    created: "Tạo phiếu", missed: "Giáo viên báo bỏ sót", acknowledged: "Đã nhận", uncertain: "Chờ duyệt độc lập",
    confirmed_violence: "Xác nhận sự cố", playful: "Đùa giỡn", false_positive: "Báo nhầm",
    confirmed_entry: "Xác nhận có người vào", restricted_entry: "Vào vùng cấm",
    zone_count: "Số người trong vùng", zone_exit: "Vùng đã trống", zone_link: "Liên kết phiếu",
    review: "Xác minh", escalated: "Xếp hàng dự phòng", overdue: "Quá hạn", clip: "Mở đoạn phim",
    keyframe: "Mở ảnh", fight: "Xô xát", fall: "Té ngã", bullying_corner: "Dồn góc", tamper: "Sự cố thiết bị",
  };
  return value.replace(/\b[a-z]+(?:_[a-z]+)*\b/gi, text => Object.hasOwn(names, text) ? names[text] : text);
}

export function EventPanel({ initial, onSaved, full = false }: {
  initial: EventRecord;
  onSaved: (updated: EventRecord) => void;
  full?: boolean;
}) {
  const user = useUser();
  const [item, setItem] = useState(initial);
  const [error, setError] = useState("");
  const [stale, setStale] = useState(false);
  const [busy, setBusy] = useState(false);
  const [editing, setEditing] = useState(false);
  const [related, setRelated] = useState(false);
  const [note, setNote] = useState(initial.review.note ?? "");
  const [dirty, setDirty] = useState(false);
  const [kind, setKind] = useState<IncidentKind>(initial.review.verified_kind ??
    INCIDENT_KINDS.find(k => k === initial.event_kind) ?? "fight");
  const serial = useRef(0);
  const { review } = item;
  const open = isOpen(item);
  const technical = item.event_kind === "tamper";
  const restricted = item.event_kind === "restricted_entry";
  const pres = getAlertPresentation(item.level);
  const canReview = user.role !== "board" && user.camera_access && review.related_by !== user.username;
  const canEdit = canReview && !technical && user.role === "admin" && review.reviewed_by !== user.username;
  const sent = Date.parse(item.timestamps.sent_utc);
  const ack = review.ack_at_utc ? Date.parse(review.ack_at_utc) : NaN;
  const response = Math.round((ack - sent) / 1000);

  useEffect(() => {
    if (busy) return;
    async function refresh() {
      const request = ++serial.current;
      try {
        const fresh = await getEvent(initial.event_id);
        if (serial.current !== request) return;
        setStale(false);
        setItem(fresh);
        if (!editing && !dirty) setNote(fresh.review.note ?? "");
      } catch {
        if (serial.current === request) setStale(true);
      }
    }
    const period = item.privacy.clip_state === "building_async" || (restricted && !item.zone?.exited_utc) ? 2000 : 10000;
    const timer = window.setInterval(refresh, period);
    window.addEventListener("focus", refresh);
    return () => {
      serial.current++;
      clearInterval(timer);
      window.removeEventListener("focus", refresh);
    };
  }, [busy, dirty, editing, initial.event_id, item.privacy.clip_state, restricted, item.zone?.exited_utc]);

  async function save(state: EventReviewRequest["review_state"]) {
    if (busy || !canReview || stale) return;
    if (editing && !note.trim()) return setError("Ghi lý do trước khi sửa kết luận.");
    if (editing && !window.confirm("Lưu thay đổi kết luận và ghi lại lý do này?")) return;
    serial.current++;
    setBusy(true);
    setError("");
    try {
      const updated = await submitEventReview(item.event_id, {
        review_state: state,
        note: note.trim(),
        ...(state === "confirmed_violence" ? { verified_kind: kind } : {}),
        ...(related ? { related: true } : {}),
      });
      setItem(updated);
      setNote(updated.review.note ?? "");
      setEditing(false);
      setRelated(false);
      setDirty(false);
      window.dispatchEvent(new Event("childwatch-reviewed"));
      onSaved(updated);
    } catch {
      setError("Chưa lưu được phản hồi. Kiểm tra người phụ trách, quyền duyệt và ghi chú rồi thử lại.");
    } finally {
      setBusy(false);
    }
  }

  if (stale) return <p role="alert" className="cw-warning">Phiếu tạm ẩn. Đang kiểm tra lại kết nối và quyền truy cập…</p>;

  return <section className="space-y-3 text-sm">
    <div className="flex flex-wrap items-center gap-2">
      {item.origin === "camera" && <span className={`cw-badge ${pres.badgeClass}`}>{pres.label}</span>}
      <span className={`cw-badge ${getReviewBadgeClass(review.review_state)}`}>{reviewLabel(item)}</span>
      {review.overdue && <strong className="text-xs text-rose-800 dark:text-rose-200">Quá hạn</strong>}
      {review.escalated && <span className="cw-muted">Đã xếp hàng dự phòng</span>}
    </div>
    <div className="space-y-1">
      <p className="font-semibold">{getEventKindLabel(item.event_kind)} · {eventSource(item)}</p>
      <p className="cw-muted">{formatVietnamTime(item.timestamps.onset_utc)} · {item.zone?.name || "Khu vực chính"}</p>
      {item.zone && <>
        <p className="break-words">{item.camera_id} · {item.zone.exited_utc ?
          "Vùng đã trống lúc " + formatVietnamTime(item.zone.exited_utc) :
          "Ghi nhận gần nhất " + item.zone.count + " người trong vùng"}</p>
        {item.zone.unknown_entry && <p className="cw-muted">Đã có người trong vùng khi bắt đầu quan sát. Chưa biết giờ vào.</p>}
      </>}
      {item.linked_ids?.map(id => <a key={id} href={`/events/?id=${encodeURIComponent(id)}`}
        className="block break-all text-xs underline">Phiếu liên quan · {id}</a>)}
      {full && <p className="cw-muted break-all">Mã phiếu {item.event_id}</p>}
      {review.ack_by && <p className="cw-muted">Người nhận · {review.ack_by}
        {review.ack_at_utc && ` · ${formatVietnamTime(review.ack_at_utc)}`}
        {Number.isFinite(response) && response >= 0 && item.origin === "camera" && ` · Sau ${response} giây`}</p>}
      {review.reviewed_by && <p className="cw-muted">Người duyệt · {review.reviewed_by}
        {review.reviewed_at_utc && ` · ${formatVietnamTime(review.reviewed_at_utc)}`}</p>}
      {review.note && <p className="break-words">{review.note}</p>}
      {review.related_by && <p className="cw-muted">Đã khai báo liên quan · {review.related_by}</p>}
    </div>
    {canReview && review.review_state === "pending" && !related &&
      <button type="button" className="cw-primary w-full" disabled={busy} onClick={() => save("acknowledged")}>
        <Check size={16} /> {technical ? "Đã nhận sự cố thiết bị" : "Đã nhận"}
      </button>}
    <Evidence item={item} />
    {item.learning_hint && <p className="cw-muted">{item.learning_hint}</p>}
    {error && <p role="alert" className="cw-error">{error}</p>}
    {canEdit && !open && full && !editing &&
      <button type="button" className="cw-button" onClick={() => { setNote(""); setEditing(true); }}>
        <PencilLine size={14} /> Sửa kết luận
      </button>}
    {canReview && (open || editing) && <fieldset disabled={busy} className="min-w-0 space-y-3">
      <label className="cw-field">{editing ? "Lý do sửa kết luận" : "Ghi chú của người trực"}
        <textarea rows={2} maxLength={500} className="cw-input resize-y" value={note}
          onChange={e => { setDirty(true); setNote(e.target.value); }}
          placeholder="Tránh ghi tên học sinh hoặc thông tin cá nhân." />
      </label>
      {!technical && <>
        {open && <label className="flex items-center gap-2 text-xs">
          <input type="checkbox" checked={related} onChange={e => setRelated(e.target.checked)} />
          Tôi có liên quan đến sự việc
        </label>}
        {!related && restricted && <button className="cw-primary w-full" onClick={() => save("confirmed_entry")}>
          Đúng là có người vào
        </button>}
        {!related && !restricted && <>
          <label className="cw-field">Loại sự cố thực tế nếu xác nhận
            <select className="cw-input" value={kind} onChange={e => setKind(e.target.value as IncidentKind)}>
              {INCIDENT_KINDS.map(k => <option key={k} value={k}>{getEventKindLabel(k)}</option>)}
            </select>
          </label>
          <button className="cw-primary w-full" onClick={() => save("confirmed_violence")}>
            {kind === "fall" ? "Xác nhận té ngã" : "Xác nhận sự cố"}
          </button>
        </>}
      </>}
      <div className="flex flex-wrap gap-2">
        {!related && !technical && <>
          <button className="cw-button grow" onClick={() => save("false_positive")}>Báo nhầm</button>
          {!restricted && <button className="cw-button grow" onClick={() => save("playful")}>Đùa giỡn</button>}
        </>}
        {!technical && <button className="cw-button grow" onClick={() => save("uncertain")}>
          <Clock size={14} />{related ? "Chuyển duyệt độc lập" : "Chưa chắc"}
        </button>}
        {editing && <button className="cw-button" onClick={() => { setEditing(false); setDirty(false); setNote(review.note ?? ""); setError(""); }}>Hủy sửa</button>}
      </div>
    </fieldset>}
    {full && <Timeline item={item} />}
  </section>;
}
