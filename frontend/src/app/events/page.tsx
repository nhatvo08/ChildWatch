"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { RefreshCw, X } from "lucide-react";
import {
  fetchEvents,
  fetchEventsSummary,
  getLiveWsUrl,
  isSafeMediaPath,
  submitEventReview,
} from "@/lib/api";
import {
  FILTER_LEVEL_OPTIONS,
  formatVietnamTime,
  getAlertPresentation,
  getConfirmButtonLabel,
  getEventKindLabel,
  getReviewBadgeClass,
  getReviewStateLabel,
} from "@/lib/labels";
import type {
  AlertLevel,
  EventRecord,
  EventReviewSummary,
  LiveTelemetryFrame,
  ReviewState,
} from "@/lib/types";

type ActiveTab = "pending" | "history";
type HistoryFilter = "all" | "confirmed_violence" | "playful" | "false_positive";

function computeFallbackSummary(list: EventRecord[]): EventReviewSummary {
  const counts: EventReviewSummary = {
    total: list.length,
    pending: 0,
    confirmed_violence: 0,
    playful: 0,
    false_positive: 0,
    acknowledged: 0,
    feedback_file_exists: false,
    retention_days: 30,
  };
  for (const ev of list) {
    const st = ev.review.review_state;
    if (st === "pending") counts.pending += 1;
    else if (st === "confirmed_violence") counts.confirmed_violence += 1;
    else if (st === "playful") counts.playful += 1;
    else if (st === "false_positive") counts.false_positive += 1;
    else if (st === "acknowledged") counts.acknowledged += 1;
  }
  return counts;
}

export default function EventsHistoryPage() {
  const [events, setEvents] = useState<EventRecord[]>([]);
  const [summary, setSummary] = useState<EventReviewSummary | null>(null);
  const [activeTab, setActiveTab] = useState<ActiveTab>("pending");
  const [historyFilter, setHistoryFilter] = useState<HistoryFilter>("all");
  const [filterLevel, setFilterLevel] = useState<"" | AlertLevel>("");
  const [loading, setLoading] = useState(true);
  const [activeEvent, setActiveEvent] = useState<EventRecord | null>(null);
  const [note, setNote] = useState("");
  const [saving, setSaving] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  const loadEvents = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const list = await fetchEvents(filterLevel, 200);
      setEvents(list);
      try {
        const sum = await fetchEventsSummary();
        setSummary(sum);
      } catch {
        setSummary(computeFallbackSummary(list));
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Không thể tải danh sách sự kiện.");
    } finally {
      setLoading(false);
    }
  }, [filterLevel]);

  useEffect(() => {
    void loadEvents();
  }, [loadEvents]);

  // Real-time synchronization with Live Monitor via WebSocket
  useEffect(() => {
    let active = true;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
    let ws: WebSocket | null = null;

    const connect = () => {
      if (!active) return;
      try {
        ws = new WebSocket(getLiveWsUrl());
        ws.onmessage = (ev) => {
          if (!active) return;
          try {
            const frame = JSON.parse(String(ev.data)) as LiveTelemetryFrame;
            const incoming = frame.latest_event;
            if (!incoming) return;
            if (filterLevel && incoming.level !== filterLevel) return;
            setEvents((prev) => {
              const exists = prev.some((item) => item.event_id === incoming.event_id);
              const next = exists
                ? prev.map((item) => (item.event_id === incoming.event_id ? incoming : item))
                : [incoming, ...prev].slice(0, 200);
              setSummary(computeFallbackSummary(next));
              return next;
            });
            setActiveEvent((cur) =>
              cur && cur.event_id === incoming.event_id ? incoming : cur
            );
          } catch {
            // ignore malformed frame
          }
        };
        ws.onclose = () => {
          if (!active) return;
          reconnectTimer = setTimeout(connect, 3000);
        };
        ws.onerror = () => {
          ws?.close();
        };
      } catch {
        // ignore
      }
    };

    connect();
    return () => {
      active = false;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      ws?.close();
    };
  }, [filterLevel]);

  useEffect(() => {
    if (!activeEvent) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !saving) setActiveEvent(null);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeEvent, saving]);

  const pendingEvents = useMemo(
    () => events.filter((ev) => ev.review.review_state === "pending"),
    [events]
  );

  const reviewedEvents = useMemo(() => {
    const done = events.filter((ev) => ev.review.review_state !== "pending");
    if (historyFilter === "all") return done;
    return done.filter((ev) => ev.review.review_state === historyFilter);
  }, [events, historyFilter]);

  const allReviewedCount = useMemo(
    () => events.filter((ev) => ev.review.review_state !== "pending").length,
    [events]
  );

  const visibleRows = activeTab === "pending" ? pendingEvents : reviewedEvents;

  const handleOpenModal = (ev: EventRecord) => {
    setActiveEvent(ev);
    setNote(ev.review.note ?? "");
    setErrorMsg(null);
  };

  const handleVerify = async (
    reviewState: "confirmed_violence" | "playful" | "false_positive"
  ) => {
    if (!activeEvent) return;
    setSaving(true);
    setErrorMsg(null);
    try {
      const updated = await submitEventReview(activeEvent.event_id, {
        review_state: reviewState,
        note: note.trim(),
      });
      setEvents((prev) => {
        const next = prev.map((item) => (item.event_id === updated.event_id ? updated : item));
        setSummary(computeFallbackSummary(next));
        return next;
      });
      setActiveEvent(null);
      const label = getReviewStateLabel(updated.review.review_state, updated.event_kind);
      setSuccessMsg(
        `Đã lưu "${label}" và chuyển sự kiện sang mục Lịch sử sự kiện đã xác nhận.`
      );
      try {
        const sum = await fetchEventsSummary();
        setSummary(sum);
      } catch {
        // fallback summary already updated above
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Không thể cập nhật trạng thái xác minh.");
    } finally {
      setSaving(false);
    }
  };

  const selectSummaryFilter = (target: "pending" | ReviewState) => {
    if (target === "pending") {
      setActiveTab("pending");
      return;
    }
    setActiveTab("history");
    if (
      target === "confirmed_violence" ||
      target === "playful" ||
      target === "false_positive"
    ) {
      setHistoryFilter(target);
    } else {
      setHistoryFilter("all");
    }
  };

  return (
    <div className="max-w-[1360px] mx-auto px-6 py-6 space-y-6">
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-cream-border dark:border-graphite-border pb-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Thông báo & Lịch sử Sự kiện</h1>
          <p className="text-sm text-cream-muted dark:text-graphite-muted mt-0.5">
            Tách riêng thông báo chờ xác minh và lịch sử sự kiện đã xác nhận; tự động xóa sau 30 ngày.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <select
            value={filterLevel}
            onChange={(e) => setFilterLevel(e.target.value as "" | AlertLevel)}
            className="h-9 rounded-lg border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface px-3 text-sm"
          >
            {FILTER_LEVEL_OPTIONS.map((opt) => (
              <option key={opt.label} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => void loadEvents()}
            className="h-9 px-3 rounded-lg border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface text-sm inline-flex items-center gap-1.5"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>Làm mới</span>
          </button>
        </div>
      </header>

      {successMsg && (
        <div className="rounded-lg border border-emerald-700/30 bg-emerald-50 dark:bg-emerald-950/35 px-4 py-2.5 text-sm text-emerald-900 dark:text-emerald-200 flex flex-wrap items-center justify-between gap-3">
          <span>{successMsg}</span>
          <div className="flex items-center gap-3">
            {activeTab === "pending" && (
              <button
                type="button"
                onClick={() => {
                  setActiveTab("history");
                  setHistoryFilter("all");
                }}
                className="text-xs font-medium underline"
              >
                Xem lịch sử đã xác nhận
              </button>
            )}
            <button
              type="button"
              onClick={() => setSuccessMsg(null)}
              className="text-xs opacity-80"
            >
              Đóng
            </button>
          </div>
        </div>
      )}

      {summary && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
          <button
            type="button"
            onClick={() => selectSummaryFilter("pending")}
            className={`text-left rounded-lg border px-3.5 py-2.5 transition-colors ${
              activeTab === "pending"
                ? "border-cream-ink dark:border-graphite-ink bg-cream-surface dark:bg-graphite-surface"
                : "border-cream-border dark:border-graphite-border bg-cream-surface/70 dark:bg-graphite-surface/70 hover:bg-cream-surface dark:hover:bg-graphite-surface"
            }`}
          >
            <span className="text-cream-muted dark:text-graphite-muted">Chờ xác minh</span>
            <p className="text-base font-semibold mt-0.5">{summary.pending}</p>
          </button>
          <button
            type="button"
            onClick={() => selectSummaryFilter("confirmed_violence")}
            className={`text-left rounded-lg border px-3.5 py-2.5 transition-colors ${
              activeTab === "history" && historyFilter === "confirmed_violence"
                ? "border-rose-700/60 bg-cream-surface dark:bg-graphite-surface"
                : "border-cream-border dark:border-graphite-border bg-cream-surface/70 dark:bg-graphite-surface/70 hover:bg-cream-surface dark:hover:bg-graphite-surface"
            }`}
          >
            <span className="text-cream-muted dark:text-graphite-muted">Đã xác nhận sự cố</span>
            <p className="text-base font-semibold mt-0.5">{summary.confirmed_violence}</p>
          </button>
          <button
            type="button"
            onClick={() => selectSummaryFilter("playful")}
            className={`text-left rounded-lg border px-3.5 py-2.5 transition-colors ${
              activeTab === "history" && historyFilter === "playful"
                ? "border-sky-700/60 bg-cream-surface dark:bg-graphite-surface"
                : "border-cream-border dark:border-graphite-border bg-cream-surface/70 dark:bg-graphite-surface/70 hover:bg-cream-surface dark:hover:bg-graphite-surface"
            }`}
          >
            <span className="text-cream-muted dark:text-graphite-muted">Đùa giỡn</span>
            <p className="text-base font-semibold mt-0.5">{summary.playful}</p>
          </button>
          <button
            type="button"
            onClick={() => selectSummaryFilter("false_positive")}
            className={`text-left rounded-lg border px-3.5 py-2.5 transition-colors ${
              activeTab === "history" && historyFilter === "false_positive"
                ? "border-stone-600/60 bg-cream-surface dark:bg-graphite-surface"
                : "border-cream-border dark:border-graphite-border bg-cream-surface/70 dark:bg-graphite-surface/70 hover:bg-cream-surface dark:hover:bg-graphite-surface"
            }`}
          >
            <span className="text-cream-muted dark:text-graphite-muted">Báo nhầm</span>
            <p className="text-base font-semibold mt-0.5">{summary.false_positive}</p>
          </button>
        </div>
      )}

      {/* Thanh chuyển 2 mục: Thông báo chờ xác minh vs Lịch sử sự kiện đã xác nhận */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex p-1 rounded-xl border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface">
          <button
            type="button"
            onClick={() => setActiveTab("pending")}
            className={`px-4 py-2 rounded-lg text-sm font-medium transition-colors ${
              activeTab === "pending"
                ? "bg-cream-ink text-cream-surface dark:bg-graphite-ink dark:text-graphite-canvas"
                : "text-cream-muted dark:text-graphite-muted hover:text-cream-ink dark:hover:text-graphite-ink"
            }`}
          >
            Thông báo chờ xác minh ({pendingEvents.length})
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("history")}
            className={`px-4 py-2 rounded-lg text-sm font-medium transition-colors ${
              activeTab === "history"
                ? "bg-cream-ink text-cream-surface dark:bg-graphite-ink dark:text-graphite-canvas"
                : "text-cream-muted dark:text-graphite-muted hover:text-cream-ink dark:hover:text-graphite-ink"
            }`}
          >
            Lịch sử sự kiện đã xác nhận ({allReviewedCount})
          </button>
        </div>

        {activeTab === "history" && (
          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            {(
              [
                { id: "all", label: "Tất cả đã xác nhận" },
                { id: "confirmed_violence", label: "Sự cố đã xác nhận" },
                { id: "playful", label: "Đùa giỡn" },
                { id: "false_positive", label: "Báo nhầm" },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setHistoryFilter(opt.id)}
                className={`px-3 py-1.5 rounded-lg border transition-colors ${
                  historyFilter === opt.id
                    ? "border-cream-ink bg-cream-ink text-cream-surface dark:border-graphite-ink dark:bg-graphite-ink dark:text-graphite-canvas"
                    : "border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface text-cream-muted dark:text-graphite-muted"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        )}
      </div>

      {errorMsg && (
        <div className="rounded-lg border border-rose-700/30 bg-rose-50 dark:bg-rose-950/40 px-4 py-2.5 text-sm text-rose-900 dark:text-rose-200">
          {errorMsg}
        </div>
      )}

      <div className="rounded-xl border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="border-b border-cream-border dark:border-graphite-border text-left text-xs text-cream-muted dark:text-graphite-muted">
            <tr>
              <th className="py-3 px-4 font-medium">Thời gian</th>
              <th className="py-3 px-4 font-medium">Mức độ</th>
              <th className="py-3 px-4 font-medium">Tình huống</th>
              <th className="py-3 px-4 font-medium">
                {activeTab === "pending" ? "Thông báo" : "Ghi chú / Thông báo"}
              </th>
              <th className="py-3 px-4 font-medium">Kết quả xác minh</th>
              <th className="py-3 px-4 font-medium text-right">Thao tác</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-cream-border dark:divide-graphite-border">
            {loading ? (
              <tr>
                <td colSpan={6} className="py-10 text-center text-cream-muted dark:text-graphite-muted">
                  Đang tải danh sách sự kiện...
                </td>
              </tr>
            ) : visibleRows.length === 0 ? (
              <tr>
                <td colSpan={6} className="py-10 text-center text-cream-muted dark:text-graphite-muted">
                  {activeTab === "pending"
                    ? "Không còn thông báo nào đang chờ xác minh."
                    : "Chưa có sự kiện nào trong mục lịch sử đã xác nhận này."}
                </td>
              </tr>
            ) : (
              visibleRows.map((ev) => {
                const pres = getAlertPresentation(ev.level);
                return (
                  <tr
                    key={ev.event_id}
                    className="hover:bg-cream-canvas/60 dark:hover:bg-graphite-canvas/60"
                  >
                    <td className="py-3 px-4 whitespace-nowrap text-xs">
                      {formatVietnamTime(ev.timestamps.onset_utc)}
                    </td>
                    <td className="py-3 px-4 whitespace-nowrap">
                      <span
                        className={`inline-flex px-2.5 py-0.5 rounded-full text-xs font-medium border ${pres.badgeClass}`}
                      >
                        {pres.label}
                      </span>
                    </td>
                    <td className="py-3 px-4 whitespace-nowrap">
                      {getEventKindLabel(ev.event_kind)}
                    </td>
                    <td className="py-3 px-4 max-w-md truncate">
                      {ev.review.note ? `${ev.review.note} — ${ev.message}` : ev.message}
                    </td>
                    <td className="py-3 px-4 whitespace-nowrap">
                      <span
                        className={`inline-flex px-2.5 py-0.5 rounded-full text-xs font-medium border ${getReviewBadgeClass(
                          ev.review.review_state
                        )}`}
                      >
                        {getReviewStateLabel(ev.review.review_state, ev.event_kind)}
                      </span>
                    </td>
                    <td className="py-3 px-4 text-right whitespace-nowrap">
                      <button
                        type="button"
                        onClick={() => handleOpenModal(ev)}
                        className="px-3 py-1.5 rounded-md border border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas text-xs font-medium"
                      >
                        {activeTab === "pending" ? "Xem & Xác minh" : "Xem lại"}
                      </button>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {activeEvent && (
        <div
          className="fixed inset-0 z-50 bg-black/55 flex items-center justify-center p-4"
          role="dialog"
          aria-modal="true"
          onClick={(e) => {
            if (e.target === e.currentTarget && !saving) setActiveEvent(null);
          }}
        >
          <div className="w-full max-w-3xl rounded-xl border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface p-5 space-y-4 max-h-[92vh] overflow-y-auto">
            <div className="flex items-start justify-between gap-4 border-b border-cream-border dark:border-graphite-border pb-3">
              <div>
                <h2 className="text-base font-semibold">
                  {activeEvent.review.review_state === "pending"
                    ? "Chi tiết Sự kiện cần xác minh"
                    : "Chi tiết Sự kiện đã xác nhận"}
                </h2>
                <p className="text-xs text-cream-muted dark:text-graphite-muted mt-0.5">
                  {formatVietnamTime(activeEvent.timestamps.onset_utc)} ·{" "}
                  {getEventKindLabel(activeEvent.event_kind)} ·{" "}
                  {getReviewStateLabel(activeEvent.review.review_state, activeEvent.event_kind)}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setActiveEvent(null)}
                className="p-1.5 rounded-lg border border-cream-border dark:border-graphite-border"
                aria-label="Đóng cửa sổ"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {activeEvent.review.review_state !== "pending" && (
              <div className="rounded-lg border border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas px-3.5 py-2 text-xs flex flex-wrap items-center justify-between gap-2">
                <span className="text-cream-muted dark:text-graphite-muted">
                  Kết quả đã xác nhận trước đó:
                </span>
                <span
                  className={`inline-flex px-2.5 py-0.5 rounded-full font-medium border ${getReviewBadgeClass(
                    activeEvent.review.review_state
                  )}`}
                >
                  {getReviewStateLabel(activeEvent.review.review_state, activeEvent.event_kind)}
                </span>
              </div>
            )}

            <p className="text-sm">{activeEvent.message}</p>

            <div className="space-y-1.5">
              <p className="text-xs font-medium text-cream-muted dark:text-graphite-muted">
                3 ảnh chụp mờ khuôn mặt
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                {activeEvent.privacy.keyframes.filter(isSafeMediaPath).map((url, idx) => (
                  <img
                    key={url}
                    src={url}
                    alt={`Ảnh chụp sự kiện ${idx + 1}`}
                    className="w-full aspect-video object-cover rounded-lg border border-cream-border dark:border-graphite-border bg-stone-900"
                  />
                ))}
              </div>
            </div>

            <div className="space-y-1.5">
              <p className="text-xs font-medium text-cream-muted dark:text-graphite-muted">
                Đoạn phim ngắn đã làm mờ khuôn mặt
              </p>
              {activeEvent.privacy.clip_state === "ready" &&
              isSafeMediaPath(activeEvent.privacy.clip_url) ? (
                <video
                  key={activeEvent.privacy.clip_url}
                  controls
                  playsInline
                  preload="metadata"
                  src={activeEvent.privacy.clip_url}
                  className="w-full max-h-72 rounded-lg border border-cream-border dark:border-graphite-border bg-stone-900"
                />
              ) : (
                <div className="rounded-lg border border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas py-6 text-center text-xs text-cream-muted dark:text-graphite-muted">
                  {activeEvent.privacy.clip_state === "building_async"
                    ? "Đang hoàn thiện đoạn phim ngắn, vui lòng thử lại sau vài giây."
                    : "Chưa có đoạn phim khả dụng."}
                </div>
              )}
            </div>

            <div className="space-y-1.5">
              <label className="block text-xs font-medium text-cream-muted dark:text-graphite-muted">
                Ghi chú của giáo viên / giám thị (tùy chọn)
              </label>
              <input
                type="text"
                value={note}
                onChange={(e) => setNote(e.target.value)}
                maxLength={500}
                placeholder="Nhập ghi chú ngắn nếu cần..."
                className="w-full h-9 rounded-lg border border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas px-3 text-sm"
              />
            </div>

            <div className="flex flex-wrap items-center justify-end gap-2 pt-2 border-t border-cream-border dark:border-graphite-border">
              <button
                type="button"
                disabled={saving}
                onClick={() => void handleVerify("false_positive")}
                className={`px-4 py-2 rounded-lg border text-xs font-medium disabled:opacity-50 ${
                  activeEvent.review.review_state === "false_positive"
                    ? "border-cream-ink bg-cream-ink text-cream-surface dark:border-graphite-ink dark:bg-graphite-ink dark:text-graphite-canvas"
                    : "border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas"
                }`}
              >
                Báo nhầm
              </button>
              <button
                type="button"
                disabled={saving}
                onClick={() => void handleVerify("playful")}
                className={`px-4 py-2 rounded-lg border text-xs font-medium disabled:opacity-50 ${
                  activeEvent.review.review_state === "playful"
                    ? "border-sky-700 bg-sky-700 text-white dark:border-sky-400 dark:bg-sky-500/40 dark:text-sky-100"
                    : "border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas"
                }`}
              >
                Đùa giỡn
              </button>
              <button
                type="button"
                disabled={saving}
                onClick={() => void handleVerify("confirmed_violence")}
                className={`px-4 py-2 rounded-lg border text-xs font-medium disabled:opacity-50 ${
                  activeEvent.review.review_state === "confirmed_violence"
                    ? "border-rose-700 bg-rose-700 text-white dark:border-rose-400 dark:bg-rose-500/40 dark:text-rose-100"
                    : "border-rose-700/40 bg-rose-900/15 text-rose-900 dark:bg-rose-500/20 dark:text-rose-200"
                }`}
              >
                {getConfirmButtonLabel(activeEvent.event_kind)}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
