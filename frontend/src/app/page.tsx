"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Bell,
  BellOff,
  CheckCircle2,
  Play,
  ShieldCheck,
  Square,
  Upload,
  Video,
  Wifi,
  WifiOff,
} from "lucide-react";
import {
  isAlertsEnabledSaved,
  requestAlertPermission,
  setAlertsEnabledSaved,
  triggerDesktopOrMobileAlert,
} from "@/lib/alerts";
import {
  fetchEvents,
  fetchSamples,
  getLiveMjpegUrl,
  getLiveWsUrl,
  isSafeMediaPath,
  startStream,
  stopStream,
  submitEventReview,
  uploadSampleVideo,
} from "@/lib/api";
import {
  formatVietnamTime,
  getAlertPresentation,
  getConfirmButtonLabel,
  getEventKindLabel,
  getReviewBadgeClass,
  getReviewStateLabel,
  getSampleCategoryLabel,
  isAlertNotifiable,
  isAlertUrgent,
} from "@/lib/labels";
import type {
  EventRecord,
  LiveTelemetryFrame,
  SampleClipInfo,
  StreamSourceType,
} from "@/lib/types";

export default function LiveMonitorPage() {
  const [telemetry, setTelemetry] = useState<LiveTelemetryFrame | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [samples, setSamples] = useState<SampleClipInfo[]>([]);
  const [recentEvents, setRecentEvents] = useState<EventRecord[]>([]);
  const [selectedEvent, setSelectedEvent] = useState<EventRecord | null>(null);
  const [drawerTab, setDrawerTab] = useState<"pending" | "history">("pending");

  const [sourceType, setSourceType] = useState<StreamSourceType>("video_file");
  const [sourceUri, setSourceUri] = useState("");
  const [anonymizeFaces, setAnonymizeFaces] = useState(true);
  const [fallChannel, setFallChannel] = useState(true);
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [reviewBusy, setReviewBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [streamNonce, setStreamNonce] = useState(1);
  const [optimisticRunning, setOptimisticRunning] = useState(false);
  const [alertsEnabled, setAlertsEnabled] = useState(false);

  const wsRef = useRef<WebSocket | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const lastIncomingEventIdRef = useRef<string | null>(null);
  const selectedEventIdRef = useRef<string | null>(null);
  const drawerTabRef = useRef<"pending" | "history">("pending");
  const alertsEnabledRef = useRef<boolean>(false);

  useEffect(() => {
    const saved = isAlertsEnabledSaved();
    setAlertsEnabled(saved);
    alertsEnabledRef.current = saved;
  }, []);

  useEffect(() => {
    alertsEnabledRef.current = alertsEnabled;
  }, [alertsEnabled]);

  const handleToggleAlerts = async () => {
    if (alertsEnabled) {
      setAlertsEnabled(false);
      setAlertsEnabledSaved(false);
      setNotice("Đã tắt chuông và thông báo trên thiết bị này.");
      return;
    }
    await requestAlertPermission();
    setAlertsEnabled(true);
    setAlertsEnabledSaved(true);
    setNotice("Đã bật chuông và thông báo khi có tình huống cần xác minh.");
  };

  useEffect(() => {
    selectedEventIdRef.current = selectedEvent?.event_id ?? null;
  }, [selectedEvent]);

  useEffect(() => {
    drawerTabRef.current = drawerTab;
  }, [drawerTab]);

  const loadInitialData = useCallback(async () => {
    try {
      const [sampleRes, eventsRes] = await Promise.all([fetchSamples(), fetchEvents("", 50)]);
      setSamples(sampleRes.samples);
      if (sampleRes.samples.length > 0) {
        setSourceUri((prev) => prev || sampleRes.samples[0].path);
      }
      setRecentEvents(eventsRes);
      const firstPending = eventsRes.find((item) => item.review.review_state === "pending");
      if (firstPending) {
        setSelectedEvent((prev) => prev ?? firstPending);
      } else if (eventsRes.length > 0) {
        setSelectedEvent((prev) => prev ?? eventsRes[0]);
      }
    } catch {
      // keep calm UI state until backend responds
    }
  }, []);

  useEffect(() => {
    void loadInitialData();
    const onFocus = () => {
      void fetchEvents("", 50)
        .then((list) => {
          setRecentEvents(list);
          setSelectedEvent((prev) => {
            if (!prev) return list[0] ?? null;
            return list.find((item) => item.event_id === prev.event_id) ?? prev;
          });
        })
        .catch(() => {});
    };
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, [loadInitialData]);

  useEffect(() => {
    let active = true;
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

    const connect = () => {
      if (!active) return;
      try {
        const ws = new WebSocket(getLiveWsUrl());
        wsRef.current = ws;
        ws.onopen = () => {
          if (active) setWsConnected(true);
        };
        ws.onmessage = (ev) => {
          if (!active) return;
          try {
            const frame = JSON.parse(String(ev.data)) as LiveTelemetryFrame;
            setTelemetry(frame);
            setOptimisticRunning(frame.stream_running);
            if (frame.latest_event) {
              const incoming = frame.latest_event;
              const isBrandNew = incoming.event_id !== lastIncomingEventIdRef.current;
              if (isBrandNew) {
                const hadPrev = lastIncomingEventIdRef.current !== null;
                lastIncomingEventIdRef.current = incoming.event_id;
                if (
                  drawerTabRef.current === "pending" &&
                  incoming.review.review_state === "pending"
                ) {
                  setSelectedEvent(incoming);
                }
                if (
                  hadPrev &&
                  alertsEnabledRef.current &&
                  incoming.review.review_state === "pending" &&
                  isAlertNotifiable(incoming.level)
                ) {
                  const pres = getAlertPresentation(incoming.level);
                  triggerDesktopOrMobileAlert(
                    `ChildWatch — ${pres.label}`,
                    incoming.message,
                    isAlertUrgent(incoming.level)
                  );
                }
              } else if (selectedEventIdRef.current === incoming.event_id) {
                // Keep currently viewed event updated in place (e.g. clip_state: building_async -> ready)
                setSelectedEvent(incoming);
              }
              setRecentEvents((prev) => {
                const exists = prev.some((item) => item.event_id === incoming.event_id);
                if (exists) {
                  return prev.map((item) =>
                    item.event_id === incoming.event_id ? incoming : item
                  );
                }
                return [incoming, ...prev].slice(0, 50);
              });
            }
          } catch {
            // ignore malformed frame
          }
        };
        ws.onclose = () => {
          if (!active) return;
          setWsConnected(false);
          reconnectTimer = setTimeout(connect, 2500);
        };
        ws.onerror = () => {
          ws.close();
        };
      } catch {
        setWsConnected(false);
      }
    };

    connect();
    return () => {
      active = false;
      if (reconnectTimer) clearTimeout(reconnectTimer);
      wsRef.current?.close();
    };
  }, []);

  const handleSourceTypeChange = (nextType: StreamSourceType) => {
    setSourceType(nextType);
    setNotice(null);
    if (nextType === "webcam") {
      setSourceUri("0");
    } else if (nextType === "rtsp") {
      setSourceUri("rtsp://127.0.0.1:8554/cam1");
    } else {
      setSourceUri(samples[0]?.path ?? "");
    }
  };

  const startWithUri = async (nextType: StreamSourceType, uri: string) => {
    const trimmed = uri.trim();
    if (!trimmed) {
      setNotice("Vui lòng chọn video mẫu, tải video từ máy hoặc nhập địa chỉ nguồn hình ảnh.");
      return;
    }
    setBusy(true);
    setNotice(null);
    try {
      await startStream({
        source_type: nextType,
        source_uri: trimmed,
        anonymize_faces: anonymizeFaces,
        fall_channel_enabled: fallChannel,
      });
      setOptimisticRunning(true);
      setStreamNonce((n) => n + 1);
    } catch (err) {
      setNotice(err instanceof Error ? err.message : "Không thể khởi động nguồn hình ảnh.");
    } finally {
      setBusy(false);
    }
  };

  const handleStart = async () => {
    await startWithUri(sourceType, sourceUri);
  };

  const handleSelectSample = async (nextUri: string) => {
    setSourceUri(nextUri);
    if (streamRunning && nextUri) {
      await startWithUri("video_file", nextUri);
    }
  };

  const handleUploadFile = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const chosen = event.target.files?.[0];
    event.target.value = "";
    if (!chosen) return;
    setUploading(true);
    setNotice(null);
    try {
      const uploaded = await uploadSampleVideo(chosen);
      setSamples((prev) => [uploaded, ...prev.filter((item) => item.path !== uploaded.path)]);
      setSourceType("video_file");
      setSourceUri(uploaded.path);
      await startWithUri("video_file", uploaded.path);
    } catch (err) {
      setNotice(err instanceof Error ? err.message : "Không thể tải video từ máy.");
    } finally {
      setUploading(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    setNotice(null);
    try {
      await stopStream();
      setOptimisticRunning(false);
    } catch (err) {
      setNotice(err instanceof Error ? err.message : "Không thể dừng luồng giám sát.");
    } finally {
      setBusy(false);
    }
  };

  const pendingDrawerEvents = recentEvents.filter((ev) => ev.review.review_state === "pending");
  const historyDrawerEvents = recentEvents.filter((ev) => ev.review.review_state !== "pending");
  const drawerEvents = drawerTab === "pending" ? pendingDrawerEvents : historyDrawerEvents;
  const displayedEvent =
    selectedEvent && drawerEvents.some((ev) => ev.event_id === selectedEvent.event_id)
      ? selectedEvent
      : drawerEvents[0] ?? null;

  const handleQuickReview = async (
    reviewState: "confirmed_violence" | "playful" | "false_positive"
  ) => {
    if (!displayedEvent) return;
    setReviewBusy(true);
    try {
      const updated = await submitEventReview(displayedEvent.event_id, {
        review_state: reviewState,
        note: displayedEvent.review.note ?? "",
      });
      const updatedList = recentEvents.map((item) =>
        item.event_id === updated.event_id ? updated : item
      );
      setRecentEvents(updatedList);
      if (drawerTab === "pending") {
        const nextPending =
          updatedList.find((item) => item.review.review_state === "pending") ?? null;
        setSelectedEvent(nextPending);
      } else {
        setSelectedEvent(updated);
      }
      const label = getReviewStateLabel(updated.review.review_state, updated.event_kind);
      setNotice(`Đã lưu "${label}" và chuyển sự kiện sang Lịch sử đã xác nhận.`);
    } catch (err) {
      setNotice(err instanceof Error ? err.message : "Không thể lưu kết quả xác minh.");
    } finally {
      setReviewBusy(false);
    }
  };

  const streamRunning = optimisticRunning || (telemetry?.stream_running ?? false);
  const presentation = getAlertPresentation(telemetry?.alert_level);
  const connectionText = !wsConnected
    ? "Mất tín hiệu"
    : telemetry?.tamper_ok === false
      ? "Cần kiểm tra ống kính"
      : streamRunning
        ? "Đang giám sát"
        : "Thiết bị ổn định";

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 space-y-6">
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-cream-border dark:border-graphite-border pb-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Giám sát Khu vực Chính</h1>
          <p className="text-sm text-cream-muted dark:text-graphite-muted mt-0.5">
            Theo dõi trực tiếp, tự động bảo vệ danh tính khuôn mặt và thông báo cần xác minh.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => void handleToggleAlerts()}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium border transition-colors ${
              alertsEnabled
                ? "bg-cream-ink text-cream-surface border-cream-ink dark:bg-graphite-ink dark:text-graphite-canvas dark:border-graphite-ink"
                : "bg-cream-surface text-cream-ink border-cream-border dark:bg-graphite-surface dark:text-graphite-ink dark:border-graphite-border"
            }`}
          >
            {alertsEnabled ? <Bell className="w-3.5 h-3.5" /> : <BellOff className="w-3.5 h-3.5" />}
            <span>{alertsEnabled ? "Đang bật chuông báo" : "Bật chuông báo"}</span>
          </button>

          <span
            className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-medium border ${
              wsConnected && telemetry?.tamper_ok !== false
                ? "bg-emerald-900/10 text-emerald-800 border-emerald-700/20 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-400/25"
                : "bg-rose-900/10 text-rose-800 border-rose-700/25 dark:bg-rose-500/15 dark:text-rose-300 dark:border-rose-400/30"
            }`}
          >
            {wsConnected ? <Wifi className="w-3.5 h-3.5" /> : <WifiOff className="w-3.5 h-3.5" />}
            <span>{connectionText}</span>
          </span>
        </div>
      </header>

      <div className={`rounded-xl border px-4 py-3 flex flex-wrap items-center justify-between gap-3 ${presentation.barClass}`}>
        <div>
          <p className="text-sm font-semibold">{presentation.label}</p>
          <p className="text-xs opacity-85 mt-0.5">{presentation.description}</p>
        </div>
        <div className="flex items-center gap-4 text-xs font-medium">
          <span>Số người trong khung hình: {telemetry?.people_count ?? 0}</span>
          <span>Cặp tương tác gần: {telemetry?.active_pairs ?? 0}</span>
        </div>
      </div>

      {notice && (
        <div className="rounded-lg border border-amber-700/30 bg-amber-50 dark:bg-amber-950/40 px-4 py-2.5 text-sm text-amber-900 dark:text-amber-200 flex flex-wrap items-center justify-between gap-3">
          <span>{notice}</span>
          <div className="flex items-center gap-3">
            {drawerTab === "pending" && historyDrawerEvents.length > 0 && (
              <button
                type="button"
                onClick={() => {
                  setDrawerTab("history");
                  setSelectedEvent(historyDrawerEvents[0] ?? null);
                }}
                className="text-xs font-medium underline"
              >
                Xem lịch sử đã xác nhận
              </button>
            )}
            <button
              type="button"
              onClick={() => setNotice(null)}
              className="text-xs opacity-80"
            >
              Đóng
            </button>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <section className="lg:col-span-8 space-y-4">
          <div className="rounded-xl border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface overflow-hidden">
            <div className="aspect-video bg-stone-900 relative flex items-center justify-center">
              {streamRunning ? (
                <img
                  src={getLiveMjpegUrl(streamNonce)}
                  alt="Hình ảnh giám sát trực tiếp"
                  className="w-full h-full object-contain"
                />
              ) : (
                <div className="text-center px-6 py-12 text-stone-300 space-y-2">
                  <Video className="w-8 h-8 mx-auto opacity-60" strokeWidth={1.5} />
                  <p className="text-sm font-medium">Chưa bật luồng hình ảnh</p>
                  <p className="text-xs text-stone-400">
                    Chọn nguồn bên dưới rồi nhấn Bắt đầu giám sát.
                  </p>
                </div>
              )}
            </div>

            <div className="p-4 border-t border-cream-border dark:border-graphite-border space-y-4">
              <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
                <div className="md:col-span-4 space-y-1.5">
                  <label className="block text-xs font-medium text-cream-muted dark:text-graphite-muted">
                    Nguồn hình ảnh
                  </label>
                  <div className="grid grid-cols-3 gap-1 p-1 rounded-lg bg-cream-canvas dark:bg-graphite-canvas border border-cream-border dark:border-graphite-border">
                    {(
                      [
                        { id: "video_file", label: "Video mẫu" },
                        { id: "webcam", label: "Webcam" },
                        { id: "rtsp", label: "Camera mạng" },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => handleSourceTypeChange(opt.id)}
                        className={`py-1.5 px-2 rounded-md text-xs font-medium transition-colors ${
                          sourceType === opt.id
                            ? "bg-cream-ink text-cream-surface dark:bg-graphite-ink dark:text-graphite-canvas"
                            : "text-cream-muted dark:text-graphite-muted hover:text-cream-ink dark:hover:text-graphite-ink"
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="md:col-span-5 space-y-1.5">
                  <label className="block text-xs font-medium text-cream-muted dark:text-graphite-muted">
                    {sourceType === "video_file"
                      ? "Chọn video kiểm thử hoặc tải từ máy"
                      : sourceType === "webcam"
                        ? "Số thứ tự Webcam"
                        : "Địa chỉ luồng camera"}
                  </label>
                  {sourceType === "video_file" ? (
                    <div className="flex gap-2">
                      <select
                        value={sourceUri}
                        onChange={(e) => void handleSelectSample(e.target.value)}
                        className="flex-1 min-w-0 h-9 rounded-lg border border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas px-3 text-sm"
                      >
                        {samples.length === 0 && (
                          <option value="">Chưa có video mẫu trong thư mục</option>
                        )}
                        {samples.map((s) => (
                          <option key={s.id} value={s.path}>
                            [{getSampleCategoryLabel(s.category)}] {s.name}
                          </option>
                        ))}
                      </select>
                      <input
                        ref={fileInputRef}
                        type="file"
                        accept=".mp4,.avi,.mkv,.mov,.webm"
                        onChange={(e) => void handleUploadFile(e)}
                        className="hidden"
                      />
                      <button
                        type="button"
                        disabled={uploading || busy}
                        onClick={() => fileInputRef.current?.click()}
                        className="h-9 px-3 shrink-0 rounded-lg border border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas text-xs font-medium inline-flex items-center gap-1.5 disabled:opacity-50"
                        title="Chọn tệp video từ máy tính để kiểm thử"
                      >
                        <Upload className="w-3.5 h-3.5" />
                        <span>{uploading ? "Đang tải..." : "Tải video"}</span>
                      </button>
                    </div>
                  ) : (
                    <input
                      type="text"
                      value={sourceUri}
                      onChange={(e) => setSourceUri(e.target.value)}
                      placeholder={sourceType === "webcam" ? "0" : "rtsp://127.0.0.1:8554/cam1"}
                      className="w-full h-9 rounded-lg border border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas px-3 text-sm"
                    />
                  )}
                </div>

                <div className="md:col-span-3 flex gap-2">
                  {!streamRunning ? (
                    <button
                      type="button"
                      disabled={busy}
                      onClick={handleStart}
                      className="flex-1 h-9 rounded-lg bg-cream-ink text-cream-surface dark:bg-graphite-ink dark:text-graphite-canvas text-sm font-medium inline-flex items-center justify-center gap-1.5 disabled:opacity-50"
                    >
                      <Play className="w-3.5 h-3.5" />
                      <span>Bắt đầu</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      disabled={busy}
                      onClick={handleStop}
                      className="flex-1 h-9 rounded-lg border border-rose-700/40 bg-rose-900/10 text-rose-900 dark:bg-rose-500/20 dark:text-rose-200 text-sm font-medium inline-flex items-center justify-center gap-1.5 disabled:opacity-50"
                    >
                      <Square className="w-3.5 h-3.5" />
                      <span>Dừng phát</span>
                    </button>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-6 pt-1 text-xs">
                <label className="inline-flex items-center gap-2 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={anonymizeFaces}
                    onChange={(e) => setAnonymizeFaces(e.target.checked)}
                    className="rounded border-cream-border dark:border-graphite-border"
                  />
                  <ShieldCheck className="w-3.5 h-3.5 text-emerald-700 dark:text-emerald-400" />
                  <span>Tự động làm mờ khuôn mặt để bảo vệ quyền riêng tư</span>
                </label>

                <label className="inline-flex items-center gap-2 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={fallChannel}
                    onChange={(e) => setFallChannel(e.target.checked)}
                    className="rounded border-cream-border dark:border-graphite-border"
                  />
                  <span>Theo dõi tình huống té ngã</span>
                </label>
              </div>
            </div>
          </div>
        </section>

        <aside className="lg:col-span-4 rounded-xl border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface p-4 space-y-4">
          <div className="space-y-2.5 border-b border-cream-border dark:border-graphite-border pb-3">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold">
                {drawerTab === "pending" ? "Thông báo chờ xác minh" : "Lịch sử đã xác nhận"}
              </h2>
              <span className="text-xs text-cream-muted dark:text-graphite-muted">
                {drawerEvents.length} bản ghi
              </span>
            </div>
            <div className="grid grid-cols-2 gap-1 p-1 rounded-lg bg-cream-canvas dark:bg-graphite-canvas border border-cream-border dark:border-graphite-border">
              <button
                type="button"
                onClick={() => {
                  setDrawerTab("pending");
                  setSelectedEvent(pendingDrawerEvents[0] ?? null);
                }}
                className={`py-1.5 px-2 rounded-md text-xs font-medium transition-colors ${
                  drawerTab === "pending"
                    ? "bg-cream-ink text-cream-surface dark:bg-graphite-ink dark:text-graphite-canvas"
                    : "text-cream-muted dark:text-graphite-muted"
                }`}
              >
                Chờ xác minh ({pendingDrawerEvents.length})
              </button>
              <button
                type="button"
                onClick={() => {
                  setDrawerTab("history");
                  setSelectedEvent(historyDrawerEvents[0] ?? null);
                }}
                className={`py-1.5 px-2 rounded-md text-xs font-medium transition-colors ${
                  drawerTab === "history"
                    ? "bg-cream-ink text-cream-surface dark:bg-graphite-ink dark:text-graphite-canvas"
                    : "text-cream-muted dark:text-graphite-muted"
                }`}
              >
                Đã xác nhận ({historyDrawerEvents.length})
              </button>
            </div>
          </div>

          {!displayedEvent ? (
            <div className="py-10 text-center space-y-2 text-cream-muted dark:text-graphite-muted">
              <CheckCircle2 className="w-7 h-7 mx-auto opacity-50" strokeWidth={1.5} />
              <p className="text-sm">
                {drawerTab === "pending"
                  ? "Không còn thông báo nào đang chờ xác minh."
                  : "Chưa có sự kiện nào đã xác nhận."}
              </p>
            </div>
          ) : (
            <div className="space-y-4">
              <div className="space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <span
                    className={`inline-flex px-2.5 py-0.5 rounded-full text-xs font-medium border ${
                      drawerTab === "pending"
                        ? getAlertPresentation(displayedEvent.level).badgeClass
                        : getReviewBadgeClass(displayedEvent.review.review_state)
                    }`}
                  >
                    {drawerTab === "pending"
                      ? getAlertPresentation(displayedEvent.level).label
                      : getReviewStateLabel(displayedEvent.review.review_state, displayedEvent.event_kind)}
                  </span>
                  <span className="text-xs text-cream-muted dark:text-graphite-muted">
                    {formatVietnamTime(displayedEvent.timestamps.onset_utc)}
                  </span>
                </div>
                <p className="text-sm font-medium pt-1">{displayedEvent.message}</p>
                <p className="text-xs text-cream-muted dark:text-graphite-muted">
                  Tình huống: {getEventKindLabel(displayedEvent.event_kind)} · Trạng thái:{" "}
                  {getReviewStateLabel(displayedEvent.review.review_state, displayedEvent.event_kind)}
                </p>
              </div>

              <div className="space-y-1.5">
                <p className="text-xs font-medium text-cream-muted dark:text-graphite-muted">
                  3 ảnh chụp đã làm mờ khuôn mặt
                </p>
                <div className="grid grid-cols-3 gap-2">
                  {displayedEvent.privacy.keyframes.filter(isSafeMediaPath).map((kfUrl, idx) => (
                    <img
                      key={kfUrl}
                      src={kfUrl}
                      alt={`Ảnh sự kiện ${idx + 1}`}
                      className="w-full aspect-video object-cover rounded-md border border-cream-border dark:border-graphite-border bg-stone-900"
                    />
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <p className="text-xs font-medium text-cream-muted dark:text-graphite-muted">
                  Đoạn phim ngắn đã làm mờ (6 giây)
                </p>
                {displayedEvent.privacy.clip_state === "ready" &&
                isSafeMediaPath(displayedEvent.privacy.clip_url) ? (
                  <video
                    key={displayedEvent.privacy.clip_url}
                    controls
                    playsInline
                    preload="metadata"
                    src={displayedEvent.privacy.clip_url}
                    className="w-full aspect-video rounded-md border border-cream-border dark:border-graphite-border bg-stone-900"
                  />
                ) : (
                  <div className="rounded-md border border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas px-3 py-4 text-xs text-center text-cream-muted dark:text-graphite-muted">
                    {displayedEvent.privacy.clip_state === "building_async"
                      ? "Đang chuẩn bị đoạn phim xem lại..."
                      : "Chưa có đoạn phim cho sự kiện này."}
                  </div>
                )}
              </div>

              <div className="space-y-1.5 pt-1">
                {drawerTab === "history" && (
                  <p className="text-[11px] text-cream-muted dark:text-graphite-muted">
                    Đổi lại kết quả xác minh nếu cần:
                  </p>
                )}
                <div className="grid grid-cols-3 gap-2">
                  <button
                    type="button"
                    disabled={reviewBusy}
                    onClick={() => void handleQuickReview("confirmed_violence")}
                    className={`py-2 px-2 rounded-lg border text-xs font-medium disabled:opacity-50 ${
                      displayedEvent.review.review_state === "confirmed_violence"
                        ? "border-rose-700 bg-rose-700 text-white dark:border-rose-400 dark:bg-rose-500/40 dark:text-rose-100"
                        : "border-rose-700/35 bg-rose-900/10 text-rose-900 dark:bg-rose-500/20 dark:text-rose-200"
                    }`}
                  >
                    {getConfirmButtonLabel(displayedEvent.event_kind)}
                  </button>
                  <button
                    type="button"
                    disabled={reviewBusy}
                    onClick={() => void handleQuickReview("playful")}
                    className={`py-2 px-2 rounded-lg border text-xs font-medium disabled:opacity-50 ${
                      displayedEvent.review.review_state === "playful"
                        ? "border-sky-700 bg-sky-700 text-white dark:border-sky-400 dark:bg-sky-500/40 dark:text-sky-100"
                        : "border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas"
                    }`}
                  >
                    Đùa giỡn
                  </button>
                  <button
                    type="button"
                    disabled={reviewBusy}
                    onClick={() => void handleQuickReview("false_positive")}
                    className={`py-2 px-2 rounded-lg border text-xs font-medium disabled:opacity-50 ${
                      displayedEvent.review.review_state === "false_positive"
                        ? "border-cream-ink bg-cream-ink text-cream-surface dark:border-graphite-ink dark:bg-graphite-ink dark:text-graphite-canvas"
                        : "border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas"
                    }`}
                  >
                    Báo nhầm
                  </button>
                </div>
              </div>
            </div>
          )}

          {drawerEvents.length > 1 && (
            <div className="border-t border-cream-border dark:border-graphite-border pt-3 space-y-1.5">
              <p className="text-xs font-medium text-cream-muted dark:text-graphite-muted">
                {drawerTab === "pending" ? "Các thông báo chờ khác" : "Các sự kiện đã xác nhận"}
              </p>
              <div className="space-y-1 max-h-40 overflow-y-auto">
                {drawerEvents.map((ev) => (
                  <button
                    key={ev.event_id}
                    type="button"
                    onClick={async () => {
                      setSelectedEvent(ev);
                      try {
                        const fresh = await fetchEvents("", 50);
                        setRecentEvents(fresh);
                        const match = fresh.find((item) => item.event_id === ev.event_id);
                        if (match) setSelectedEvent(match);
                      } catch {
                        // keep current selection
                      }
                    }}
                    className={`w-full text-left px-2.5 py-1.5 rounded-md text-xs flex items-center justify-between transition-colors ${
                      displayedEvent?.event_id === ev.event_id
                        ? "bg-cream-canvas dark:bg-graphite-canvas font-medium"
                        : "hover:bg-cream-canvas/70 dark:hover:bg-graphite-canvas/70"
                    }`}
                  >
                    <span className="truncate pr-2">
                      {drawerTab === "pending"
                        ? getEventKindLabel(ev.event_kind)
                        : `${getEventKindLabel(ev.event_kind)} · ${getReviewStateLabel(
                            ev.review.review_state,
                            ev.event_kind
                          )}`}
                    </span>
                    <span className="text-cream-muted dark:text-graphite-muted shrink-0">
                      {formatVietnamTime(ev.timestamps.onset_utc)}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
