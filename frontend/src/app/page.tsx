"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Bell, BellOff, Play, ShieldCheck, Square, Upload, Video, Wifi, WifiOff } from "lucide-react";
import { EventPanel } from "@/components/EventPanel";
import { LiveMetricsBar } from "@/components/LiveMetricsBar";
import { PrivateLive } from "@/components/PrivateLive";
import { useUser } from "@/components/Session";
import { useLiveAlerts, useLiveTelemetry } from "@/components/LiveProvider";
import { fetchSamples, getLiveMjpegUrl, setStreamDisplay, startStream, stopStream, uploadSampleVideo } from "@/lib/api";
import { getEventsPage } from "@/lib/operations";
import {
  formatVietnamTime, getAlertPresentation, getEventKindLabel, getSampleCategoryLabel, isAlertNotifiable,
  isOpen, reviewLabel,
} from "@/lib/labels";
import type { EventRecord, EventsPage, LiveTelemetryFrame, SampleClipInfo, StreamSourceType } from "@/lib/types";

function computeLiveHealth(
  telemetry: LiveTelemetryFrame | null,
  connected: boolean,
  mediaFailed: boolean,
) {
  const streamRunning = Boolean(telemetry?.stream_running);
  const lastFrame = telemetry?.last_frame_utc;
  const fresh = Boolean(
    telemetry && lastFrame && Date.parse(telemetry.timestamp_utc) - Date.parse(lastFrame) <= 10000,
  );
  const visible = connected && streamRunning && fresh && !mediaFailed;
  const healthy = Boolean(visible && telemetry?.tamper_ok);
  const status = !connected
    ? "Đang nối lại"
    : !streamRunning
      ? "Chưa giám sát"
      : !visible
        ? "Đã mất tín hiệu"
        : !healthy
          ? "Cần kiểm tra camera"
          : telemetry?.source_type === "video_file"
            ? "Đang phát video mẫu"
            : "Đang giám sát";
  return { streamRunning, lastFrame, fresh, visible, healthy, status };
}

function LiveLastFrameText() {
  const { telemetry } = useLiveTelemetry();
  const lastFrame = telemetry?.last_frame_utc;
  return (
    <p className="cw-muted">
      Hình gần nhất · {lastFrame ? formatVietnamTime(lastFrame) : "Chưa nhận được hình"}
    </p>
  );
}

function LiveStatusBadge({ mediaFailed }: { mediaFailed: boolean }) {
  const { connected } = useLiveAlerts();
  const { telemetry } = useLiveTelemetry();
  const { healthy, status } = computeLiveHealth(telemetry, connected, mediaFailed);
  return (
    <span
      className={`cw-badge items-center gap-1.5 ${
        healthy
          ? "border-emerald-700/30 text-emerald-800 dark:text-emerald-300"
          : "border-amber-700/30 text-amber-800 dark:text-amber-300"
      }`}
    >
      {healthy ? <Wifi size={14} /> : <WifiOff size={14} />} {status}
    </span>
  );
}

function LiveAlertBanner({ mediaFailed }: { mediaFailed: boolean }) {
  const { connected } = useLiveAlerts();
  const { telemetry } = useLiveTelemetry();
  const { healthy } = computeLiveHealth(telemetry, connected, mediaFailed);
  if (!healthy || !telemetry) return null;
  const presentation = getAlertPresentation(telemetry.alert_level);
  return (
    <div className={`flex flex-wrap items-center justify-between gap-3 rounded-xl border px-4 py-3 ${presentation.barClass}`}>
      <div>
        <p className="text-sm font-semibold">{presentation.label}</p>
        <p className="mt-1 text-xs">{presentation.description}</p>
      </div>
      <p className="text-xs font-medium">
        {telemetry.people_count} người trong hình · {telemetry.active_pairs} cặp tương tác gần
      </p>
    </div>
  );
}

function LiveVideoStage({
  control,
  busy,
  streamNonce,
  mediaFailed,
  onMediaError,
  onVisibilityLost,
  allowPrivateLive,
}: {
  control: boolean;
  busy: boolean;
  streamNonce: number;
  mediaFailed: boolean;
  onMediaError: () => void;
  onVisibilityLost: () => void;
  allowPrivateLive: boolean;
}) {
  const { connected } = useLiveAlerts();
  const { telemetry } = useLiveTelemetry();
  const { streamRunning, visible, healthy, status } = computeLiveHealth(telemetry, connected, mediaFailed);
  const wasVisible = useRef(false);

  useEffect(() => {
    if (wasVisible.current && !visible) onVisibilityLost();
    wasVisible.current = visible;
  }, [visible, onVisibilityLost]);

  return (
    <>
      <div className="relative flex aspect-video items-center justify-center bg-stone-900">
        {visible ? (
          <img
            key={streamNonce}
            src={getLiveMjpegUrl(streamNonce)}
            onError={onMediaError}
            alt="Hình ảnh giám sát trực tiếp"
            className="h-full w-full object-contain"
          />
        ) : (
          <div className="space-y-2 px-6 text-center text-stone-300">
            <Video className="mx-auto h-8 w-8 opacity-60" strokeWidth={1.5} />
            <p className="text-sm font-medium">{status}</p>
            <p className="text-xs text-stone-400">
              {!streamRunning && connected && control
                ? "Chọn nguồn bên dưới rồi nhấn Bắt đầu."
                : control
                  ? "Đang chờ hình mới từ thiết bị."
                  : "Liên hệ người trực nếu cần kiểm tra nguồn hình."}
            </p>
          </div>
        )}
      </div>
      {allowPrivateLive &&
        healthy &&
        !busy &&
        (telemetry?.source_type === "rtsp" || telemetry?.source_type === "webcam") && (
          <PrivateLive key={telemetry.source_type} />
        )}
    </>
  );
}

export default function LiveMonitorPage() {
  const user = useUser();
  const control = user.role !== "board";
  const {
    connected,
    enabled: alertsEnabled,
    desktop,
    toggle,
    soundBlocked,
    syncFailed,
    shadowMode,
    streamRunning,
    latestEventId: lastId,
    sourceType: activeSourceType,
    anonymizeFaces: liveAnonymizeFaces,
    showOverlay: liveShowOverlay,
    sourceStopped,
  } = useLiveAlerts();
  const [samples, setSamples] = useState<SampleClipInfo[]>([]);
  const [drawer, setDrawer] = useState<"open" | "closed">("open");
  const [list, setList] = useState<EventsPage | null>(null);
  const [urgentEntry, setUrgentEntry] = useState<EventRecord | null>(null);
  const [failed, setFailed] = useState(false);
  const [selected, setSelected] = useState<EventRecord | null>(null);
  const [refresh, setRefresh] = useState(0);
  const [sourceType, setSourceType] = useState<StreamSourceType>("video_file");
  const [sourceUri, setSourceUri] = useState("");
  const [anonymizeFaces, setAnonymizeFaces] = useState(true);
  const [showOverlay, setShowOverlay] = useState(false);
  const [privacyBusy, setPrivacyBusy] = useState(false);
  const [fallChannel, setFallChannel] = useState(true);
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [streamNonce, setStreamNonce] = useState(1);
  const [mediaFailed, setMediaFailed] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const privacySyncHoldRef = useRef(0);
  const canUpload = user.role === "admin" && user.capabilities?.upload_video;
  const canTogglePrivacy = user.role === "admin" && user.camera_access;
  const allowPrivateLive = Boolean(
    user.mode === "accounts" && user.role === "admin" && user.camera_access && user.clear_live,
  );

  useEffect(() => {
    if (!control) return;
    fetchSamples()
      .then((data) => {
        setSamples(data.samples);
        if (data.samples.length) setSourceUri((prev) => prev || data.samples[0].path);
      })
      .catch(() => setNotice("Không tải được danh sách video mẫu."));
  }, [control]);

  useEffect(() => {
    let active = true;
    let fetching = false;
    async function load() {
      if (fetching) return;
      fetching = true;
      try {
        const [data, entries] = await Promise.all([
          getEventsPage({ state: drawer }, 0, 15),
          getEventsPage({ kind: "restricted_entry", state: "pending", report: true }, 0, 15).catch(() => null),
        ]);
        if (!active) return;
        setUrgentEntry((entries ?? data).items.find((e) => e.zone && isAlertNotifiable(e, false)) ?? null);
        setList(data);
        setFailed(false);
        setSelected((prev) =>
          prev && data.items.some((row) => row.event_id === prev.event_id) ? prev : data.items[0] ?? null,
        );
      } catch {
        if (active) {
          setFailed(true);
          setList(null);
          setSelected(null);
          setUrgentEntry(null);
        }
      } finally {
        fetching = false;
      }
    }
    void load();
    const timer = window.setInterval(load, 15000);
    window.addEventListener("focus", load);
    return () => {
      active = false;
      clearInterval(timer);
      window.removeEventListener("focus", load);
    };
  }, [drawer, refresh, lastId, connected]);

  useEffect(() => {
    if (!mediaFailed) return;
    const retry = window.setTimeout(() => {
      setMediaFailed(false);
      setStreamNonce((v) => v + 1);
    }, 3500);
    return () => clearTimeout(retry);
  }, [mediaFailed]);

  useEffect(() => {
    if (privacyBusy) return;
    const sync = () => {
      if (typeof liveAnonymizeFaces === "boolean") setAnonymizeFaces(liveAnonymizeFaces);
      if (typeof liveShowOverlay === "boolean") setShowOverlay(liveShowOverlay);
    };
    const waitMs = privacySyncHoldRef.current - Date.now();
    if (waitMs <= 0) {
      sync();
      return;
    }
    const timer = window.setTimeout(sync, waitMs + 10);
    return () => clearTimeout(timer);
  }, [liveAnonymizeFaces, liveShowOverlay, privacyBusy]);

  const handleMediaError = useCallback(() => setMediaFailed(true), []);
  const handleVisibilityLost = useCallback(() => setStreamNonce((n) => n + 1), []);

  const activeSampleName = samples.find((s) => s.path === sourceUri)?.name ?? "";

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

  const startWithUri = async (nextType: StreamSourceType, uri: string): Promise<boolean> => {
    const trimmed = uri.trim();
    if (
      !trimmed ||
      (nextType === "webcam" && !/^\d+$/.test(trimmed)) ||
      (nextType === "rtsp" && !/^rtsps?:\/\/[^\s]+$/i.test(trimmed))
    ) {
      setNotice("Vui lòng chọn video mẫu hoặc nhập đúng địa chỉ nguồn hình ảnh.");
      return false;
    }
    setBusy(true);
    setNotice(null);
    try {
      await startStream({
        source_type: nextType,
        source_uri: trimmed,
        anonymize_faces: canTogglePrivacy ? anonymizeFaces : true,
        fall_channel_enabled: fallChannel,
      });
      setMediaFailed(false);
      setStreamNonce((n) => n + 1);
      return true;
    } catch (err) {
      setNotice(err instanceof Error && err.message ? err.message : "Không thể khởi động nguồn hình ảnh.");
      return false;
    } finally {
      setBusy(false);
    }
  };

  const handleStart = async () => {
    await startWithUri(sourceType, sourceUri);
  };

  const handleToggleAnonymize = async (nextValue: boolean) => {
    privacySyncHoldRef.current = Date.now() + 900;
    setAnonymizeFaces(nextValue);
    setNotice(null);
    setPrivacyBusy(true);
    try {
      const updated = await setStreamDisplay({ anonymize_faces: nextValue });
      privacySyncHoldRef.current = Date.now() + 900;
      setAnonymizeFaces(updated.anonymize_faces);
      setShowOverlay(updated.show_overlay);
    } catch (err) {
      privacySyncHoldRef.current = 0;
      setAnonymizeFaces(liveAnonymizeFaces ?? true);
      setNotice(err instanceof Error && err.message ? err.message : "Không thể cập nhật chế độ che mặt.");
    } finally {
      setPrivacyBusy(false);
    }
  };

  const handleToggleOverlay = async (nextValue: boolean) => {
    privacySyncHoldRef.current = Date.now() + 900;
    setShowOverlay(nextValue);
    setNotice(null);
    setPrivacyBusy(true);
    try {
      const updated = await setStreamDisplay({ show_overlay: nextValue });
      privacySyncHoldRef.current = Date.now() + 900;
      setShowOverlay(updated.show_overlay);
      setAnonymizeFaces(updated.anonymize_faces);
    } catch (err) {
      privacySyncHoldRef.current = 0;
      setShowOverlay(liveShowOverlay ?? false);
      setNotice(err instanceof Error && err.message ? err.message : "Không thể bật khung nhận diện trực quan.");
    } finally {
      setPrivacyBusy(false);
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
      const started = await startWithUri("video_file", uploaded.path);
      if (started) setNotice(`Đã tải video "${uploaded.name}" và bắt đầu phát.`);
    } catch {
      setNotice("Không thể tải video từ máy.");
    } finally {
      setUploading(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    setNotice(null);
    try {
      await stopStream();
      sourceStopped();
    } catch {
      setNotice("Không thể dừng luồng giám sát.");
    } finally {
      setBusy(false);
    }
  };

  function switchDrawer(state: "open" | "closed") {
    if (state === drawer) return;
    setDrawer(state);
    setSelected(null);
    setList(null);
  }

  return (
    <div className="cw-page">
      <header className="cw-header">
        <div>
          <h1 className="cw-title">Giám sát khu vực chính</h1>
          <LiveLastFrameText />
        </div>
        <div className="flex flex-wrap items-center gap-3">
          {shadowMode && <span className="cw-warning">Chạy thử im lặng</span>}
          <button className="cw-button" type="button" aria-pressed={alertsEnabled} onClick={toggle}>
            {alertsEnabled ? <Bell size={15} /> : <BellOff size={15} />}
            {alertsEnabled ? "Tắt chuông" : "Bật chuông"}
          </button>
          <LiveStatusBadge mediaFailed={mediaFailed} />
        </div>
      </header>
      <div className="cw-muted flex flex-wrap gap-x-4 gap-y-1" role="status">
        <span>
          Chuông trên trang ·{" "}
          {alertsEnabled
            ? soundBlocked
              ? "Trình duyệt chặn âm thanh, hãy bật lại chuông"
              : "Đã bật"
            : "Đang tắt"}
        </span>
        {alertsEnabled && (
          <span>
            Thông báo trình duyệt ·{" "}
            {desktop === "granted"
              ? "Đã cấp quyền"
              : desktop === "failed"
                ? "Không tạo được, hãy dùng ứng dụng nhận tin"
                : desktop === "unsupported"
                  ? "Thiết bị không hỗ trợ"
                  : desktop === "denied"
                    ? "Đã bị chặn"
                    : "Chưa cấp quyền"}
          </span>
        )}
        <span>
          Tin khi khóa máy ·{" "}
          {user.lan_route === "personal"
            ? "Đã cấu hình kênh cá nhân, cần đăng ký trên ứng dụng nhận tin"
            : user.lan_route === "desk"
              ? "Dùng kênh bàn trực, cần đăng ký nhận tin"
              : user.lan_route === "missing"
                ? "Chưa cấu hình kênh, hãy báo quản trị viên"
                : "Cần đăng ký kênh trực riêng"}
        </span>
      </div>
      {syncFailed && <p className="cw-warning">Chưa đối chiếu được phiếu chờ nhận. Đang thử lại.</p>}
      {urgentEntry?.zone && (
        <div role="alert" className={`cw-header rounded-xl border p-3 text-sm ${getAlertPresentation(urgentEntry.level).barClass}`}>
          <div className="min-w-0 break-words">
            <strong>
              {urgentEntry.zone.unknown_entry ? "Phát hiện người trong vùng cấm" : "Có người vào vùng cấm"} ·{" "}
              {urgentEntry.zone.name}
            </strong>
            <p>
              {urgentEntry.camera_id} · {formatVietnamTime(urgentEntry.timestamps.onset_utc)} · Chờ nhận
            </p>
          </div>
          <a className="cw-button" href={`/events/?id=${encodeURIComponent(urgentEntry.event_id)}`}>
            Mở phiếu khẩn
          </a>
        </div>
      )}
      <LiveAlertBanner mediaFailed={mediaFailed} />
      {notice && (
        <div role="status" className="cw-card flex items-center justify-between gap-3 p-3 text-sm">
          <span>{notice}</span>
          <button className="shrink-0 underline" onClick={() => setNotice(null)}>
            Đóng
          </button>
        </div>
      )}
      <div className="grid grid-cols-1 items-start gap-5 lg:grid-cols-12">
        <section className="cw-card relative overflow-hidden lg:col-span-7 xl:col-span-8">
          <LiveVideoStage
            control={control}
            busy={busy}
            streamNonce={streamNonce}
            mediaFailed={mediaFailed}
            onMediaError={handleMediaError}
            onVisibilityLost={handleVisibilityLost}
            allowPrivateLive={allowPrivateLive}
          />
          <LiveMetricsBar />
          <div className="space-y-4 border-t border-cream-border p-4 dark:border-graphite-border">
            <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
              <span className="flex items-center gap-2">
                <ShieldCheck size={15} className="text-emerald-700 dark:text-emerald-400" />
                {anonymizeFaces
                  ? "Xem trực tiếp và bằng chứng lưu đều che mặt · Không thu âm"
                  : "Đang tắt che mặt xem trực tiếp · Ảnh và đoạn phim lưu vẫn luôn che mặt · Không thu âm"}
              </span>
              {(canTogglePrivacy || (control && !streamRunning)) && (
                <div className="flex flex-wrap items-center gap-4">
                  {canTogglePrivacy && (
                    <>
                      <label className="flex cursor-pointer items-center gap-2">
                        <input
                          type="checkbox"
                          disabled={busy || privacyBusy}
                          checked={anonymizeFaces}
                          onChange={(e) => void handleToggleAnonymize(e.target.checked)}
                        />
                        Che mặt xem trực tiếp
                      </label>
                      <label className={`flex items-center gap-2 ${!streamRunning ? "cursor-not-allowed opacity-60" : "cursor-pointer"}`}>
                        <input
                          type="checkbox"
                          disabled={busy || privacyBusy || !streamRunning}
                          checked={showOverlay}
                          onChange={(e) => void handleToggleOverlay(e.target.checked)}
                        />
                        Khung nhận diện trực quan
                      </label>
                    </>
                  )}
                  {control && !streamRunning && (
                    <label className="flex cursor-pointer items-center gap-2">
                      <input
                        type="checkbox"
                        disabled={busy}
                        checked={fallChannel}
                        onChange={(e) => setFallChannel(e.target.checked)}
                      />
                      Theo dõi té ngã
                    </label>
                  )}
                </div>
              )}
            </div>
            {control &&
              (streamRunning ? (
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="min-w-0 truncate text-sm">
                    {activeSourceType === "video_file"
                      ? `Video mẫu${activeSampleName ? ` · ${activeSampleName}` : ""}`
                      : activeSourceType === "webcam"
                        ? "Webcam"
                        : "Camera mạng"}
                  </span>
                  <button
                    className="cw-button shrink-0 text-rose-800 dark:text-rose-300"
                    disabled={busy || uploading}
                    onClick={handleStop}
                  >
                    <Square size={14} /> Dừng phát
                  </button>
                </div>
              ) : (
                <div className="grid items-end gap-3 sm:grid-cols-[1fr_auto]">
                  <div className="col-span-full grid grid-cols-3 gap-1 rounded-lg bg-cream-canvas p-1 dark:bg-graphite-canvas">
                    {(
                      [
                        ["video_file", "Video mẫu"],
                        ["webcam", "Webcam"],
                        ["rtsp", "Camera mạng"],
                      ] as const
                    ).map(([id, label]) => (
                      <button
                        key={id}
                        disabled={busy || uploading}
                        aria-pressed={sourceType === id}
                        className={`rounded-md px-2 py-2 text-xs font-medium ${
                          sourceType === id
                            ? "bg-cream-ink text-cream-surface dark:bg-graphite-ink dark:text-graphite-canvas"
                            : ""
                        }`}
                        onClick={() => handleSourceTypeChange(id)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                  {sourceType === "video_file" ? (
                    <div className="flex min-w-0 items-end gap-2">
                      <label className="cw-field flex-1">
                        Video kiểm thử
                        <select
                          value={sourceUri}
                          className="cw-input"
                          disabled={busy || uploading}
                          onChange={(e) => setSourceUri(e.target.value)}
                        >
                          {!samples.length && <option value="">Chưa có video mẫu</option>}
                          {samples.map((s) => (
                            <option key={s.id} value={s.path}>
                              {getSampleCategoryLabel(s.category)} · {s.name}
                            </option>
                          ))}
                        </select>
                      </label>
                      {canUpload && (
                        <>
                          <input
                            ref={fileInputRef}
                            type="file"
                            accept=".mp4,.avi,.mkv,.mov,.webm"
                            onChange={handleUploadFile}
                            hidden
                          />
                          <button
                            className="cw-button shrink-0"
                            disabled={uploading || busy}
                            onClick={() => fileInputRef.current?.click()}
                          >
                            <Upload size={14} />
                            {uploading ? "Đang tải…" : "Tải video"}
                          </button>
                        </>
                      )}
                    </div>
                  ) : (
                    <label className="cw-field">
                      {sourceType === "webcam" ? "Số thứ tự Webcam" : "Địa chỉ luồng camera"}
                      <input
                        className="cw-input"
                        disabled={busy}
                        value={sourceUri}
                        autoComplete="off"
                        type={sourceType === "rtsp" ? "password" : "text"}
                        onChange={(e) => setSourceUri(e.target.value)}
                      />
                    </label>
                  )}
                  <button className="cw-primary" disabled={busy || uploading || !connected} onClick={handleStart}>
                    <Play size={14} /> Bắt đầu
                  </button>
                </div>
              ))}
          </div>
        </section>
        <aside className="cw-card space-y-4 p-4 lg:col-span-5 xl:col-span-4">
          <div className="cw-header">
            <h2 className="text-sm font-semibold">Sự kiện gần đây</h2>
            <a className="cw-muted underline" href={`/events/?state=${drawer}`}>
              Xem tất cả
            </a>
          </div>
          <div className="grid grid-cols-2 gap-1 rounded-lg bg-cream-canvas p-1 dark:bg-graphite-canvas">
            {(["open", "closed"] as const).map((key) => (
              <button
                key={key}
                className={`rounded-md px-1 py-2 text-xs font-medium ${
                  drawer === key
                    ? "bg-cream-ink text-cream-surface dark:bg-graphite-ink dark:text-graphite-canvas"
                    : ""
                }`}
                onClick={() => switchDrawer(key)}
                aria-pressed={drawer === key}
              >
                {key === "open" ? `Đang xử lý (${list?.open_count ?? "—"})` : `Đã kết luận (${list?.closed_count ?? "—"})`}
              </button>
            ))}
          </div>
          {failed ? (
            <p className="cw-warning">Chưa tải được sự kiện. Đang thử lại…</p>
          ) : !selected ? (
            <p className="cw-muted py-8 text-center">{list ? "Không có sự kiện trong mục này." : "Đang tải…"}</p>
          ) : (
            <>
              <EventPanel
                key={selected.event_id}
                initial={selected}
                onSaved={(updated) => {
                  setNotice(`Đã lưu phản hồi · ${reviewLabel(updated)}`);
                  setSelected(isOpen(updated) ? updated : null);
                  setRefresh((v) => v + 1);
                }}
              />
              <a href={`/events/?id=${encodeURIComponent(selected.event_id)}`} className="cw-muted block underline">
                Mở phiếu và xem lịch sử
              </a>
            </>
          )}
          {list && list.items.length > 1 && (
            <div className="max-h-60 space-y-1 overflow-y-auto border-t border-cream-border pt-3 dark:border-graphite-border">
              {list.items.map((item) => (
                <button
                  key={item.event_id}
                  onClick={() => setSelected(item)}
                  className={`flex w-full flex-wrap items-center justify-between gap-1 rounded-lg px-2 py-2 text-left text-xs ${
                    selected?.event_id === item.event_id ? "bg-cream-canvas dark:bg-graphite-canvas" : ""
                  }`}
                >
                  <span className="break-words">
                    {getEventKindLabel(item.event_kind)}
                    {item.zone && " · " + item.zone.name} · {reviewLabel(item)}
                  </span>
                  <span className="cw-muted">{formatVietnamTime(item.timestamps.onset_utc)}</span>
                </button>
              ))}
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
