"use client";

import { useState } from "react";
import { Activity, Eye, Gauge, ShieldAlert } from "lucide-react";
import { useLiveAlerts, useLiveTelemetry } from "@/components/LiveProvider";
import type { FrameFitMode, SceneState } from "@/lib/types";

const SCENE_PRESENTATION: Record<
  SceneState,
  { label: string; dotClass: string; badgeClass: string }
> = {
  idle: {
    label: "Chưa giám sát",
    dotClass: "bg-stone-400",
    badgeClass: "text-cream-muted dark:text-graphite-muted",
  },
  hibernate: {
    label: "Nghỉ tiết kiệm (trống)",
    dotClass: "bg-emerald-500/70",
    badgeClass: "text-emerald-800 dark:text-emerald-300",
  },
  monitoring: {
    label: "Đang quan sát khu vực",
    dotClass: "bg-emerald-600",
    badgeClass: "text-emerald-800 dark:text-emerald-300",
  },
  watching_pairs: {
    label: "Theo dõi cặp gần nhau",
    dotClass: "bg-sky-600",
    badgeClass: "text-sky-800 dark:text-sky-300",
  },
  verifying_behavior: {
    label: "Đang xác minh hành vi…",
    dotClass: "bg-amber-500 animate-pulse",
    badgeClass: "text-amber-800 dark:text-amber-300",
  },
  alerting: {
    label: "Đang cảnh báo cần kiểm tra",
    dotClass: "bg-rose-600 animate-pulse",
    badgeClass: "text-rose-800 dark:text-rose-300",
  },
  signal_warning: {
    label: "Cần kiểm tra tín hiệu",
    dotClass: "bg-amber-600",
    badgeClass: "text-amber-800 dark:text-amber-300",
  },
};

const FIT_MODE_LABELS: Record<FrameFitMode, string> = {
  native_16_9: "Khung hình chuẩn 16:9",
  letterbox: "Giữ nguyên tỷ lệ gốc",
  cropped_16_9: "Đã tự cắt viền đen",
};

function formatClock(sec: number | null | undefined): string {
  if (typeof sec !== "number" || !Number.isFinite(sec) || sec < 0) return "—";
  const whole = Math.floor(sec);
  const h = Math.floor(whole / 3600);
  const m = Math.floor((whole % 3600) / 60);
  const s = whole % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return h > 0 ? `${pad(h)}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}

function pct(value: number): string {
  return `${Math.round(Math.max(0, Math.min(1, value)) * 100)}%`;
}

function motionLabel(level: number): string {
  if (level >= 0.55) return "Vận động mạnh";
  if (level >= 0.20) return "Vận động vừa";
  if (level > 0.03) return "Vận động nhẹ";
  return "Tĩnh";
}

function buildPolyline(values: number[], width: number, height: number, maxVal: number): string {
  if (values.length < 2) return "";
  const denom = Math.max(0.01, maxVal);
  return values
    .map((v, i) => {
      const x = (i / (values.length - 1)) * width;
      const y = height - Math.min(1, Math.max(0, v / denom)) * (height - 4) - 2;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

export function LiveMetricsBar() {
  const { connected } = useLiveAlerts();
  const { telemetry, history } = useLiveTelemetry();
  const [showTrend, setShowTrend] = useState(true);

  const running = Boolean(connected && telemetry?.stream_running);

  const sceneKey: SceneState = running ? telemetry?.scene_state ?? "monitoring" : "idle";
  const scene = SCENE_PRESENTATION[sceneKey] ?? SCENE_PRESENTATION.idle;
  const targetRate = telemetry?.target_fps ?? 12;
  const actualRate = running ? telemetry?.fps_actual ?? 0 : 0;
  const rateRatio = targetRate > 0 ? actualRate / targetRate : 0;
  const rateDot = !running
    ? "bg-stone-400"
    : rateRatio >= 0.8
      ? "bg-emerald-600"
      : rateRatio >= 0.5
        ? "bg-amber-500"
        : "bg-rose-600";

  const motion = running ? telemetry?.motion_level ?? 0 : 0;
  const pos = telemetry?.source_position_sec;
  const dur = telemetry?.source_duration_sec;
  const progressPct =
    running && typeof pos === "number" && typeof dur === "number" && dur > 0
      ? Math.min(100, Math.max(0, (pos / dur) * 100))
      : null;

  const probs = running ? telemetry?.behavior_probs ?? null : null;
  const yellowPct = Math.round((probs?.yellow_threshold ?? 0.52) * 100);
  const redPct = Math.round((probs?.red_threshold ?? 0.86) * 100);
  const currentScorePct =
    running && typeof telemetry?.top_fusion_score === "number"
      ? Math.round(Math.min(1, Math.max(0, telemetry.top_fusion_score)) * 100)
      : null;

  const likelihoodRows = [
    {
      key: "violence",
      label: "Bạo lực",
      value: probs?.violence ?? 0,
      barClass: "bg-rose-600 dark:bg-rose-500",
      textClass: "text-rose-800 dark:text-rose-300",
    },
    {
      key: "possible",
      label: "Có khả năng",
      value: probs?.possible ?? 0,
      barClass: "bg-amber-500 dark:bg-amber-400",
      textClass: "text-amber-800 dark:text-amber-300",
    },
    {
      key: "playful",
      label: "Đùa giỡn",
      value: probs?.playful ?? 0,
      barClass: "bg-sky-600 dark:bg-sky-400",
      textClass: "text-sky-800 dark:text-sky-300",
    },
    {
      key: "normal",
      label: "Bình thường",
      value: probs ? probs.normal : running ? 1 : 0,
      barClass: "bg-emerald-600 dark:bg-emerald-500",
      textClass: "text-emerald-800 dark:text-emerald-300",
    },
  ] as const;

  let peoplePoints = "";
  let motionPoints = "";
  let riskPoints = "";
  if (showTrend && history.length >= 2) {
    let maxPeople = 4;
    const peopleVals: number[] = [];
    const motionVals: number[] = [];
    const riskVals: number[] = [];
    for (const point of history) {
      if (point.people > maxPeople) maxPeople = point.people;
      peopleVals.push(point.people);
      motionVals.push(point.motion);
      riskVals.push(point.risk);
    }
    peoplePoints = buildPolyline(peopleVals, 320, 56, maxPeople);
    motionPoints = buildPolyline(motionVals, 320, 56, 1);
    riskPoints = buildPolyline(riskVals, 320, 56, 1);
  }

  return (
    <div className="space-y-3 border-t border-cream-border bg-cream-canvas/50 p-4 text-xs dark:border-graphite-border dark:bg-graphite-canvas/40">
      {/* 4 ô chỉ số trực quan: Tình trạng đang nhìn · Số người/mặt · Nhịp hình ảnh · Tiến trình */}
      <div className="grid grid-cols-2 gap-2.5 xl:grid-cols-4">
        <div className="rounded-lg border border-cream-border bg-cream-surface p-2.5 dark:border-graphite-border dark:bg-graphite-surface">
          <div className="flex items-center gap-1.5 text-[11px] text-cream-muted dark:text-graphite-muted">
            <Eye size={13} />
            <span>Tình trạng đang nhìn</span>
          </div>
          <p className={`mt-1 flex items-center gap-1.5 font-semibold ${scene.badgeClass}`}>
            <span className={`inline-block h-2 w-2 shrink-0 rounded-full ${scene.dotClass}`} />
            <span className="truncate">{scene.label}</span>
          </p>
          <p className="mt-0.5 truncate text-[11px] text-cream-muted dark:text-graphite-muted">
            {running && telemetry?.frame_fit_mode ? FIT_MODE_LABELS[telemetry.frame_fit_mode] : "Sẵn sàng nhận nguồn"}
          </p>
        </div>

        <div className="rounded-lg border border-cream-border bg-cream-surface p-2.5 dark:border-graphite-border dark:bg-graphite-surface">
          <div className="flex items-center gap-1.5 text-[11px] text-cream-muted dark:text-graphite-muted">
            <Activity size={13} />
            <span>Đang thấy trong khung</span>
          </div>
          <p className="mt-1 font-semibold tabular-nums">
            {running ? `${telemetry?.people_count ?? 0} người · ${telemetry?.active_pairs ?? 0} cặp gần` : "—"}
          </p>
          <p className="mt-0.5 truncate text-[11px] text-cream-muted tabular-nums dark:text-graphite-muted">
            {!running
              ? "Chưa có hình ảnh"
              : telemetry?.anonymize_faces === false
                ? "Đang tắt che mặt xem trực tiếp"
                : `${telemetry?.faces_blurred_count ?? 0} vùng mặt đang được che`}
          </p>
        </div>

        <div className="rounded-lg border border-cream-border bg-cream-surface p-2.5 dark:border-graphite-border dark:bg-graphite-surface">
          <div className="flex items-center gap-1.5 text-[11px] text-cream-muted dark:text-graphite-muted">
            <Gauge size={13} />
            <span>Nhịp hình ảnh</span>
          </div>
          <p className="mt-1 flex items-center gap-1.5 font-semibold tabular-nums">
            <span className={`inline-block h-2 w-2 shrink-0 rounded-full ${rateDot}`} />
            <span>
              {running ? `${actualRate.toFixed(1)} / ${targetRate.toFixed(0)} hình/giây` : "—"}
            </span>
          </p>
          <div className="mt-1 flex items-center gap-2">
            <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-cream-canvas dark:bg-graphite-canvas">
              <div
                className="h-full rounded-full bg-amber-600/80 transition-all duration-200 dark:bg-amber-400/80"
                style={{ width: `${Math.round(motion * 100)}%` }}
              />
            </div>
            <span className="shrink-0 text-[11px] text-cream-muted dark:text-graphite-muted">
              {running ? motionLabel(motion) : "Chờ"}
            </span>
          </div>
        </div>

        <div className="rounded-lg border border-cream-border bg-cream-surface p-2.5 dark:border-graphite-border dark:bg-graphite-surface">
          <div className="flex items-center gap-1.5 text-[11px] text-cream-muted dark:text-graphite-muted">
            <ShieldAlert size={13} />
            <span>{telemetry?.source_type === "video_file" ? "Tiến trình video mẫu" : "Thời gian hoạt động"}</span>
          </div>
          <p className="mt-1 font-semibold tabular-nums">
            {!running
              ? "Đang dừng"
              : progressPct !== null
                ? `${formatClock(pos)} / ${formatClock(dur)}`
                : `Liên tục · ${formatClock(telemetry?.device_health.uptime_sec)}`}
          </p>
          {progressPct !== null ? (
            <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-cream-canvas dark:bg-graphite-canvas">
              <div
                className="h-full rounded-full bg-cream-ink transition-all duration-200 dark:bg-graphite-ink"
                style={{ width: `${progressPct.toFixed(1)}%` }}
              />
            </div>
          ) : (
            <p className="mt-0.5 text-[11px] text-cream-muted tabular-nums dark:text-graphite-muted">
              {running && telemetry ? `Xử lý ${Math.round(telemetry.frame_latency_ms)} ms/khung` : "—"}
            </p>
          )}
        </div>
      </div>

      {/* Thước ngưỡng & Xác suất 4 mức: Bạo lực · Có khả năng · Đùa giỡn · Bình thường */}
      <div className="rounded-lg border border-cream-border bg-cream-surface p-3 dark:border-graphite-border dark:bg-graphite-surface">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="font-semibold">Đánh giá hành vi tức thời theo ngưỡng</span>
          <span className="text-[11px] text-cream-muted tabular-nums dark:text-graphite-muted">
            {running
              ? `Ngưỡng chú ý ${yellowPct}% · Ngưỡng xác minh ngay ${redPct}%${
                  currentScorePct !== null ? ` · Mức đo hiện tại ${currentScorePct}%` : ""
                }`
              : "Bắt đầu phát để xem phân bổ khả năng theo thời gian thực"}
          </span>
        </div>

        {/* Thanh thước phân vùng ngưỡng 0% -> 100% */}
        <div className="mt-2 space-y-1">
          <div className="relative h-2.5 overflow-hidden rounded-full bg-cream-canvas dark:bg-graphite-canvas">
            <div
              className="absolute inset-y-0 left-0 bg-emerald-500/25 dark:bg-emerald-500/20"
              style={{ width: `${yellowPct}%` }}
            />
            <div
              className="absolute inset-y-0 bg-amber-500/30 dark:bg-amber-400/25"
              style={{ left: `${yellowPct}%`, width: `${Math.max(0, redPct - yellowPct)}%` }}
            />
            <div
              className="absolute inset-y-0 right-0 bg-rose-600/30 dark:bg-rose-500/25"
              style={{ left: `${redPct}%` }}
            />
            {/* Vạch mốc ngưỡng chú ý & xác minh ngay */}
            <span
              className="absolute inset-y-0 w-0.5 bg-amber-700/80 dark:bg-amber-300/80"
              style={{ left: `${yellowPct}%` }}
              title={`Ngưỡng chú ý (${yellowPct}%)`}
            />
            <span
              className="absolute inset-y-0 w-0.5 bg-rose-700/90 dark:bg-rose-300/90"
              style={{ left: `${redPct}%` }}
              title={`Ngưỡng xác minh ngay (${redPct}%)`}
            />
            {currentScorePct !== null && (
              <span
                className="absolute top-1/2 h-3 w-1.5 -translate-x-1/2 -translate-y-1/2 rounded-sm bg-cream-ink shadow dark:bg-graphite-ink"
                style={{ left: `${currentScorePct}%` }}
              />
            )}
          </div>
          <div className="flex justify-between text-[10px] text-cream-muted tabular-nums dark:text-graphite-muted">
            <span>0% · Bình thường</span>
            <span>{yellowPct}% · Có khả năng</span>
            <span>{redPct}% · Bạo lực</span>
          </div>
        </div>

        {/* 4 thanh xác suất cụ thể */}
        <div className="mt-3 grid grid-cols-2 gap-x-4 gap-y-2 sm:grid-cols-4">
          {likelihoodRows.map((row) => (
            <div key={row.key} className="space-y-1">
              <div className="flex items-center justify-between gap-1 text-[11px]">
                <span className={`font-medium ${probs?.dominant === row.key ? row.textClass : ""}`}>
                  {row.label}
                </span>
                <span className="font-semibold tabular-nums">{running ? pct(row.value) : "—"}</span>
              </div>
              <div className="h-1.5 overflow-hidden rounded-full bg-cream-canvas dark:bg-graphite-canvas">
                <div
                  className={`h-full rounded-full transition-all duration-200 ${row.barClass}`}
                  style={{ width: running ? `${Math.round(row.value * 100)}%` : "0%" }}
                />
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Mạch quan sát trực quan (Sparkline SVG thuần) */}
      <div className="rounded-lg border border-cream-border bg-cream-surface px-3 py-2 dark:border-graphite-border dark:bg-graphite-surface">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-3 text-[11px]">
            <span className="font-medium">Mạch quan sát gần nhất</span>
            <span className="flex items-center gap-1 text-emerald-800 dark:text-emerald-300">
              <span className="inline-block h-1.5 w-3 rounded-full bg-emerald-600" /> Số người
            </span>
            <span className="flex items-center gap-1 text-amber-800 dark:text-amber-300">
              <span className="inline-block h-1.5 w-3 rounded-full bg-amber-500" /> Vận động
            </span>
            <span className="flex items-center gap-1 text-rose-800 dark:text-rose-300">
              <span className="inline-block h-1.5 w-3 rounded-full bg-rose-600" /> Mức rủi ro
            </span>
          </div>
          <button
            type="button"
            className="text-[11px] underline text-cream-muted dark:text-graphite-muted"
            onClick={() => setShowTrend((v) => !v)}
          >
            {showTrend ? "Thu gọn" : "Mở biểu đồ"}
          </button>
        </div>
        {showTrend && (
          <div className="mt-2">
            {history.length < 2 ? (
              <p className="py-3 text-center text-[11px] text-cream-muted dark:text-graphite-muted">
                {running ? "Đang ghi nhận dữ liệu mạch quan sát…" : "Chưa có dữ liệu phát trực tiếp."}
              </p>
            ) : (
              <svg
                viewBox="0 0 320 56"
                preserveAspectRatio="none"
                className="h-14 w-full rounded bg-cream-canvas/70 dark:bg-graphite-canvas/70"
                role="img"
                aria-label="Biểu đồ mạch quan sát số người, mức vận động và mức rủi ro"
              >
                <line
                  x1="0"
                  y1={56 - (probs?.yellow_threshold ?? 0.52) * 52 - 2}
                  x2="320"
                  y2={56 - (probs?.yellow_threshold ?? 0.52) * 52 - 2}
                  stroke="currentColor"
                  strokeOpacity="0.2"
                  strokeDasharray="3 3"
                />
                <polyline fill="none" stroke="#059669" strokeWidth="1.6" points={peoplePoints} />
                <polyline fill="none" stroke="#d97706" strokeWidth="1.4" points={motionPoints} />
                <polyline fill="none" stroke="#e11d48" strokeWidth="1.8" points={riskPoints} />
              </svg>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
