"use client";

import { useUser } from "@/components/Session";
import { useLive } from "@/components/LiveProvider";
import CameraPanel from "./CameraPanel";
import { useCallback, useEffect, useState } from "react";
import { Bell, Download, Play, RefreshCw, Square } from "lucide-react";
import {
  activateTrainingModel,
  fetchEventsSummary,
  fetchNotificationStatus,
  fetchTrainingDatasets,
  fetchTrainingJob,
  fetchTrainingJobs,
  fetchTrainingModels,
  pullTrainingDatasets,
  sendTestNotification,
  startTrainingJob,
  stopTrainingJob,
} from "@/lib/api";
import type {
  BenchmarkMetricBlock,
  ComputeDevice,
  DatasetsListResponse,
  EventReviewSummary,
  ModelsListResponse,
  NotificationStatusResponse,
  TrainingJobStatusResponse,
  TrainingJobType,
} from "@/lib/types";

const JOB_STEPS: ReadonlyArray<{
  value: TrainingJobType;
  label: string;
  defaultEpochs: number;
  defaultBatch: number;
  defaultLr: number;
  usesEpochs: boolean;
}> = [
  { value: "extract_pose", label: "Trích Pose Cache (YOLO26s-pose)", defaultEpochs: 1, defaultBatch: 8, defaultLr: 0.001, usesEpochs: false },
  { value: "train_2a_dyadgcn", label: "Huấn luyện 2A (DyadGCN-Lite)", defaultEpochs: 30, defaultBatch: 32, defaultLr: 0.001, usesEpochs: true },
  { value: "train_2b_videomae_small", label: "Huấn luyện 2B (VideoMAE-v2-Small)", defaultEpochs: 15, defaultBatch: 4, defaultLr: 0.0001, usesEpochs: true },
  { value: "train_fusion", label: "Khớp Fusion & Chấm Test", defaultEpochs: 1, defaultBatch: 4, defaultLr: 0.0001, usesEpochs: false },
  { value: "export_onnx", label: "Xuất 4 ONNX & Parity", defaultEpochs: 1, defaultBatch: 1, defaultLr: 0.0001, usesEpochs: false },
];

const JOB_STATUS_LABELS: Record<string, string> = {
  queued: "Đang xếp hàng",
  running: "Đang chạy",
  completed: "Hoàn tất",
  failed: "Thất bại",
  stopped: "Đã dừng",
};

function fmtPct(v?: number | null): string {
  if (typeof v !== "number" || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(2)}%`;
}

function fmtNum(v?: number | null, digits = 4): string {
  if (typeof v !== "number" || Number.isNaN(v)) return "—";
  return v.toFixed(digits);
}

function fmtBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

function extractBenchmarkRows(
  benchmark: Record<string, unknown> | null
): Array<{ name: string; metrics: BenchmarkMetricBlock }> {
  if (!benchmark) return [];
  const rows: Array<{ name: string; metrics: BenchmarkMetricBlock }> = [];
  for (const [splitKey, splitVal] of Object.entries(benchmark)) {
    if (!splitVal || typeof splitVal !== "object" || Array.isArray(splitVal)) continue;
    const obj = splitVal as Record<string, unknown>;
    if ("f1" in obj || "precision" in obj || "recall" in obj || "accuracy" in obj) {
      rows.push({ name: splitKey, metrics: obj as BenchmarkMetricBlock });
    } else {
      for (const [subKey, subVal] of Object.entries(obj)) {
        if (subVal && typeof subVal === "object" && !Array.isArray(subVal)) {
          const subObj = subVal as Record<string, unknown>;
          if ("f1" in subObj || "precision" in subObj || "recall" in subObj || "accuracy" in subObj) {
            rows.push({ name: `${splitKey} / ${subKey}`, metrics: subObj as BenchmarkMetricBlock });
          }
        }
      }
    }
  }
  return rows;
}

export function TrainingStudio() {
  const [datasetsData, setDatasetsData] = useState<DatasetsListResponse | null>(null);
  const { capabilities } = useUser();
  const [available, setCanTrain] = useState(false);
  const canTrain = available && capabilities?.train;
  const [modelsData, setModelsData] = useState<ModelsListResponse | null>(null);
  const [reviewSummary, setReviewSummary] = useState<EventReviewSummary | null>(null);
  const [notifStatus, setNotifStatus] = useState<NotificationStatusResponse | null>(null);
  const [notifBusy, setNotifBusy] = useState(false);
  const { telemetry, connected: wsConnected } = useLive();

  const [jobType, setJobType] = useState<TrainingJobType>("train_2a_dyadgcn");
  const [epochs, setEpochs] = useState(30);
  const [batchSize, setBatchSize] = useState(32);
  const [lr, setLr] = useState(0.001);
  const [device, setDevice] = useState<ComputeDevice>("auto");

  const [activeJob, setActiveJob] = useState<TrainingJobStatusResponse | null>(null);
  const [fpsHistory, setFpsHistory] = useState<number[]>([]);
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);

  useEffect(() => {
    if (!wsConnected || !telemetry?.stream_running) {
      setFpsHistory([]);
      return;
    }
    setFpsHistory((prev) => {
      const next = [...prev, telemetry.fps_actual ?? 0];
      return next.length > 80 ? next.slice(next.length - 80) : next;
    });
  }, [wsConnected, telemetry?.stream_running, telemetry?.timestamp_utc, telemetry?.fps_actual]);

  const refreshAll = useCallback(async () => {
    try {
      const [ds, md] = await Promise.all([fetchTrainingDatasets(), fetchTrainingModels()]);
      setDatasetsData(ds);
      setModelsData(md);
      const [jobs, revSum, nStatus] = await Promise.all([
        fetchTrainingJobs().catch(() => []),
        fetchEventsSummary().catch(() => null),
        fetchNotificationStatus().catch(() => null),
      ]);
      setReviewSummary(revSum);
      setNotifStatus(nStatus);
      if (jobs.length > 0) {
        setActiveJob((prev) => prev ?? jobs[0]);
      }
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : "Không thể tải dữ liệu huấn luyện.");
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  useEffect(() => {
    if (!activeJob || !["queued", "running"].includes(activeJob.status)) return;
    const timer = setInterval(async () => {
      try {
        const updated = await fetchTrainingJob(activeJob.job_id);
        setActiveJob(updated);
        if (!["queued", "running"].includes(updated.status)) {
          void refreshAll();
        }
      } catch {
        // keep polling cleanly
      }
    }, 1500);
    return () => clearInterval(timer);
  }, [activeJob, refreshAll]);

  const handlePullDataset = async (id: string) => {
    setBusy(true);
    setFeedback(null);
    try {
      const created = await pullTrainingDatasets([id]);
      const st = await fetchTrainingJob(created.job_id);
      setActiveJob(st);
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : "Không thể tải bộ dữ liệu.");
    } finally {
      setBusy(false);
    }
  };

  const handleStartJob = async () => {
    setBusy(true);
    setFeedback(null);
    try {
      const created = await startTrainingJob({
        job_type: jobType,
        epochs,
        batch_size: batchSize,
        lr,
        device,
      });
      const st = await fetchTrainingJob(created.job_id);
      setActiveJob(st);
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : "Không thể khởi chạy tiến trình.");
    } finally {
      setBusy(false);
    }
  };

  const handleStopJob = async () => {
    if (!activeJob) return;
    setBusy(true);
    try {
      const st = await stopTrainingJob(activeJob.job_id);
      setActiveJob(st);
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : "Không thể dừng tiến trình.");
    } finally {
      setBusy(false);
    }
  };

  const handleActivateModel = async (modelId: string) => {
    setBusy(true);
    setFeedback(null);
    try {
      const res = await activateTrainingModel(modelId);
      setFeedback(res.message);
      await refreshAll();
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : "Không thể kích hoạt model.");
    } finally {
      setBusy(false);
    }
  };

  const handleSelectJobType = (nextType: TrainingJobType) => {
    setJobType(nextType);
    const meta = JOB_STEPS.find((s) => s.value === nextType);
    if (meta) {
      setEpochs(meta.defaultEpochs);
      setBatchSize(meta.defaultBatch);
      setLr(meta.defaultLr);
    }
  };

  const benchmarkRows = extractBenchmarkRows(modelsData?.benchmark ?? null);
  const isJobActive = Boolean(activeJob && ["queued", "running"].includes(activeJob.status));
  const currentStepMeta = JOB_STEPS.find((s) => s.value === jobType);

  return (
    <div className="max-w-[1440px] mx-auto px-6 py-6 space-y-6">
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-cream-border dark:border-graphite-border pb-4">
        <h1 className="text-xl font-semibold tracking-tight">Dạy camera</h1>
        <button
          type="button"
          onClick={() => void refreshAll()}
          className="h-9 px-3 rounded-lg border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface text-xs font-medium inline-flex items-center gap-1.5"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          <span>Cập nhật</span>
        </button>
      </header>

      <CameraPanel onCapability={setCanTrain} running={wsConnected ? telemetry?.stream_running : undefined} />
      <details className="space-y-5">
        <summary className="cursor-pointer font-semibold">Nâng cao · Thiết bị, dữ liệu và huấn luyện</summary>
      {/* Bảng đồng hồ kỹ thuật thời gian thực (Live Telemetry HUD) */}
      <section className="space-y-3">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <div className="rounded-xl border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface px-4 py-3">
            <p className="text-xs text-cream-muted dark:text-graphite-muted">FPS thực đo / mục tiêu</p>
            <p className="text-sm font-semibold mt-1 tabular-nums">
              {telemetry
                ? `${telemetry.fps_actual.toFixed(1)} / ${(telemetry.target_fps ?? 12).toFixed(0)} FPS`
                : "—"}
            </p>
            <p className="text-[11px] text-cream-muted dark:text-graphite-muted mt-0.5 tabular-nums">
              {telemetry ? `Độ trễ: ${(telemetry.frame_latency_ms ?? 0).toFixed(1)} ms/khung` : wsConnected ? "Đã kết nối" : "Mất kết nối"}
            </p>
          </div>
          <div className="rounded-xl border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface px-4 py-3">
            <p className="text-xs text-cream-muted dark:text-graphite-muted">Tầng chạy & Quan sát</p>
            <p className="text-sm font-semibold mt-1 truncate">
              {telemetry ? telemetry.tier_active : "—"}
            </p>
            <p className="text-[11px] text-cream-muted dark:text-graphite-muted mt-0.5 tabular-nums">
              {telemetry
                ? `${telemetry.people_count} người · ${telemetry.active_pairs} cặp · ${telemetry.faces_blurred_count ?? 0} mặt che`
                : "—"}
            </p>
          </div>
          <div className="rounded-xl border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface px-4 py-3">
            <p className="text-xs text-cream-muted dark:text-graphite-muted">RAM hệ thống</p>
            <p className="text-sm font-semibold mt-1 tabular-nums">
              {telemetry
                ? `${telemetry.device_health.ram_used_mb} / ${telemetry.device_health.ram_total_mb} MB`
                : "—"}
            </p>
            {telemetry && telemetry.device_health.ram_total_mb > 0 && (
              <div className="mt-1.5 h-1.5 rounded-full bg-cream-canvas dark:bg-graphite-canvas overflow-hidden">
                <div
                  className="h-full bg-cream-ink/70 dark:bg-graphite-ink/70"
                  style={{
                    width: `${Math.min(
                      100,
                      Math.round((telemetry.device_health.ram_used_mb / telemetry.device_health.ram_total_mb) * 100)
                    )}%`,
                  }}
                />
              </div>
            )}
          </div>
          <div className="rounded-xl border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface px-4 py-3">
            <p className="text-xs text-cream-muted dark:text-graphite-muted">Nhiệt độ GPU / SoC</p>
            <p className="text-sm font-semibold mt-1 tabular-nums">
              {telemetry?.device_health.gpu_temp_c != null
                ? `${telemetry.device_health.gpu_temp_c.toFixed(1)} °C`
                : "—"}
            </p>
            <p className="text-[11px] text-cream-muted dark:text-graphite-muted mt-0.5 tabular-nums">
              {telemetry?.behavior_probs
                ? `Bạo lực ${Math.round(telemetry.behavior_probs.violence * 100)}% · Có KN ${Math.round(telemetry.behavior_probs.possible * 100)}% · Đùa ${Math.round(telemetry.behavior_probs.playful * 100)}%`
                : wsConnected ? "Đang chờ luồng phát" : "Mất kết nối"}
            </p>
          </div>
        </div>
        {fpsHistory.length >= 2 && (
          <div className="rounded-xl border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface px-4 py-2.5">
            <div className="flex items-center justify-between text-[11px] text-cream-muted dark:text-graphite-muted mb-1">
              <span>Biểu đồ FPS thời gian thực (mốc nét đứt 12 FPS)</span>
              <span className="tabular-nums">
                {telemetry?.top_fusion_score != null
                  ? `Fusion score: ${(telemetry.top_fusion_score * 100).toFixed(1)}%`
                  : "Chưa có điểm cặp"}
              </span>
            </div>
            <svg viewBox="0 0 320 44" preserveAspectRatio="none" className="w-full h-11 rounded bg-cream-canvas/60 dark:bg-graphite-canvas/60">
              <line x1="0" y1={44 - (12 / 15) * 40 - 2} x2="320" y2={44 - (12 / 15) * 40 - 2} stroke="currentColor" strokeOpacity="0.25" strokeDasharray="3 3" />
              <polyline
                fill="none"
                stroke="#0284c7"
                strokeWidth="1.6"
                points={fpsHistory
                  .map((v, i) => {
                    const x = (i / (fpsHistory.length - 1)) * 320;
                    const y = 44 - Math.min(1, Math.max(0, v / 15)) * 40 - 2;
                    return `${x.toFixed(1)},${y.toFixed(1)}`;
                  })
                  .join(" ")}
              />
            </svg>
          </div>
        )}
      </section>

      {feedback && (
        <div className="rounded-lg border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface px-4 py-2.5 text-xs">
          {feedback}
        </div>
      )}

      {/* Bảng 6 bộ CCTV */}
      <section className="rounded-xl border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface overflow-hidden">
        <div className="px-4 py-3 border-b border-cream-border dark:border-graphite-border flex items-center justify-between">
          <h2 className="text-sm font-semibold">6 Bộ Dữ Liệu CCTV Sạch</h2>
          <span className="text-xs text-cream-muted dark:text-graphite-muted">
            {datasetsData?.audit_status === "verified" ? "Đã kiểm tra · Không trùng giữa các tập" :
              datasetsData?.audit_status === "overlap" ? "Có dữ liệu trùng giữa các tập" : "Chưa xác minh"}
          </span>
        </div>
        <div tabIndex={0} className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead className="border-b border-cream-border dark:border-graphite-border text-left text-cream-muted dark:text-graphite-muted">
              <tr>
                <th className="py-2.5 px-4 font-medium">Dataset</th>
                <th className="py-2.5 px-4 font-medium">Trạng thái</th>
                <th className="py-2.5 px-4 font-medium text-right">Tổng clip</th>
                <th className="py-2.5 px-4 font-medium text-right">Train</th>
                <th className="py-2.5 px-4 font-medium text-right">Val</th>
                <th className="py-2.5 px-4 font-medium text-right">Locked Test</th>
                <th className="py-2.5 px-4 font-medium text-right">Cross / Fall</th>
                <th className="py-2.5 px-4 font-medium text-right">Tác vụ</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-cream-border dark:divide-graphite-border">
              {(datasetsData?.datasets ?? []).map((ds) => (
                <tr key={ds.id}>
                  <td className="py-2.5 px-4 font-medium">{ds.name}</td>
                  <td className="py-2.5 px-4">{ds.status}</td>
                  <td className="py-2.5 px-4 text-right">{ds.clip_count}</td>
                  <td className="py-2.5 px-4 text-right">{ds.splits.train}</td>
                  <td className="py-2.5 px-4 text-right">{ds.splits.val}</td>
                  <td className="py-2.5 px-4 text-right">{ds.splits.locked_test}</td>
                  <td className="py-2.5 px-4 text-right">
                    {ds.splits.cross_test + ds.splits.fall_calib}
                  </td>
                  <td className="py-2.5 px-4 text-right">
                    <button
                      type="button"
                      disabled={busy || !canTrain}
                      onClick={() => void handlePullDataset(ds.id)}
                      className="px-2.5 py-1 rounded-md border border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas inline-flex items-center gap-1 disabled:opacity-50"
                    >
                      <Download className="w-3 h-3" />
                      <span>Tải</span>
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Điều khiển chạy huấn luyện */}
      <section className="rounded-xl border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold">Điều Khiển Huấn Luyện</h2>
          {reviewSummary && (
            <span className="text-xs text-cream-muted dark:text-graphite-muted">
              Nhãn giám thị cục bộ: Xác nhận {reviewSummary.confirmed_violence} · Đùa giỡn{" "}
              {reviewSummary.playful} · Báo nhầm {reviewSummary.false_positive}
            </span>
          )}
        </div>
        <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
          <div className="md:col-span-4 space-y-1">
            <label htmlFor="job-Bước" className="block text-xs text-cream-muted dark:text-graphite-muted">Bước</label>
            <select id="job-Bước"
              value={jobType}
              disabled={isJobActive}
              onChange={(e) => handleSelectJobType(e.target.value as TrainingJobType)}
              className="w-full h-9 rounded-lg border border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas px-2.5 text-xs disabled:opacity-60"
            >
              {JOB_STEPS.map((s) => (
                <option key={s.value} value={s.value}>
                  {s.label}
                </option>
              ))}
            </select>
          </div>
          <div className="md:col-span-2 space-y-1">
            <label htmlFor="job-Epochs" className="block text-xs text-cream-muted dark:text-graphite-muted">Epochs</label>
            <input id="job-Epochs"
              type="number"
              min={1}
              max={200}
              disabled={isJobActive || !currentStepMeta?.usesEpochs}
              value={epochs}
              onChange={(e) => setEpochs(Math.max(1, Number(e.target.value) || 1))}
              className="w-full h-9 rounded-lg border border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas px-2.5 text-xs disabled:opacity-50"
            />
          </div>
          <div className="md:col-span-2 space-y-1">
            <label htmlFor="job-Batch" className="block text-xs text-cream-muted dark:text-graphite-muted">Batch</label>
            <input id="job-Batch"
              type="number"
              min={1}
              max={128}
              disabled={isJobActive}
              value={batchSize}
              onChange={(e) => setBatchSize(Math.max(1, Number(e.target.value) || 1))}
              className="w-full h-9 rounded-lg border border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas px-2.5 text-xs disabled:opacity-50"
            />
          </div>
          <div className="md:col-span-2 space-y-1">
            <label htmlFor="job-Device" className="block text-xs text-cream-muted dark:text-graphite-muted">Device</label>
            <select id="job-Device"
              value={device}
              disabled={isJobActive}
              onChange={(e) => setDevice(e.target.value as ComputeDevice)}
              className="w-full h-9 rounded-lg border border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas px-2.5 text-xs disabled:opacity-50"
            >
              <option value="auto">auto</option>
              <option value="cuda">cuda</option>
              <option value="cpu">cpu</option>
            </select>
          </div>
          <div className="md:col-span-2 flex gap-2">
            <button
              type="button"
              disabled={busy || isJobActive || !canTrain}
              onClick={() => void handleStartJob()}
              className="flex-1 h-9 rounded-lg bg-cream-ink text-cream-surface dark:bg-graphite-ink dark:text-graphite-canvas text-xs font-medium inline-flex items-center justify-center gap-1 disabled:opacity-50"
            >
              <Play className="w-3 h-3" />
              <span>{isJobActive ? "Đang chạy" : "Chạy"}</span>
            </button>
            <button
              type="button"
              disabled={busy || !isJobActive}
              onClick={() => void handleStopJob()}
              title="Dừng tiến trình đang chạy"
              className="h-9 px-3 rounded-lg border border-rose-700/40 bg-rose-900/10 text-rose-900 dark:bg-rose-500/20 dark:text-rose-200 text-xs font-medium inline-flex items-center justify-center disabled:opacity-40"
            >
              <Square className="w-3 h-3" />
            </button>
          </div>
        </div>

        {activeJob && (
          <div className="space-y-3 pt-2 border-t border-cream-border dark:border-graphite-border">
            <div className="flex items-center justify-between text-xs">
              <span>
                {activeJob.job_id} · {JOB_STATUS_LABELS[activeJob.status] ?? activeJob.status}
                {activeJob.exit_code !== null ? ` (exit ${activeJob.exit_code})` : ""}
              </span>
              <span>{Math.round(activeJob.progress * 100)}%</span>
            </div>
            <div className="h-2 rounded-full bg-cream-canvas dark:bg-graphite-canvas overflow-hidden">
              <div
                className="h-full bg-cream-ink dark:bg-graphite-ink transition-all"
                style={{ width: `${Math.round(activeJob.progress * 100)}%` }}
              />
            </div>

            {activeJob.epoch_metrics.length > 0 && (
              <div tabIndex={0} className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead className="text-left text-cream-muted dark:text-graphite-muted border-b border-cream-border dark:border-graphite-border">
                    <tr>
                      <th className="py-1.5 pr-3">Epoch</th>
                      <th className="py-1.5 pr-3">Train Loss</th>
                      <th className="py-1.5 pr-3">Val Loss</th>
                      <th className="py-1.5 pr-3">Val F1</th>
                      <th className="py-1.5 pr-3">Precision</th>
                      <th className="py-1.5 pr-3">Recall</th>
                      <th className="py-1.5">FPR</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeJob.epoch_metrics.slice(-8).map((m) => (
                      <tr key={m.epoch}>
                        <td className="py-1 pr-3">{m.epoch}</td>
                        <td className="py-1 pr-3">{fmtNum(m.train_loss)}</td>
                        <td className="py-1 pr-3">{fmtNum(m.val_loss)}</td>
                        <td className="py-1 pr-3">{fmtPct(m.val_f1)}</td>
                        <td className="py-1 pr-3">{fmtPct(m.val_precision)}</td>
                        <td className="py-1 pr-3">{fmtPct(m.val_recall)}</td>
                        <td className="py-1">{fmtPct(m.val_fpr)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <pre tabIndex={0} className="rounded-lg border border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas p-3 text-[11px] max-h-40 overflow-y-auto whitespace-pre-wrap">
              {activeJob.tail_logs.slice(-20).join("\n") || "Chưa có log."}
            </pre>
          </div>
        )}
      </section>

      {/* Kết quả kiểm định & Danh sách Model */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-7 rounded-xl border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface overflow-hidden">
          <div className="px-4 py-3 border-b border-cream-border dark:border-graphite-border">
            <h2 className="text-sm font-semibold">Chỉ Số Kiểm Định (Benchmark Thực Đo)</h2>
          </div>
          {!modelsData?.benchmark_available || benchmarkRows.length === 0 ? (
            <div className="py-12 text-center text-sm text-cream-muted dark:text-graphite-muted">
              Chưa có số liệu đo
            </div>
          ) : (
            <div tabIndex={0} className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead className="border-b border-cream-border dark:border-graphite-border text-left text-cream-muted dark:text-graphite-muted">
                  <tr>
                    <th className="py-2.5 px-4">Tập / Nhánh</th>
                    <th className="py-2.5 px-3 text-right">Dương / Âm</th>
                    <th className="py-2.5 px-3 text-right">F1</th>
                    <th className="py-2.5 px-3 text-right">Precision</th>
                    <th className="py-2.5 px-3 text-right">Recall</th>
                    <th className="py-2.5 px-3 text-right">FPR</th>
                    <th className="py-2.5 px-3 text-right">ROC-AUC</th>
                    <th className="py-2.5 px-4 text-right">CM [TN,FP / FN,TP]</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-cream-border dark:divide-graphite-border">
                  {benchmarkRows.map(({ name, metrics }) => {
                    const cm = metrics.confusion_matrix;
                    const valid = Array.isArray(cm) && cm.length === 2 && cm.every(row =>
                      Array.isArray(row) && row.length === 2 && row.every(n => Number.isSafeInteger(n) && n >= 0));
                    const neg = valid ? cm![0][0] + cm![0][1] : 0;
                    const pos = valid ? cm![1][0] + cm![1][1] : 0;
                    const predicted = valid ? cm![0][1] + cm![1][1] : 0;
                    const available = valid && (metrics.samples == null || metrics.samples === pos + neg);
                    const missing = "Không đủ dữ liệu";
                    const cmText = valid ? "[" + cm![0].join(",") + " / " + cm![1].join(",") + "]" : "—";
                    return (
                      <tr key={name}>
                        <td className="py-2.5 px-4 font-medium">{name}</td>
                        <td className="py-2.5 px-3 text-right">{available ? pos + " / " + neg : "—"}</td>
                        <td className="py-2.5 px-3 text-right">{available && pos + predicted > 0 ? fmtPct(metrics.f1) : missing}</td>
                        <td className="py-2.5 px-3 text-right">{available && predicted > 0 ? fmtPct(metrics.precision) : missing}</td>
                        <td className="py-2.5 px-3 text-right">{available && pos > 0 ? fmtPct(metrics.recall) : missing}</td>
                        <td className="py-2.5 px-3 text-right">{available && neg > 0 ? fmtPct(metrics.fpr) : missing}</td>
                        <td className="py-2.5 px-3 text-right">{available && pos > 0 && neg > 0 ? fmtNum(metrics.roc_auc) : missing}</td>
                        <td className="py-2.5 px-4 text-right font-mono">{cmText}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="lg:col-span-5 rounded-xl border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface overflow-hidden">
          <div className="px-4 py-3 border-b border-cream-border dark:border-graphite-border flex items-center justify-between">
            <h2 className="text-sm font-semibold">Model Cục Bộ</h2>
            <span className="text-xs text-cream-muted dark:text-graphite-muted">
              Active: {modelsData?.active_model_id ?? "—"}
            </span>
          </div>
          <div className="flex gap-2 px-3 py-2 flex-wrap">
            {[["dual_stream_onnx","Bộ nhận diện đầy đủ"],["pose_fallback","Thử tư thế"],["motion_fallback","Thử chuyển động"]].map(([id,label])=>
              <button key={id} className="cw-button" disabled={busy||telemetry?.stream_running||id===modelsData?.active_model_id||(!canTrain&&id!=="dual_stream_onnx")} onClick={()=>handleActivateModel(id)}>{label}</button>)}
          </div>
          {!modelsData || modelsData.models.length === 0 ? (
            <div className="py-12 text-center text-sm text-cream-muted dark:text-graphite-muted">
              Chưa có tệp model cục bộ
            </div>
          ) : (
            <div className="divide-y divide-cream-border dark:divide-graphite-border">
              {modelsData.models.map((m) => (
                <div
                  key={m.model_id}
                  className="px-4 py-2.5 flex items-center justify-between gap-2 text-xs"
                >
                  <div className="min-w-0">
                    <p className="font-medium truncate">{m.name}</p>
                    <p className="text-cream-muted dark:text-graphite-muted">
                      {m.kind.toUpperCase()} · {fmtBytes(m.size_bytes)}
                    </p>
                  </div>
                  <span className="cw-muted">Thành phần</span>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
      <section className="rounded-xl border border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <Bell className="w-4 h-4" />
            <h2 className="text-sm font-semibold">Kênh Đẩy Cảnh Báo Thiết Bị (LAN ntfy / Telegram / Webhook)</h2>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs text-cream-muted dark:text-graphite-muted">
            <span>
              ntfy LAN · <strong>{notifStatus?.channels.ntfy ? "Đã cấu hình" : "Chưa cấu hình"}</strong>
            </span>
            <span>·</span>
            <span>
              Telegram: <strong>{notifStatus?.channels.telegram ? "Đã bật" : "Tắt"}</strong>
            </span>
            <span>·</span>
            <span>
              Webhook: <strong>{notifStatus?.channels.webhook ? "Đã bật" : "Tắt"}</strong>
            </span>
            <span>·</span>
            <span>
              Link LAN: <strong>{notifStatus?.public_url_configured ? "Sẵn sàng" : "Chưa đặt"}</strong>
            </span>
          </div>
        </div>
        {capabilities?.test_notification ? <button
          type="button"
          disabled={notifBusy || !notifStatus || notifStatus.enabled_count === 0}
          onClick={async () => {
            setNotifBusy(true);
            setFeedback(null);
            try {
              const res = await sendTestNotification();
              if (res.sent_count === 0) {
                setFeedback("Chưa có kênh đẩy cảnh báo nào được bật trong /etc/childwatch/childwatch.env.");
              } else {
                const summaryText = res.results
                  .map((r) => `${r.channel}: ${r.ok ? "OK" : r.detail}`)
                  .join(" | ");
                setFeedback(`Kết quả gửi tin nhắn thử — ${summaryText}`);
              }
            } catch (err) {
              setFeedback(err instanceof Error ? err.message : "Không thể gửi tin nhắn thử.");
            } finally {
              setNotifBusy(false);
            }
          }}
          className="h-9 px-3.5 rounded-lg border border-cream-border dark:border-graphite-border bg-cream-canvas dark:bg-graphite-canvas text-xs font-medium inline-flex items-center gap-1.5 disabled:opacity-50"
        >
          <Bell className="w-3.5 h-3.5" />
          <span>{notifBusy ? "Đang gửi..." : "Gửi tin nhắn thử"}</span>
        </button> : <p className="cw-muted">Kỹ thuật viên có thể thử kênh nội bộ bằng tin văn bản riêng. Chế độ im lặng chỉ gửi sự cố thiết bị.</p>}
      </section>
      </details>
    </div>
  );
}
