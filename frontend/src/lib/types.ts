/**
 * TypeScript contract matching docs/API_CONTRACT.md (v2.0) 1:1 in snake_case.
 */

export type AlertLevel =
  | "NORMAL"
  | "YELLOW_WATCH"
  | "YELLOW_REVIEW"
  | "RED_CONFIRMED"
  | "PLAY_VETOED";

export type EventKind = "fight" | "bullying_corner" | "fall" | "tamper";

export type StreamSourceType = "rtsp" | "webcam" | "video_file";

export type ReviewState =
  | "pending"
  | "confirmed_violence"
  | "playful"
  | "false_positive"
  | "acknowledged";

export type ClipState = "building_async" | "ready" | "failed" | "purged";

export type TrainingJobType =
  | "download_dataset"
  | "extract_pose"
  | "train_2a_dyadgcn"
  | "train_2b_videomae_small"
  | "train_fusion"
  | "export_onnx";

export type JobStatus = "queued" | "running" | "completed" | "failed" | "stopped";

export type ComputeDevice = "auto" | "cuda" | "cpu";

export interface EventScores {
  dyad_gcn: number;
  videomae_small: number;
  fusion_score: number;
  co_walking_veto: boolean;
}

export interface EventTimestamps {
  onset_utc: string;
  sent_utc: string;
  ntp_offset_ms: number;
}

export interface EventReview {
  ack_deadline_sec: number;
  review_due_hours: number;
  review_state: ReviewState;
  training_label: string | null;
  note?: string;
}

export interface EventPrivacy {
  face_blur_method: string;
  face_blurred_ratio: number;
  keyframes: string[];
  clip_state: ClipState;
  clip_url: string | null;
  auto_purge_days: number;
}

export interface EventRecord {
  schema_version: "2.0";
  type: "event.created";
  event_id: string;
  device_id: string;
  camera_id: string;
  zone_type: string;
  level: AlertLevel;
  event_kind: EventKind;
  message: string;
  scores: EventScores;
  timestamps: EventTimestamps;
  review: EventReview;
  privacy: EventPrivacy;
  model_version: string;
}

export interface DeviceHealth {
  device: string;
  ram_used_mb: number;
  ram_total_mb: number;
  gpu_temp_c: number | null;
  uptime_sec: number;
}

export interface LiveTelemetryFrame {
  timestamp_utc: string;
  stream_running: boolean;
  source_type: StreamSourceType | null;
  fps_actual: number;
  tier_active: string;
  alert_level: AlertLevel;
  people_count: number;
  active_pairs: number;
  tamper_ok: boolean;
  device_health: DeviceHealth;
  latest_event: EventRecord | null;
}

export interface StreamStartRequest {
  source_type: StreamSourceType;
  source_uri: string;
  anonymize_faces: boolean;
  fall_channel_enabled: boolean;
}

export interface StreamStartResponse {
  stream_running: boolean;
  source_type: StreamSourceType;
  source_uri: string;
  mode: string;
}

export interface StreamStopResponse {
  stream_running: boolean;
  stopped_at_utc: string;
}

export interface SampleClipInfo {
  id: string;
  name: string;
  category: string;
  path: string;
  size_bytes: number;
}

export interface SampleListResponse {
  samples: SampleClipInfo[];
}

export interface EventReviewRequest {
  review_state: "confirmed_violence" | "playful" | "false_positive" | "acknowledged";
  note: string;
}

export interface EventReviewSummary {
  total: number;
  pending: number;
  confirmed_violence: number;
  playful: number;
  false_positive: number;
  acknowledged: number;
  feedback_file_exists: boolean;
  retention_days: number;
}

export interface DatasetSplitCounts {
  train: number;
  val: number;
  locked_test: number;
  cross_test: number;
  fall_calib: number;
}

export interface DatasetInfo {
  id: string;
  name: string;
  source: string;
  role: string;
  status: string;
  clip_count: number;
  splits: DatasetSplitCounts;
}

export interface DatasetsListResponse {
  datasets: DatasetInfo[];
  manifest_present: boolean;
  locked_test_sha256: string | null;
}

export interface TrainingJobCreatedResponse {
  job_id: string;
  job_type: TrainingJobType;
  status: JobStatus;
  created_at_utc: string;
}

export interface EpochMetric {
  epoch: number;
  train_loss: number | null;
  val_loss: number | null;
  val_f1: number | null;
  val_precision: number | null;
  val_recall: number | null;
  val_fpr: number | null;
}

export interface TrainingJobStatusResponse {
  job_id: string;
  job_type: TrainingJobType;
  status: JobStatus;
  created_at_utc: string;
  started_at_utc: string | null;
  finished_at_utc: string | null;
  progress: number;
  epoch_metrics: EpochMetric[];
  tail_logs: string[];
  checkpoint_path: string | null;
  exit_code: number | null;
}

export interface ModelArtifactInfo {
  model_id: string;
  name: string;
  kind: "onnx" | "trt" | "checkpoint";
  relative_path: string;
  size_bytes: number;
  modified_utc: string;
  active: boolean;
}

export interface BenchmarkMetricBlock {
  accuracy?: number;
  precision?: number;
  recall?: number;
  f1?: number;
  roc_auc?: number;
  fpr?: number;
  loss?: number;
  confusion_matrix?: number[][];
}

export interface ModelsListResponse {
  active_model_id: string | null;
  benchmark_available: boolean;
  models: ModelArtifactInfo[];
  benchmark: Record<string, unknown> | null;
}

export interface ModelActivateResponse {
  active_model_id: string;
  reloaded: boolean;
  message: string;
}

export interface NotificationStatusResponse {
  channels: {
    telegram: boolean;
    ntfy: boolean;
    webhook: boolean;
  };
  enabled_count: number;
  public_url_configured: boolean;
  privacy_mode: string;
}

export interface NotificationTestResponse {
  sent_count: number;
  results: Array<{
    channel: string;
    ok: boolean;
    detail: string;
  }>;
}
