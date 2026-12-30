/**
 * TypeScript contract matching docs/API_CONTRACT.md (v2.0) 1:1 in snake_case.
 */

export type AlertLevel =
  | "NORMAL"
  | "YELLOW_WATCH"
  | "YELLOW_REVIEW"
  | "RED_CONFIRMED"
  | "PLAY_VETOED";

export type EventKind = "fight" | "bullying_corner" | "fall" | "tamper" | "restricted_entry";

export type StreamSourceType = "rtsp" | "webcam" | "video_file";

export type ReviewState =
  | "pending"
  | "confirmed_violence"
  | "confirmed_entry"
  | "playful"
  | "false_positive"
  | "uncertain"
  | "acknowledged";

export type IncidentKind = Exclude<EventKind, "tamper" | "restricted_entry">;
export type ClipState = "building_async" | "ready" | "partial" | "failed" | "purged";

export type TrainingJobType =
  | "download_dataset"
  | "extract_pose"
  | "train_2a_dyadgcn"
  | "train_2b_videomae_small"
  | "train_fusion"
  | "export_onnx";

export type JobStatus = "queued" | "running" | "completed" | "failed" | "stopped";

export type ComputeDevice = "auto" | "cuda" | "cpu";

export type SceneState =
  | "idle"
  | "hibernate"
  | "monitoring"
  | "watching_pairs"
  | "verifying_behavior"
  | "alerting"
  | "signal_warning";

export type FrameFitMode = "native_16_9" | "letterbox" | "cropped_16_9";

export interface BehaviorLikelihood {
  violence: number;
  possible: number;
  playful: number;
  normal: number;
  yellow_threshold: number;
  red_threshold: number;
  dominant: "normal" | "playful" | "possible" | "violence";
}

export interface EventScores {
  dyad_gcn: number;
  videomae_small: number;
  fusion_score: number;
  co_walking_veto: boolean;
}

export interface EventTimestamps {
  onset_utc: string;
  sent_utc: string;
  ntp_offset_ms: number | null;
}

export interface EventReview {
  ack_deadline_sec: number;
  review_due_hours: number;
  review_state: ReviewState;
  ack_by: string | null;
  ack_at_utc: string | null;
  reviewed_by: string | null;
  reviewed_at_utc: string | null;
  related_by: string | null;
  verified_kind: IncidentKind | null;
  overdue: boolean;
  escalated: boolean;
  training_label: string | null;
  note?: string;
}

export interface EventPrivacy {
  face_blur_method: string;
  face_blurred_ratio: number;
  keyframes: string[];
  clip_state: ClipState;
  clip_duration_sec: number | null;
  protected_media: boolean;
  clip_policy: "legacy_6" | "violence_8_7";
  clip_before_sec: number | null;
  clip_after_sec: number | null;
  clip_start_utc: string | null;
  clip_end_utc: string | null;
  clip_gaps_sec: [number, number][];
  clip_reason?: string | null;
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
  zone: {id:string; name:string; count:number; unknown_entry:boolean; exited_utc:string|null} | null;
  linked_ids: string[];
  level: AlertLevel;
  event_kind: EventKind;
  shadow_mode: boolean;
  is_demo: boolean;
  origin: "camera" | "manual";
  environment: string;
  learning_hint?: string | null;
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
  last_frame_utc: string | null;
  shadow_mode: boolean;
  stream_running: boolean;
  source_type: StreamSourceType | null;
  fps_actual: number;
  target_fps: number;
  frame_latency_ms: number;
  tier_active: string;
  alert_level: AlertLevel;
  scene_state: SceneState;
  people_count: number;
  active_pairs: number;
  faces_blurred_count: number;
  motion_level: number;
  top_fusion_score: number | null;
  behavior_probs: BehaviorLikelihood | null;
  source_position_sec: number | null;
  source_duration_sec: number | null;
  frame_fit_mode: FrameFitMode;
  tamper_ok: boolean;
  anonymize_faces: boolean;
  show_overlay: boolean;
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

export interface StreamPrivacyResponse {
  anonymize_faces: boolean;
  show_overlay: boolean;
  stream_running: boolean;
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
  review_state: Exclude<ReviewState, "pending">;
  note: string;
  verified_kind?: IncidentKind;
  related?: boolean;
}

export interface EventReviewSummary {
  total: number;
  pending: number;
  confirmed_violence: number;
  confirmed_entry: number;
  playful: number;
  false_positive: number;
  acknowledged: number;
  uncertain: number;
  feedback_file_exists: boolean;
  retention_days: number;
}

export type Role = "admin" | "board" | "operator";
export interface User {
  username: string;
  role: Role;
  enabled: boolean;
  camera_access: boolean;
  clear_live?: boolean;
  mfa: boolean;
}
export interface Capabilities {
  upload_video: boolean;
  test_notification: boolean;
  train: boolean;
}
export type LanRoute = "personal" | "desk" | "missing" | "none";
export interface DutyChannels {
  desk: boolean;
  channels: Record<string, { route: LanRoute; group: number }>;
}
export interface PendingAlert {
  event_id: string;
  event_kind: EventKind;
  onset_utc: string;
  zone_name: string | null;
}
export interface SessionInfo {
  capabilities: Capabilities;
  lan_route: LanRoute;
  user: User | null;
  mode: "demo" | "accounts" | "token";
}
export interface UserChange extends Omit<User, "mfa"> {
  password?: string;
  totp_secret?: string;
}
export interface AuditLog {
  valid: boolean;
  entries: { at_utc: string; actor: string; action: string; target: string; result: string }[];
}
export interface Duty {
  id: number;
  starts_at: string;
  ends_at: string;
  primary: string;
  backup: string;
}
export interface DailyReport {
  day: string;
  total: number;
  red: number;
  yellow: number;
  confirmed_violence: number;
  playful: number;
  false_positive: number;
  pending: number;
  missed: number;
  overdue: number;
  acked_in_time: number;
  ack_due: number;
  waiting_ack: number;
  limited: number;
  offline_sec: number;
  observed_sec: number;
}
export interface Report {
  zones: {name:string; total:number; confirmed:number; false_positive:number; mean_ack_sec:number|null; linked:number}[];
  waiting_delivery: number;
  last_attempt_utc: string | null;
  days: number;
  rows: DailyReport[];
  shadow_days: number;
  shadow_mode: boolean;
  model_version: string;
}
export interface EventHistoryEntry {
  at_utc: string;
  actor: string;
  action: string;
  detail: string;
}
export interface EventFilters {
  report?: boolean;
  level?: AlertLevel;
  state?: ReviewState | "open" | "closed" | "overdue";
  kind?: EventKind;
  origin?: EventRecord["origin"];
  start?: string;
  end?: string;
}
export interface EventsPage {
  items: EventRecord[];
  total: number;
  open_count: number;
  closed_count: number;
  summary: EventReviewSummary;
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
  audit_status: "verified" | "overlap" | "unknown";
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
  samples?: number;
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
