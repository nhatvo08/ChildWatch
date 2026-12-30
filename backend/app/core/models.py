"""Pydantic v2 API schemas for ChildWatch (Full Config A — API_CONTRACT v2.0).

All JSON field names strictly follow snake_case 1:1 with docs/API_CONTRACT.md.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

AlertLevel = Literal[
    "NORMAL",
    "YELLOW_WATCH",
    "YELLOW_REVIEW",
    "RED_CONFIRMED",
    "PLAY_VETOED",
]

EventKind = Literal["fight", "bullying_corner", "fall", "tamper", "restricted_entry"]

StreamSourceType = Literal["rtsp", "webcam", "video_file"]

ReviewState = Literal[
    "pending",
    "confirmed_violence", "confirmed_entry",
    "playful",
    "false_positive",
    "acknowledged",
    "uncertain",
]

ClipState = Literal["building_async", "ready", "partial", "failed", "purged"]

TrainingJobType = Literal[
    "download_dataset",
    "extract_pose",
    "train_2a_dyadgcn",
    "train_2b_videomae_small",
    "train_fusion",
    "export_onnx",
]

JobStatus = Literal["queued", "running", "completed", "failed", "stopped"]

ComputeDevice = Literal["auto", "cuda", "cpu"]

SceneState = Literal[
    "idle",
    "hibernate",
    "monitoring",
    "watching_pairs",
    "verifying_behavior",
    "alerting",
    "signal_warning",
]

FrameFitMode = Literal["native_16_9", "letterbox", "cropped_16_9"]


# ---------------------------------------------------------------------------
# Schema 1: event.created (v2.0)
# ---------------------------------------------------------------------------
class EventScores(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dyad_gcn: float = Field(ge=0.0, le=1.0)
    videomae_small: float = Field(ge=0.0, le=1.0)
    fusion_score: float = Field(ge=0.0, le=1.0)
    co_walking_veto: bool = False


class EventTimestamps(BaseModel):
    model_config = ConfigDict(extra="forbid")

    onset_utc: str
    sent_utc: str
    ntp_offset_ms: int | None = None


class EventReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ack_deadline_sec: int = 60
    review_due_hours: int = 24
    review_state: ReviewState = "pending"
    training_label: str | None = None
    note: str = ""
    ack_by: str | None = None
    ack_at_utc: str | None = None
    reviewed_by: str | None = None
    reviewed_at_utc: str | None = None
    verified_kind: EventKind | None = None
    overdue: bool = False
    escalated: bool = False
    related_by: str | None = None


class EventPrivacy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    face_blur_method: str = "YUNET_MIT_UNION_POSE_HEAD"
    face_blurred_ratio: float = Field(ge=0.0, le=1.0)
    keyframes: list[str] = Field(default_factory=list)
    clip_state: ClipState = "building_async"
    clip_url: str | None = None
    clip_duration_sec: float | None = None
    protected_media: bool = False
    clip_policy: Literal["legacy_6", "violence_8_7"] = "legacy_6"
    clip_before_sec: float | None = None
    clip_after_sec: float | None = None
    clip_start_utc: str | None = None
    clip_end_utc: str | None = None
    clip_gaps_sec: list[tuple[float, float]] = Field(default_factory=list)
    clip_reason: str | None = None
    auto_purge_days: int = 30


class ZoneVisit(BaseModel):
    id: str
    name: str
    count: int = Field(ge=0)
    unknown_entry: bool
    exited_utc: str | None = None


class EventRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["2.0"] = "2.0"
    type: Literal["event.created"] = "event.created"
    event_id: str
    device_id: str
    camera_id: str
    zone_type: str
    zone: ZoneVisit | None = None
    linked_ids: list[str] = Field(default_factory=list)
    level: AlertLevel
    event_kind: EventKind
    message: str
    scores: EventScores
    timestamps: EventTimestamps
    review: EventReview
    privacy: EventPrivacy
    model_version: str = "safecam-a-1.0.0"
    shadow_mode: bool = False
    is_demo: bool = False
    origin: Literal["camera", "manual"] = "camera"
    environment: str = "default"
    learning_hint: str | None = None


# ---------------------------------------------------------------------------
# Schema 2: WS /ws/live Telemetry Frame
# ---------------------------------------------------------------------------
class DeviceHealth(BaseModel):
    model_config = ConfigDict(extra="forbid")

    device: str
    ram_used_mb: int = Field(ge=0)
    ram_total_mb: int = Field(ge=0)
    gpu_temp_c: float | None = None
    uptime_sec: int = Field(ge=0)


class BehaviorLikelihood(BaseModel):
    model_config = ConfigDict(extra="forbid")

    violence: float = Field(ge=0.0, le=1.0)
    possible: float = Field(ge=0.0, le=1.0)
    playful: float = Field(ge=0.0, le=1.0)
    normal: float = Field(ge=0.0, le=1.0)
    yellow_threshold: float = Field(ge=0.0, le=1.0)
    red_threshold: float = Field(ge=0.0, le=1.0)
    dominant: Literal["normal", "playful", "possible", "violence"] = "normal"


class LiveTelemetryFrame(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp_utc: str
    stream_running: bool
    source_type: StreamSourceType | None = None
    fps_actual: float = Field(ge=0.0)
    target_fps: float = Field(default=12.0, ge=0.0)
    frame_latency_ms: float = Field(default=0.0, ge=0.0)
    tier_active: str
    alert_level: AlertLevel
    scene_state: SceneState = "idle"
    people_count: int = Field(ge=0)
    active_pairs: int = Field(ge=0)
    faces_blurred_count: int = Field(default=0, ge=0)
    motion_level: float = Field(default=0.0, ge=0.0, le=1.0)
    top_fusion_score: float | None = Field(default=None, ge=0.0, le=1.0)
    behavior_probs: BehaviorLikelihood | None = None
    source_position_sec: float | None = Field(default=None, ge=0.0)
    source_duration_sec: float | None = Field(default=None, ge=0.0)
    frame_fit_mode: FrameFitMode = "native_16_9"
    tamper_ok: bool = True
    anonymize_faces: bool = True
    show_overlay: bool = False
    device_health: DeviceHealth
    latest_event: EventRecord | None = None
    shadow_mode: bool = False
    last_frame_utc: str | None = None


# ---------------------------------------------------------------------------
# Stream & Events API Requests / Responses
# ---------------------------------------------------------------------------
class StreamStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_type: StreamSourceType
    source_uri: str = Field(min_length=1, max_length=512)
    anonymize_faces: bool = True
    fall_channel_enabled: bool = True


class StreamStartResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stream_running: bool
    source_type: StreamSourceType
    source_uri: str
    mode: str


class StreamStopResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stream_running: bool
    stopped_at_utc: str


class StreamPrivacyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    anonymize_faces: bool | None = None
    show_overlay: bool | None = None


class StreamPrivacyResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    anonymize_faces: bool
    show_overlay: bool = False
    stream_running: bool


class SampleClipInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    category: str
    path: str
    size_bytes: int = Field(ge=0)


class SampleListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    samples: list[SampleClipInfo]


class EventReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    review_state: Literal[
        "confirmed_violence", "confirmed_entry",
        "playful",
        "false_positive",
        "acknowledged",
        "uncertain",
    ]
    verified_kind: Literal["fight", "bullying_corner", "fall"] | None = None
    related: bool = False
    note: str = Field(default="", max_length=500)


# ---------------------------------------------------------------------------
# Training Studio API Requests / Responses (API_CONTRACT endpoints 10-15)
# ---------------------------------------------------------------------------
class DatasetSplitCounts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train: int = 0
    val: int = 0
    locked_test: int = 0
    cross_test: int = 0
    fall_calib: int = 0


class DatasetInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    source: str
    role: str
    status: str
    clip_count: int = 0
    splits: DatasetSplitCounts = Field(default_factory=DatasetSplitCounts)


class DatasetsListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    datasets: list[DatasetInfo]
    manifest_present: bool = False
    audit_status: Literal["verified", "overlap", "unknown"] = "unknown"
    locked_test_sha256: str | None = None


class DatasetPullRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_ids: list[str] = Field(min_length=1, max_length=6)
    limit_per_class: int | None = Field(default=None, ge=10, le=5000)


class TrainingJobCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_type: TrainingJobType
    epochs: int = Field(default=15, ge=1, le=200)
    batch_size: int = Field(default=4, ge=1, le=128)
    lr: float = Field(default=1e-4, gt=0.0, le=1.0)
    device: ComputeDevice = "auto"


class TrainingJobCreatedResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    job_type: TrainingJobType
    status: JobStatus
    created_at_utc: str


class EpochMetric(BaseModel):
    model_config = ConfigDict(extra="ignore")

    epoch: int
    train_loss: float | None = None
    val_loss: float | None = None
    val_f1: float | None = None
    val_precision: float | None = None
    val_recall: float | None = None
    val_fpr: float | None = None


class TrainingJobStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    job_type: TrainingJobType
    status: JobStatus
    created_at_utc: str
    started_at_utc: str | None = None
    finished_at_utc: str | None = None
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    epoch_metrics: list[EpochMetric] = Field(default_factory=list)
    tail_logs: list[str] = Field(default_factory=list)
    checkpoint_path: str | None = None
    exit_code: int | None = None


class ModelArtifactInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    name: str
    kind: Literal["onnx", "trt", "checkpoint"]
    relative_path: str
    size_bytes: int = Field(ge=0)
    modified_utc: str
    active: bool = False


class ModelsListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    active_model_id: str | None = None
    benchmark_available: bool = False
    models: list[ModelArtifactInfo] = Field(default_factory=list)
    benchmark: dict[str, Any] | None = None


class ModelActivateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(min_length=1, max_length=256)


class ModelActivateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    active_model_id: str
    reloaded: bool
    message: str
