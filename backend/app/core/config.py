"""Typed configuration loader & path resolver for ChildWatch (Full Config A).

Loads configs/config.orin_nano_1cam.yaml and configs/zones/cam1_mask.json with
strict schema validation and path-traversal guards.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


def get_repo_root() -> Path:
    """Return the ChildWatch Monorepo root directory."""
    env_root = os.environ.get("CHILDWATCH_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[3]


def resolve_safe_path(relative_or_abs: str, root: Path | None = None) -> Path:
    """Resolve a path and enforce that it stays inside the repository root."""
    base = (root or get_repo_root()).resolve()
    candidate = Path(relative_or_abs)
    resolved = candidate.resolve() if candidate.is_absolute() else (base / candidate).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f"Path escapes repository boundary: {relative_or_abs}")
    return resolved


class DeviceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    device_id: str = Field(min_length=1, max_length=128)
    power_mode_expected: str = Field(default="25W")
    shadow_mode: bool = Field(default=False)


class CameraConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=128)
    rtsp_local: str = Field(min_length=1)
    fps: int = Field(default=12, ge=1, le=30)
    zone_type: str = Field(default="staircase_torso_scale")
    exclusion_mask: str = Field(default="configs/zones/cam1_mask.json")


class ChannelsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kinetic_K: bool = True
    bullying_B: bool = True
    fall_rule_F: bool = True
    weapon_W: bool = False

    @field_validator("weapon_W")
    @classmethod
    def enforce_weapon_channel_disabled(cls, value: bool) -> bool:
        if value:
            raise ValueError("Config A hard guardrail: weapon_W must remain false.")
        return value


class CoWalkingVetoConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    post_observe_sec: float = Field(default=1.5, ge=0.5, le=10.0)
    cosine_similarity_min: float = Field(default=0.70, ge=0.0, le=1.0)


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_size: tuple[int, int] = (672, 384)
    tier0_hibernate_fps: int = Field(default=1, ge=1, le=5)
    tier0_active_fps: int = Field(default=12, ge=1, le=30)
    pose_onnx: str = "models/onnx/pose_672x384.onnx"
    pose_trt: str = "models/trt/pose_672x384_fp16.engine"
    top_k_pairs: int = Field(default=12, ge=1, le=24)
    dyadgcn_onnx: str = "models/onnx/dyadgcn_lite.onnx"
    dyadgcn_trt: str = "models/trt/dyadgcn_lite_fp16.engine"
    videomae_small_onnx: str = "models/onnx/videomae_v2_small.onnx"
    videomae_small_trt: str = "models/trt/videomae_v2_small_fp16.engine"
    tier2b_videomae_small_enabled: bool = True
    window_sec: float = Field(default=3.2, ge=1.0, le=10.0)
    stride_sec: float = Field(default=0.5, ge=0.1, le=5.0)
    channels: ChannelsConfig = Field(default_factory=ChannelsConfig)
    co_walking_veto: CoWalkingVetoConfig = Field(default_factory=CoWalkingVetoConfig)

    @field_validator("tier2b_videomae_small_enabled")
    @classmethod
    def enforce_dual_stream_enabled(cls, value: bool) -> bool:
        if not value:
            raise ValueError("Config A hard guardrail: Tier 2B VideoMAE-v2-Small must remain enabled.")
        return value


class PrivacyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    audio_enabled: bool = False
    face_blur_method: str = "YUNET_MIT_UNION_POSE_HEAD"
    yunet_onnx: str = "models/onnx/yunet_mit.onnx"
    yunet_conf_min: float = Field(default=0.15, ge=0.01, le=0.95)
    pose_head_expand_ratio: float = Field(default=0.35, ge=0.0, le=1.0)
    keyframes_per_event: int = Field(default=3, ge=1, le=5)
    async_mp4_enabled: bool = True
    async_mp4_duration_sec: int = Field(default=6, ge=2, le=15)
    auto_purge_days: int = Field(default=30, ge=1, le=30)

    @field_validator("audio_enabled")
    @classmethod
    def enforce_no_audio_recording(cls, value: bool) -> bool:
        if value:
            raise ValueError("Config A hard guardrail: audio_enabled must remain false.")
        return value


class OpsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    heartbeat_interval_sec: int = Field(default=30, ge=5, le=300)
    tamper_check_interval_sec: int = Field(default=10, ge=2, le=60)
    yellow_daily_cap: int = Field(default=15, ge=1, le=200)
    ack_deadline_sec: int = Field(default=60, ge=10, le=600)
    offline_queue_db: str = "runtime/events_queue.db"


class ZoneMaskConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    camera_id: str = "CAM-01"
    zone_type: str = "staircase_torso_scale"
    exclude_polygons: list[list[tuple[float, float]]] = Field(default_factory=list)
    homography_points: dict[str, Any] | None = None
    note: str = ""


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    device: DeviceConfig
    camera: CameraConfig
    pipeline: PipelineConfig
    privacy: PrivacyConfig
    ops: OpsConfig


class RuntimePaths(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    repo_root: Path
    config_file: Path
    zone_mask_file: Path
    models_onnx_dir: Path
    models_trt_dir: Path
    models_checkpoints_dir: Path
    runtime_dir: Path
    demo_clips_dir: Path
    events_db_path: Path
    frontend_out_dir: Path
    datasets_dir: Path


def load_app_config(config_path: str | Path | None = None) -> AppConfig:
    """Load and validate configs/config.orin_nano_1cam.yaml."""
    root = get_repo_root()
    if config_path is None:
        env_cfg = os.environ.get("CHILDWATCH_CONFIG", "configs/config.orin_nano_1cam.yaml")
        resolved = resolve_safe_path(env_cfg, root)
    else:
        resolved = resolve_safe_path(str(config_path), root)

    if not resolved.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")

    raw_data = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError(f"Invalid YAML root structure in {resolved}")

    return AppConfig.model_validate(raw_data)


def load_zone_mask(config: AppConfig, root: Path | None = None) -> ZoneMaskConfig:
    """Load camera exclusion polygons and optional homography points."""
    base = root or get_repo_root()
    mask_path = resolve_safe_path(config.camera.exclusion_mask, base)
    if not mask_path.is_file():
        return ZoneMaskConfig(camera_id=config.camera.id, zone_type=config.camera.zone_type)
    raw = json.loads(mask_path.read_text(encoding="utf-8"))
    return ZoneMaskConfig.model_validate(raw)


def build_runtime_paths(config: AppConfig, root: Path | None = None) -> RuntimePaths:
    """Build verified absolute runtime paths inside the repository."""
    base = (root or get_repo_root()).resolve()
    env_cfg = os.environ.get("CHILDWATCH_CONFIG", "configs/config.orin_nano_1cam.yaml")
    return RuntimePaths(
        repo_root=base,
        config_file=resolve_safe_path(env_cfg, base),
        zone_mask_file=resolve_safe_path(config.camera.exclusion_mask, base),
        models_onnx_dir=base / "models" / "onnx",
        models_trt_dir=base / "models" / "trt",
        models_checkpoints_dir=base / "models" / "checkpoints",
        runtime_dir=base / "runtime",
        demo_clips_dir=base / "runtime" / "demo_clips",
        events_db_path=resolve_safe_path(config.ops.offline_queue_db, base),
        frontend_out_dir=base / "frontend" / "out",
        datasets_dir=base / "datasets",
    )


@lru_cache(maxsize=1)
def get_settings() -> tuple[AppConfig, RuntimePaths, ZoneMaskConfig]:
    """Cached singleton accessor for validated config, paths, and zone mask."""
    cfg = load_app_config()
    paths = build_runtime_paths(cfg)
    zone_mask = load_zone_mask(cfg, paths.repo_root)
    return cfg, paths, zone_mask
