"""Typed project configuration with safe YAML loading and environment overrides."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

MAX_CONFIG_BYTES = 1024 * 1024


class ConfigurationError(ValueError):
    """Raised when a configuration file cannot be loaded safely."""


class PathsConfig(BaseModel):
    """Filesystem locations used by NearField360."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset_root: Path | None = None
    output_root: Path = Path("outputs")

    @field_validator("dataset_root", "output_root", mode="before")
    @classmethod
    def expand_user_path(cls, value: object) -> object:
        """Expand a leading home-directory marker without resolving the path."""
        if isinstance(value, str):
            return Path(value).expanduser()
        return value


class RuntimeConfig(BaseModel):
    """Cross-cutting deterministic runtime options."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    device: Literal["auto", "cpu", "cuda"] = "auto"
    seed: int = Field(default=42, ge=0, le=2**32 - 1)


class LoggingConfig(BaseModel):
    """Application logging behavior."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    structured: bool = False


class GeometryConfig(BaseModel):
    """Fisheye angular domain and vehicle ground-plane defaults."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    theta_max: float = Field(default=2.2, gt=0.0, lt=3.141592653589793, allow_inf_nan=False)
    ground_z: float = Field(default=0.0, allow_inf_nan=False)
    max_distance: float = Field(default=15.0, gt=0.0, allow_inf_nan=False)


class BevConfig(BaseModel):
    """Local bird's-eye-view grid extent and resolution in metres."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x_min: float = Field(default=-6.0, allow_inf_nan=False)
    x_max: float = Field(default=10.0, allow_inf_nan=False)
    y_min: float = Field(default=-6.0, allow_inf_nan=False)
    y_max: float = Field(default=6.0, allow_inf_nan=False)
    resolution: float = Field(default=0.05, gt=0.0, allow_inf_nan=False)


class OccupancyConfig(BaseModel):
    """Which semantic classes vote free/occupied and how evidence is weighted.

    Class lists are resolved against the WoodScape semantic palette by name
    and must stay disjoint. Weight decay reduces the contribution of distant,
    uncertainty-dominated measurements.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    free_classes: tuple[str, ...] = ("road", "lanemarks", "curb")
    occupied_classes: tuple[str, ...] = (
        "person",
        "rider",
        "vehicles",
        "bicycle",
        "motorcycle",
        "traffic_sign",
    )
    confidence_slope: float = Field(default=0.5, ge=0.0, allow_inf_nan=False)
    min_evidence: int = Field(default=1, ge=1)


class RiskConfig(BaseModel):
    """Spatial risk filtering over the fused occupancy layer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    front_length: float = Field(default=3.0, gt=0.0, allow_inf_nan=False)
    rear_length: float = Field(default=3.0, gt=0.0, allow_inf_nan=False)
    half_width: float = Field(default=0.9, ge=0.0, allow_inf_nan=False)
    start_x: float = Field(default=0.0, allow_inf_nan=False)
    rear_start_x: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    lateral_width: float = Field(default=0.8, gt=0.0, allow_inf_nan=False)
    vehicle_x_min: float = Field(default=-2.0, allow_inf_nan=False)
    vehicle_x_max: float = Field(default=2.0, allow_inf_nan=False)
    near_radius: float = Field(default=0.5, gt=0.0, allow_inf_nan=False)
    warning_radius: float = Field(default=1.5, gt=0.0, allow_inf_nan=False)
    danger_occupancy: float = Field(default=0.5, ge=0.0, le=1.0)


class RobustnessConfig(BaseModel):
    """Controlled perturbation and corruption benchmark options."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    severities: tuple[int, ...] = (1, 2, 3, 4, 5)
    rotation_perturbations_deg: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0)
    translation_perturbations_m: tuple[float, ...] = (0.02, 0.05, 0.10)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)

    @field_validator("severities")
    @classmethod
    def validate_severities(cls, values: tuple[int, ...]) -> tuple[int, ...]:
        if not values:
            raise ValueError("severities must not be empty")
        for s in values:
            if s < 1 or s > 5:
                raise ValueError(f"severity {s} out of bounds [1, 5]")
        return values

    @field_validator("rotation_perturbations_deg", "translation_perturbations_m")
    @classmethod
    def validate_non_negative_floats(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        if not values:
            raise ValueError("perturbation list must not be empty")
        for v in values:
            if v < 0.0:
                raise ValueError(f"perturbation value {v} must be non-negative")
        return values


class CameraHealthConfig(BaseModel):
    """Thresholds and parameters for fisheye camera health assessment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    soiling_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    blur_threshold: float = Field(default=100.0, gt=0.0)
    min_brightness: float = Field(default=15.0, ge=0.0, le=255.0)
    max_brightness: float = Field(default=240.0, ge=0.0, le=255.0)
    blockage_ratio_threshold: float = Field(default=0.4, ge=0.0, le=1.0)
    discount_factor: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_brightness_range(self) -> Self:
        if self.min_brightness >= self.max_brightness:
            raise ValueError(
                f"min_brightness ({self.min_brightness}) must be less than "
                f"max_brightness ({self.max_brightness})"
            )
        return self


class TrackingConfig(BaseModel):
    """Parameters for multi-camera 2D metric Kalman tracking on the BEV plane."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dt: float = Field(default=0.1, gt=0.0)
    max_distance: float = Field(default=2.5, gt=0.0)
    min_hits: int = Field(default=3, ge=1)
    max_age: int = Field(default=5, ge=1)
    process_noise_pos: float = Field(default=0.5, gt=0.0)
    process_noise_vel: float = Field(default=1.0, gt=0.0)
    measurement_noise: float = Field(default=0.5, gt=0.0)
    forecast_horizon_s: float = Field(default=3.0, gt=0.0)


class InferenceConfig(BaseModel):
    """Neural network perception inference and runtime settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: Literal["opencv", "onnxruntime", "tensorrt"] = "opencv"
    device: Literal["cpu", "cuda", "directml"] = "cpu"
    precision: Literal["fp32", "fp16", "int8"] = "fp32"
    input_height: int = Field(default=480, gt=0, le=4096)
    input_width: int = Field(default=640, gt=0, le=4096)
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    nms_threshold: float = Field(default=0.4, ge=0.0, le=1.0)
    batch_size: int = Field(default=1, gt=0, le=64)
    tensorrt_workspace_mb: int = Field(default=1024, gt=0)
    tensorrt_cache_dir: Path | None = None
    tensorrt_dla_core: int | None = Field(default=None, ge=0)

    @field_validator("std")
    @classmethod
    def validate_std_positive(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        if any(s <= 0.0 for s in value):
            raise ValueError("Normalization standard deviations must be strictly positive")
        return value


class OccupancyForecastConfig(BaseModel):
    """Parameters for temporal BEV multi-camera occupancy forecasting."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    horizon_seconds: float = Field(default=3.0, gt=0.0, allow_inf_nan=False)
    step_seconds: float = Field(default=0.5, gt=0.0, allow_inf_nan=False)
    memory_decay: float = Field(default=0.9, ge=0.0, le=1.0, allow_inf_nan=False)
    flow_decay: float = Field(default=0.85, ge=0.0, le=1.0, allow_inf_nan=False)
    min_velocity_threshold: float = Field(default=0.1, ge=0.0, allow_inf_nan=False)
    diffusion_rate: float = Field(default=0.02, ge=0.0, allow_inf_nan=False)
    spatial_kernel_size: int = Field(default=3, ge=1)
    hidden_channels: int = Field(default=16, ge=1, le=128)

    @model_validator(mode="after")
    def validate_forecast_parameters(self) -> Self:
        if self.step_seconds > self.horizon_seconds:
            raise ValueError(
                f"step_seconds ({self.step_seconds}) cannot exceed "
                f"horizon_seconds ({self.horizon_seconds})"
            )
        if self.spatial_kernel_size % 2 == 0:
            raise ValueError(f"spatial_kernel_size ({self.spatial_kernel_size}) must be odd")
        return self


class ParkingSlotConfig(BaseModel):
    """Parameters for BEV metric parking slot delineation, occupancy, and approach feasibility."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_slot_width: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)
    max_slot_width: float = Field(default=3.8, gt=0.0, allow_inf_nan=False)
    min_slot_length: float = Field(default=4.0, gt=0.0, allow_inf_nan=False)
    max_slot_length: float = Field(default=8.0, gt=0.0, allow_inf_nan=False)
    occupied_ratio_threshold: float = Field(default=0.20, ge=0.0, le=1.0, allow_inf_nan=False)
    uncertain_ratio_threshold: float = Field(default=0.35, ge=0.0, le=1.0, allow_inf_nan=False)
    min_confidence: float = Field(default=0.40, ge=0.0, le=1.0, allow_inf_nan=False)
    approach_lead_distance: float = Field(default=1.5, gt=0.0, allow_inf_nan=False)
    vehicle_width: float = Field(default=1.8, gt=0.0, allow_inf_nan=False)
    vehicle_length: float = Field(default=4.5, gt=0.0, allow_inf_nan=False)
    safety_margin: float = Field(default=0.25, ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_slot_dimensions(self) -> Self:
        if self.min_slot_width >= self.max_slot_width:
            raise ValueError(
                f"min_slot_width ({self.min_slot_width}) must be strictly less than "
                f"max_slot_width ({self.max_slot_width})"
            )
        if self.min_slot_length >= self.max_slot_length:
            raise ValueError(
                f"min_slot_length ({self.min_slot_length}) must be strictly less than "
                f"max_slot_length ({self.max_slot_length})"
            )
        return self


class ParkingPlannerConfig(BaseModel):
    """Parameters for Ackermann kinematics, trajectory generation, and collision checking."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    wheelbase: float = Field(default=2.7, gt=0.0, allow_inf_nan=False)
    front_overhang: float = Field(default=0.9, ge=0.0, allow_inf_nan=False)
    rear_overhang: float = Field(default=0.9, ge=0.0, allow_inf_nan=False)
    vehicle_width: float = Field(default=1.8, gt=0.0, allow_inf_nan=False)
    max_steer_angle_rad: float = Field(default=0.65, gt=0.0, lt=1.57, allow_inf_nan=False)
    max_speed: float = Field(default=1.5, gt=0.0, allow_inf_nan=False)
    max_acceleration: float = Field(default=0.8, gt=0.0, allow_inf_nan=False)
    step_size: float = Field(default=0.1, gt=0.0, allow_inf_nan=False)
    dt: float = Field(default=0.1, gt=0.0, allow_inf_nan=False)
    collision_margin: float = Field(default=0.15, ge=0.0, allow_inf_nan=False)
    danger_threshold: float = Field(default=0.50, ge=0.0, le=1.0, allow_inf_nan=False)
    uncertainty_threshold: float = Field(default=0.20, ge=0.0, le=1.0, allow_inf_nan=False)

    @property
    def min_turn_radius(self) -> float:
        """Minimum turning radius computed from wheelbase and max steering angle."""
        return self.wheelbase / math.tan(self.max_steer_angle_rad)

    @property
    def vehicle_length(self) -> float:
        """Total vehicle length computed from wheelbase and overhangs."""
        return self.wheelbase + self.front_overhang + self.rear_overhang


class ParkingControlConfig(BaseModel):
    """Parameters for closed-loop trajectory tracking control and simulation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dt: float = Field(default=0.05, gt=0.0, allow_inf_nan=False)
    lookahead_distance: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    stanley_k: float = Field(default=1.5, gt=0.0, allow_inf_nan=False)
    stanley_soften_speed: float = Field(default=0.2, ge=0.0, allow_inf_nan=False)
    kp_speed: float = Field(default=1.2, ge=0.0, allow_inf_nan=False)
    ki_speed: float = Field(default=0.1, ge=0.0, allow_inf_nan=False)
    max_steer_rate_rad_s: float = Field(default=0.8, gt=0.0, allow_inf_nan=False)
    steer_time_constant_s: float = Field(default=0.15, ge=0.0, allow_inf_nan=False)
    max_cross_track_error_m: float = Field(default=0.50, gt=0.0, allow_inf_nan=False)
    max_heading_error_rad: float = Field(default=0.60, gt=0.0, allow_inf_nan=False)
    emergency_brake_decel: float = Field(default=2.5, gt=0.0, allow_inf_nan=False)
    collision_check_interval: int = Field(default=2, ge=1)
    terminal_dock_tol_xy: float = Field(default=0.15, gt=0.0, allow_inf_nan=False)
    terminal_dock_tol_heading: float = Field(default=0.10, gt=0.0, allow_inf_nan=False)


class MissionConfig(BaseModel):
    """Parameters for Autonomous Valet Parking (AVP) mission lifecycle and dynamic replanning."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hold_timeout_s: float = Field(default=5.0, gt=0.0, allow_inf_nan=False)
    max_replans: int = Field(default=3, ge=0)
    replan_pull_out_dist_m: float = Field(default=1.5, gt=0.0, allow_inf_nan=False)
    approach_speed_m_s: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    slot_tracking_distance_gate_m: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)
    slot_confirm_frames: int = Field(default=2, ge=1)
    slot_max_miss_frames: int = Field(default=5, ge=1)
    docking_tolerance_x_m: float = Field(default=0.20, gt=0.0, allow_inf_nan=False)
    docking_tolerance_y_m: float = Field(default=0.15, gt=0.0, allow_inf_nan=False)
    docking_tolerance_heading_rad: float = Field(default=0.08, gt=0.0, allow_inf_nan=False)
    safety_dwell_steps: int = Field(default=10, ge=1)


class MappingConfig(BaseModel):
    """Parameters for parking facility HD vector mapping, routing, and pose estimation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    default_lane_width_m: float = Field(default=3.5, gt=0.0, allow_inf_nan=False)
    default_speed_limit_mps: float = Field(default=2.5, gt=0.0, allow_inf_nan=False)
    turn_penalty_weight: float = Field(default=1.5, ge=0.0, allow_inf_nan=False)
    odometry_noise_dist: float = Field(default=0.05, ge=0.0, allow_inf_nan=False)
    odometry_noise_yaw: float = Field(default=0.02, ge=0.0, allow_inf_nan=False)
    slot_association_gate_m: float = Field(default=2.5, gt=0.0, allow_inf_nan=False)
    slot_observation_noise_pos: float = Field(default=0.20, gt=0.0, allow_inf_nan=False)
    slot_observation_noise_yaw: float = Field(default=0.05, gt=0.0, allow_inf_nan=False)
    max_localization_uncertainty_m: float = Field(default=1.5, gt=0.0, allow_inf_nan=False)
    replan_reroute_on_blocked_lane: bool = Field(default=True)


class FleetConfig(BaseModel):
    """Parameters for cloud fleet coordination, V2X dispatch, and conflict deconfliction."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    heartbeat_interval_s: float = Field(default=0.5, gt=0.0, allow_inf_nan=False)
    telematics_timeout_s: float = Field(default=3.0, gt=0.0, allow_inf_nan=False)
    conflict_radius_m: float = Field(default=2.5, gt=0.0, allow_inf_nan=False)
    temporal_headway_s: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)
    max_conflict_speed_mps: float = Field(default=1.5, gt=0.0, allow_inf_nan=False)
    priority_policy: Literal[
        "first_come_first_served", "distance_to_conflict", "mission_priority"
    ] = "first_come_first_served"
    reservation_lease_duration_s: float = Field(default=60.0, gt=0.0, allow_inf_nan=False)
    communication_latency_s: float = Field(default=0.05, ge=0.0, allow_inf_nan=False)
    packet_loss_rate: float = Field(default=0.02, ge=0.0, le=1.0, allow_inf_nan=False)


class ChargingConfig(BaseModel):
    """Parameters for autonomous EV charging dispatch, power grid balancing, and scheduling."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    facility_grid_power_kw: float = Field(default=250.0, gt=0.0, allow_inf_nan=False)
    peak_shaving_threshold_ratio: float = Field(default=0.90, gt=0.0, le=1.0, allow_inf_nan=False)
    default_target_soc: float = Field(default=0.80, gt=0.0, le=1.0, allow_inf_nan=False)
    critical_soc_threshold: float = Field(default=0.20, ge=0.0, le=1.0, allow_inf_nan=False)
    idle_penalty_per_min: float = Field(default=0.50, ge=0.0, allow_inf_nan=False)
    plug_dock_dwell_s: float = Field(default=15.0, gt=0.0, allow_inf_nan=False)
    default_charger_power_kw: float = Field(default=50.0, gt=0.0, allow_inf_nan=False)
    min_power_allocation_kw: float = Field(default=7.0, gt=0.0, allow_inf_nan=False)


class BillingConfig(BaseModel):
    """Parameters for autonomous valet parking billing, dynamic tariffs, and receipt signing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    base_hourly_rate: float = Field(default=5.0, ge=0.0, allow_inf_nan=False)
    peak_multiplier: float = Field(default=1.5, ge=1.0, allow_inf_nan=False)
    kwh_tariff: float = Field(default=0.35, ge=0.0, allow_inf_nan=False)
    idle_overstay_per_min: float = Field(default=0.50, ge=0.0, allow_inf_nan=False)
    valet_service_fee: float = Field(default=10.0, ge=0.0, allow_inf_nan=False)
    grace_period_minutes: float = Field(default=15.0, ge=0.0, allow_inf_nan=False)
    tax_rate: float = Field(default=0.08, ge=0.0, le=1.0, allow_inf_nan=False)
    receipt_hmac_secret: str = Field(
        default="nearfield360-facility-hmac-secret-key-2026", min_length=8
    )


class TenantConfig(BaseModel):
    """Parameters for multi-tenant facility partitioning, SLA guarantees, and VIP corridors."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    default_quota_ratio: float = Field(default=0.25, gt=0.0, le=1.0, allow_inf_nan=False)
    sla_max_dispatch_wait_s: float = Field(default=180.0, gt=0.0, allow_inf_nan=False)
    sla_breach_penalty_per_min: float = Field(default=2.50, ge=0.0, allow_inf_nan=False)
    vip_priority_multiplier: float = Field(default=2.0, ge=1.0, allow_inf_nan=False)
    express_preemption_buffer_s: float = Field(default=15.0, gt=0.0, allow_inf_nan=False)
    max_tenant_partitions: int = Field(default=8, ge=1, le=64)


class CurbsideConfig(BaseModel):
    """Parameters for curbside drop-off/pick-up staging, dwell, and pedestrian safety interlocks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_dropoff_dwell_s: float = Field(default=120.0, gt=0.0, allow_inf_nan=False)
    max_pickup_dwell_s: float = Field(default=180.0, gt=0.0, allow_inf_nan=False)
    pedestrian_safety_radius_m: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)
    interlock_clearance_hold_s: float = Field(default=3.0, gt=0.0, allow_inf_nan=False)
    staging_capacity: int = Field(default=4, ge=1, le=32)
    overstay_penalty_per_min: float = Field(default=1.50, ge=0.0, allow_inf_nan=False)


class TeleopConfig(BaseModel):
    """Parameters for remote teleoperation assistance, video fallback, and emergency MRM."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    heartbeat_timeout_s: float = Field(default=1.5, gt=0.0, allow_inf_nan=False)
    max_rtt_ms: float = Field(default=150.0, gt=0.0, allow_inf_nan=False)
    critical_rtt_ms: float = Field(default=350.0, gt=0.0, allow_inf_nan=False)
    video_target_fps: float = Field(default=20.0, gt=0.0, le=60.0, allow_inf_nan=False)
    video_fallback_fps: float = Field(default=5.0, gt=0.0, le=60.0, allow_inf_nan=False)
    mrm_deceleration_mps2: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)
    safe_stop_standstill_speed_mps: float = Field(default=0.05, ge=0.0, allow_inf_nan=False)
    auto_mrm_on_heartbeat_loss: bool = True

    @model_validator(mode="after")
    def validate_teleop_parameters(self) -> Self:
        if self.video_fallback_fps > self.video_target_fps:
            raise ValueError(
                f"video_fallback_fps ({self.video_fallback_fps}) cannot exceed "
                f"video_target_fps ({self.video_target_fps})"
            )
        if self.max_rtt_ms >= self.critical_rtt_ms:
            raise ValueError(
                f"max_rtt_ms ({self.max_rtt_ms}) must be strictly less than "
                f"critical_rtt_ms ({self.critical_rtt_ms})"
            )
        return self


class MultiFloorConfig(BaseModel):
    """Parameters for multi-floor facility topology, ramp pitch dynamics, and vehicle elevators."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    default_floor_height_m: float = Field(default=3.5, gt=0.0, le=20.0, allow_inf_nan=False)
    max_ramp_grade_pct: float = Field(default=15.0, gt=0.0, le=30.0, allow_inf_nan=False)
    min_breakover_clearance_m: float = Field(default=0.05, ge=0.0, le=1.0, allow_inf_nan=False)
    ramp_speed_limit_mps: float = Field(default=2.5, gt=0.0, le=10.0, allow_inf_nan=False)
    elevator_hoist_speed_mps: float = Field(default=1.2, gt=0.0, le=5.0, allow_inf_nan=False)
    elevator_door_dwell_s: float = Field(default=5.0, gt=0.0, le=60.0, allow_inf_nan=False)
    elevator_leveling_tolerance_m: float = Field(default=0.015, gt=0.0, le=0.1, allow_inf_nan=False)
    ramp_token_timeout_s: float = Field(default=30.0, gt=0.0, le=300.0, allow_inf_nan=False)
    max_floors_supported: int = Field(default=16, ge=2, le=64)


class EmergencyConfig(BaseModel):
    """Parameters for emergency vehicle preemption, facility fire evacuation, and life safety."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    preemption_radius_m: float = Field(default=35.0, gt=0.0, le=200.0, allow_inf_nan=False)
    hazard_buffer_radius_m: float = Field(default=12.0, gt=0.0, le=100.0, allow_inf_nan=False)
    evacuation_speed_limit_mps: float = Field(default=4.0, gt=0.0, le=15.0, allow_inf_nan=False)
    fire_door_clearance_timeout_s: float = Field(
        default=15.0, gt=0.0, le=120.0, allow_inf_nan=False
    )
    stagger_interval_s: float = Field(default=3.0, ge=0.0, le=60.0, allow_inf_nan=False)
    emergency_heartbeat_timeout_s: float = Field(default=1.0, gt=0.0, le=10.0, allow_inf_nan=False)
    thermal_runaway_temp_c: float = Field(default=70.0, gt=0.0, le=250.0, allow_inf_nan=False)


class GateConfig(BaseModel):
    """Parameters for automated facility access control, barrier gates, and vehicle enveloping."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    portal_clearance_height_m: float = Field(default=2.10, gt=0.0, le=10.0, allow_inf_nan=False)
    portal_clearance_width_m: float = Field(default=2.60, gt=0.0, le=10.0, allow_inf_nan=False)
    ground_clearance_min_m: float = Field(default=0.12, ge=0.0, le=1.0, allow_inf_nan=False)
    barrier_arm_length_m: float = Field(default=3.0, gt=0.0, le=10.0, allow_inf_nan=False)
    barrier_opening_time_s: float = Field(default=1.8, gt=0.0, le=30.0, allow_inf_nan=False)
    barrier_holding_time_s: float = Field(default=5.0, ge=0.0, le=120.0, allow_inf_nan=False)
    barrier_closing_time_s: float = Field(default=2.2, gt=0.0, le=30.0, allow_inf_nan=False)
    alpr_confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0, allow_inf_nan=False)
    anti_tailgating_timeout_s: float = Field(default=2.0, gt=0.0, le=60.0, allow_inf_nan=False)
    safety_loop_debounce_ms: float = Field(default=50.0, ge=0.0, le=1000.0, allow_inf_nan=False)
    uwb_rssi_threshold_dbm: float = Field(default=-75.0, le=0.0, ge=-120.0, allow_inf_nan=False)


class CoopConfig(BaseModel):
    """Parameters for infrastructure cooperative perception, ETSI CPM, and blind-spot fusion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_latency_compensation_s: float = Field(default=0.50, gt=0.0, le=5.0, allow_inf_nan=False)
    association_gate_mahalanobis: float = Field(default=3.0, gt=0.0, le=10.0, allow_inf_nan=False)
    min_cpm_confidence: float = Field(default=0.60, ge=0.0, le=1.0, allow_inf_nan=False)
    blind_spot_warning_ttc_s: float = Field(default=2.5, gt=0.0, le=10.0, allow_inf_nan=False)
    occlusion_grid_resolution_m: float = Field(default=0.25, gt=0.0, le=2.0, allow_inf_nan=False)
    rpu_broadcast_frequency_hz: float = Field(default=10.0, gt=0.0, le=100.0, allow_inf_nan=False)
    track_covariance_inflation_factor: float = Field(
        default=1.25, ge=1.0, le=5.0, allow_inf_nan=False
    )


class V2GConfig(BaseModel):
    """Parameters for Vehicle-to-Grid (V2G) bi-directional power transfer
    and microgrid peak shaving.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    facility_transformer_limit_kw: float = Field(
        default=500.0, gt=0.0, le=5000.0, allow_inf_nan=False
    )
    peak_shaving_target_kw: float = Field(default=350.0, gt=0.0, le=5000.0, allow_inf_nan=False)
    min_departure_reserve_soc: float = Field(default=0.60, ge=0.10, le=1.0, allow_inf_nan=False)
    max_discharge_power_kw: float = Field(default=22.0, gt=0.0, le=350.0, allow_inf_nan=False)
    max_charge_power_kw: float = Field(default=50.0, gt=0.0, le=350.0, allow_inf_nan=False)
    battery_degradation_penalty_per_kwh: float = Field(
        default=0.04, ge=0.0, le=1.0, allow_inf_nan=False
    )
    grid_frequency_nominal_hz: float = Field(default=50.0, gt=40.0, le=70.0, allow_inf_nan=False)
    frequency_droop_gain_kw_per_hz: float = Field(
        default=25.0, gt=0.0, le=500.0, allow_inf_nan=False
    )
    arbitrage_interval_minutes: int = Field(default=15, ge=1, le=60)


class OperationsConfig(BaseModel):
    """Parameters for coordinated day-level facility operations simulation
    and cross-subsystem KPI aggregation.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    day_duration_hours: float = Field(default=24.0, gt=0.0, le=72.0, allow_inf_nan=False)
    simulation_time_step_s: float = Field(default=300.0, ge=10.0, le=3600.0, allow_inf_nan=False)
    peak_morning_arrival_hour: float = Field(default=8.5, gt=0.0, le=24.0, allow_inf_nan=False)
    peak_evening_arrival_hour: float = Field(default=17.5, gt=0.0, le=24.0, allow_inf_nan=False)
    peak_arrivals_per_hour: float = Field(default=45.0, gt=0.0, le=500.0, allow_inf_nan=False)
    base_arrivals_per_hour: float = Field(default=6.0, ge=0.0, le=100.0, allow_inf_nan=False)
    parking_duration_mean_hours: float = Field(default=3.0, gt=0.05, le=24.0, allow_inf_nan=False)
    charging_activation_share: float = Field(default=0.30, ge=0.0, le=1.0, allow_inf_nan=False)
    billing_grace_minutes: int = Field(default=15, ge=0, le=240)


class CANConfig(BaseModel):
    """Parameters for Hardware-in-the-Loop (HIL) vehicle CAN bus gateway and fault injection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bus_bitrate_kbps: int = Field(default=500, ge=125, le=1000)
    data_bitrate_kbps: int = Field(default=2000, ge=500, le=8000)
    sample_point_percent: float = Field(default=80.0, ge=50.0, le=95.0, allow_inf_nan=False)
    cycle_time_ms: float = Field(default=20.0, ge=1.0, le=1000.0, allow_inf_nan=False)
    fault_injection_rate: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    max_bus_load_percent: float = Field(default=85.0, ge=10.0, le=100.0, allow_inf_nan=False)
    clock_jitter_max_us: float = Field(default=500.0, ge=0.0, le=10000.0, allow_inf_nan=False)


class SensorConfig(BaseModel):
    """Parameters for synthetic FMCW radar and ultrasonic sensor simulation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    carrier_frequency_ghz: float = Field(default=77.0, gt=1.0, le=100.0, allow_inf_nan=False)
    sweep_bandwidth_mhz: float = Field(default=250.0, gt=10.0, le=4000.0, allow_inf_nan=False)
    chirp_duration_us: float = Field(default=50.0, gt=1.0, le=1000.0, allow_inf_nan=False)
    num_chirps: int = Field(default=128, ge=16, le=512)
    samples_per_chirp: int = Field(default=256, ge=32, le=1024)
    cfar_guard_cells: int = Field(default=2, ge=1, le=8)
    cfar_train_cells: int = Field(default=4, ge=2, le=16)
    cfar_threshold_factor: float = Field(default=1.25, gt=1.0, le=10.0, allow_inf_nan=False)
    radar_max_range_m: float = Field(default=50.0, gt=5.0, le=250.0, allow_inf_nan=False)
    ultrasonic_frequency_khz: float = Field(default=48.0, gt=20.0, le=100.0, allow_inf_nan=False)
    ultrasonic_beam_angle_deg: float = Field(default=60.0, gt=10.0, le=120.0, allow_inf_nan=False)
    ultrasonic_min_range_m: float = Field(default=0.15, gt=0.01, le=1.0, allow_inf_nan=False)
    ultrasonic_max_range_m: float = Field(default=4.5, gt=1.0, le=15.0, allow_inf_nan=False)
    speed_of_sound_mps: float = Field(default=343.0, gt=300.0, le=400.0, allow_inf_nan=False)
    num_ultrasonic_sensors: int = Field(default=12, ge=4, le=24)


class SafetyConfig(BaseModel):
    """Parameters for ISO 26262 ASIL-D functional safety supervisor and watchdog."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    heartbeat_timeout_ms: float = Field(default=150.0, gt=10.0, le=2000.0, allow_inf_nan=False)
    max_consecutive_misses: int = Field(default=3, ge=1, le=10)
    max_steering_rate_rads: float = Field(default=0.60, gt=0.05, le=3.0, allow_inf_nan=False)
    max_acceleration_mps2: float = Field(default=3.50, gt=0.5, le=10.0, allow_inf_nan=False)
    speed_discrepancy_tolerance_mps: float = Field(
        default=1.20, gt=0.1, le=5.0, allow_inf_nan=False
    )
    safe_stop_deceleration_mps2: float = Field(default=2.50, gt=0.5, le=8.0, allow_inf_nan=False)
    degraded_speed_limit_mps: float = Field(default=2.0, gt=0.2, le=10.0, allow_inf_nan=False)
    self_test_dwell_s: float = Field(default=0.50, ge=0.05, le=5.0, allow_inf_nan=False)


class OTAConfig(BaseModel):
    """Parameters for UN R156 Software Update Management System (SUMS) and firmware safety."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_battery_soc_pct: float = Field(default=30.0, ge=10.0, le=90.0, allow_inf_nan=False)
    max_package_size_mb: float = Field(default=500.0, gt=1.0, le=5000.0, allow_inf_nan=False)
    verification_timeout_s: float = Field(default=60.0, gt=1.0, le=600.0, allow_inf_nan=False)
    activation_dwell_s: float = Field(default=10.0, gt=1.0, le=120.0, allow_inf_nan=False)
    rollback_timeout_s: float = Field(default=30.0, gt=5.0, le=300.0, allow_inf_nan=False)
    max_consecutive_failures: int = Field(default=3, ge=1, le=10)
    signing_secret_key: str = Field(
        default="nearfield360-un-r156-ed25519-secret-key-2026", min_length=16
    )
    enforce_monotonic_version: bool = True
    require_charging_or_parked: bool = True


class CSMSConfig(BaseModel):
    """Parameters for UN R155 Cybersecurity Management System (CSMS) and In-Vehicle IDS."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_can_frame_rate_per_sec: float = Field(
        default=250.0, ge=10.0, le=2000.0, allow_inf_nan=False
    )
    replay_window_tolerance_ms: float = Field(default=50.0, ge=5.0, le=1000.0, allow_inf_nan=False)
    payload_entropy_min: float = Field(default=0.20, ge=0.0, le=4.0, allow_inf_nan=False)
    payload_entropy_max: float = Field(default=7.80, ge=4.0, le=8.0, allow_inf_nan=False)
    anomaly_score_threshold: float = Field(default=0.75, ge=0.1, le=1.0, allow_inf_nan=False)
    quarantine_duration_s: float = Field(default=15.0, ge=1.0, le=300.0, allow_inf_nan=False)
    vsoc_telemetry_batch_size: int = Field(default=25, ge=1, le=500)
    enable_defensive_mitigation: bool = True
    max_active_security_incidents: int = Field(default=1000, ge=10, le=50000)


class AcousticConfig(BaseModel):
    """Parameters for automotive acoustic siren detection, multi-microphone DoA triangulation,
    and emergency yield interlocks.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    sampling_rate_hz: int = Field(default=16000, ge=8000, le=48000)
    sound_speed_mps: float = Field(default=343.0, ge=300.0, le=380.0, allow_inf_nan=False)
    stft_window_samples: int = Field(default=512, ge=128, le=2048)
    stft_hop_samples: int = Field(default=128, ge=32, le=1024)
    siren_freq_min_hz: float = Field(default=400.0, ge=200.0, le=1000.0, allow_inf_nan=False)
    siren_freq_max_hz: float = Field(default=1800.0, ge=1000.0, le=3500.0, allow_inf_nan=False)
    min_siren_snr_db: float = Field(default=6.0, ge=0.0, le=30.0, allow_inf_nan=False)
    min_confidence_threshold: float = Field(default=0.65, ge=0.1, le=1.0, allow_inf_nan=False)
    mic_array_radius_m: float = Field(default=0.75, ge=0.05, le=3.0, allow_inf_nan=False)
    enable_yield_interlock: bool = True
    yield_distance_threshold_m: float = Field(default=35.0, ge=5.0, le=100.0, allow_inf_nan=False)
    num_microphones: int = Field(default=4, ge=2, le=8)


class ODDConfig(BaseModel):
    """Parameters for ISO 21448 SOTIF / ISO 23374 Dynamic ODD Supervisory Monitoring."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_ambient_lux: float = Field(default=2.0, ge=0.01, le=100.0, allow_inf_nan=False)
    max_glare_ratio: float = Field(default=0.25, ge=0.05, le=0.80, allow_inf_nan=False)
    min_friction_coeff: float = Field(default=0.40, ge=0.05, le=0.90, allow_inf_nan=False)
    critical_friction_coeff: float = Field(default=0.20, ge=0.01, le=0.50, allow_inf_nan=False)
    max_v2x_latency_ms: float = Field(default=150.0, ge=20.0, le=1000.0, allow_inf_nan=False)
    critical_v2x_latency_ms: float = Field(default=400.0, ge=100.0, le=3000.0, allow_inf_nan=False)
    max_camera_occlusion_ratio: float = Field(default=0.30, ge=0.05, le=0.90, allow_inf_nan=False)
    critical_camera_occlusion_ratio: float = Field(
        default=0.65, ge=0.20, le=1.0, allow_inf_nan=False
    )
    nominal_speed_limit_mps: float = Field(default=4.5, ge=1.0, le=10.0, allow_inf_nan=False)
    advisory_speed_limit_mps: float = Field(default=2.5, ge=0.5, le=6.0, allow_inf_nan=False)
    restricted_speed_limit_mps: float = Field(default=1.0, ge=0.2, le=3.0, allow_inf_nan=False)
    degradation_confirm_frames: int = Field(default=3, ge=1, le=50)
    restoration_confirm_frames: int = Field(default=10, ge=2, le=100)
    enable_mrm_interlock: bool = True


class DSSADConfig(BaseModel):
    """Parameters for UN R157 DSSAD & UN R160 EDR Incident Recording."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sampling_rate_hz: int = Field(default=50, ge=10, le=200)
    pre_trigger_duration_s: float = Field(default=5.0, ge=1.0, le=30.0, allow_inf_nan=False)
    post_trigger_duration_s: float = Field(default=2.0, ge=0.5, le=10.0, allow_inf_nan=False)
    max_retained_incidents: int = Field(default=20, ge=1, le=100)
    impact_accel_threshold_g: float = Field(default=2.5, ge=0.5, le=10.0, allow_inf_nan=False)
    enable_tamper_proof_chain: bool = True
    signing_key_salt: str = Field(default="nearfield360-dssad-secret-salt-2026", min_length=8)
    auto_freeze_on_mrm: bool = True


class DigitalKeyConfig(BaseModel):
    """Parameters for CCC Digital Key 3.0, UWB & BLE distance-bounding and proximity interlock."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enable_uwb_sts: bool = True
    carrier_frequency_mhz: float = Field(default=6489.6, gt=3000.0, le=10000.0, allow_inf_nan=False)
    touch_threshold_m: float = Field(default=1.5, ge=0.5, le=3.0, allow_inf_nan=False)
    immediate_threshold_m: float = Field(default=3.0, ge=1.5, le=6.0, allow_inf_nan=False)
    near_threshold_m: float = Field(default=8.0, ge=4.0, le=15.0, allow_inf_nan=False)
    far_threshold_m: float = Field(default=20.0, ge=10.0, le=50.0, allow_inf_nan=False)
    max_relay_tof_discrepancy_ns: float = Field(default=2.5, ge=0.1, le=10.0, allow_inf_nan=False)
    token_validity_window_s: float = Field(default=3600.0, ge=60.0, le=86400.0, allow_inf_nan=False)
    session_salt: str = Field(default="nearfield360-ccc-digitalkey-salt-2026", min_length=8)
    enable_standstill_interlock: bool = True
    num_uwb_anchors: int = Field(default=4, ge=3, le=8)


class WPTConfig(BaseModel):
    """Parameters for SAE J2954 Wireless Power Transfer (WPT) and autonomous inductive docking."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    nominal_frequency_khz: float = Field(default=85.0, ge=81.38, le=90.0, allow_inf_nan=False)
    max_power_kw: float = Field(default=11.0, gt=1.0, le=50.0, allow_inf_nan=False)
    max_lateral_offset_mm: float = Field(default=75.0, ge=20.0, le=200.0, allow_inf_nan=False)
    max_longitudinal_offset_mm: float = Field(default=100.0, ge=20.0, le=250.0, allow_inf_nan=False)
    max_heading_error_deg: float = Field(default=3.0, ge=0.5, le=10.0, allow_inf_nan=False)
    target_air_gap_mm: float = Field(default=170.0, ge=100.0, le=250.0, allow_inf_nan=False)
    fod_q_drop_threshold_percent: float = Field(default=15.0, ge=5.0, le=50.0, allow_inf_nan=False)
    fod_freq_shift_threshold_khz: float = Field(default=1.5, ge=0.2, le=5.0, allow_inf_nan=False)
    inching_speed_mps: float = Field(default=0.08, ge=0.01, le=0.25, allow_inf_nan=False)
    docked_radius_threshold_mm: float = Field(default=30.0, ge=5.0, le=60.0, allow_inf_nan=False)
    enable_emergency_shutoff: bool = True


class InspectionConfig(BaseModel):
    """Parameters for automated vehicle condition inspection, damage assessment, and liability."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scratch_severity_threshold: float = Field(default=0.35, ge=0.05, le=0.90, allow_inf_nan=False)
    dent_depth_threshold_mm: float = Field(default=2.0, ge=0.5, le=10.0, allow_inf_nan=False)
    min_legal_tread_depth_mm: float = Field(default=1.6, ge=1.0, le=4.0, allow_inf_nan=False)
    recommended_tread_depth_mm: float = Field(default=3.0, ge=1.5, le=6.0, allow_inf_nan=False)
    max_tread_wear_variance_mm: float = Field(default=1.5, ge=0.2, le=5.0, allow_inf_nan=False)
    nominal_cold_pressure_bar: float = Field(default=2.4, ge=1.5, le=3.5, allow_inf_nan=False)
    pressure_deviation_tolerance_bar: float = Field(
        default=0.25, ge=0.05, le=1.0, allow_inf_nan=False
    )
    glass_crack_length_threshold_mm: float = Field(
        default=15.0, ge=2.0, le=50.0, allow_inf_nan=False
    )
    enable_cryptographic_certificate: bool = True
    certificate_signing_salt: str = Field(
        default="nearfield360-avp-liability-salt-2026", min_length=8
    )


class HDMapConfig(BaseModel):
    """Parameters for High-Definition (HD) vector map tiling, OpenDRIVE/Lanelet2 export,
    and 4-camera fisheye feature-map matching localization.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    tile_size_m: float = Field(default=50.0, ge=10.0, le=250.0, allow_inf_nan=False)
    douglas_peucker_epsilon_m: float = Field(default=0.15, ge=0.01, le=1.0, allow_inf_nan=False)
    min_lane_width_m: float = Field(default=2.5, ge=1.5, le=5.0, allow_inf_nan=False)
    max_lane_width_m: float = Field(default=4.5, ge=2.5, le=8.0, allow_inf_nan=False)
    default_speed_limit_mps: float = Field(default=3.0, ge=0.5, le=15.0, allow_inf_nan=False)
    num_particles: int = Field(default=200, ge=20, le=2000)
    process_noise_pos_m: float = Field(default=0.05, ge=0.001, le=0.5, allow_inf_nan=False)
    process_noise_yaw_rad: float = Field(default=0.02, ge=0.001, le=0.2, allow_inf_nan=False)
    observation_sigma_m: float = Field(default=0.20, ge=0.01, le=1.0, allow_inf_nan=False)
    kidnapped_robot_threshold: float = Field(default=0.001, ge=1e-6, le=0.1, allow_inf_nan=False)
    kidnapped_injection_ratio: float = Field(default=0.05, ge=0.0, le=0.5, allow_inf_nan=False)
    lateral_convergence_threshold_m: float = Field(
        default=0.10, ge=0.02, le=0.50, allow_inf_nan=False
    )
    heading_convergence_threshold_deg: float = Field(
        default=2.0, ge=0.5, le=10.0, allow_inf_nan=False
    )


class SelfCalConfig(BaseModel):
    """Parameters for map-anchored online extrinsic self-calibration and drift monitoring."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_correspondences: int = Field(default=12, ge=4, le=10000)
    max_iterations: int = Field(default=30, ge=1, le=500)
    convergence_tolerance_rad: float = Field(default=1e-7, gt=0.0, le=1e-3, allow_inf_nan=False)
    huber_delta_m: float = Field(default=0.05, gt=0.0, le=1.0, allow_inf_nan=False)
    min_inlier_ratio: float = Field(default=0.5, gt=0.0, le=1.0, allow_inf_nan=False)
    max_condition_number: float = Field(default=1e4, gt=1.0, le=1e9, allow_inf_nan=False)
    ewma_alpha: float = Field(default=0.3, gt=0.0, le=1.0, allow_inf_nan=False)
    warning_deg: float = Field(default=0.3, gt=0.0, le=10.0, allow_inf_nan=False)
    recalibrate_deg: float = Field(default=0.8, gt=0.0, le=20.0, allow_inf_nan=False)
    fault_deg: float = Field(default=3.0, gt=0.0, le=45.0, allow_inf_nan=False)
    association_gate_start_m: float = Field(default=0.6, gt=0.0, le=5.0, allow_inf_nan=False)
    association_gate_end_m: float = Field(default=0.1, gt=0.0, le=5.0, allow_inf_nan=False)
    max_association_rounds: int = Field(default=8, ge=1, le=100)
    landmark_class_ids: tuple[int, ...] = Field(default=(2, 3), min_length=1)
    max_extracted_pixels: int = Field(default=400, ge=16, le=20000)
    max_compensation_deg: float = Field(default=2.5, gt=0.0, le=45.0, allow_inf_nan=False)
    min_updates_to_apply: int = Field(default=3, ge=1, le=100)
    crossview_threshold_m: float = Field(default=0.15, gt=0.0, le=2.0, allow_inf_nan=False)
    default_vehicle_id: str = Field(default="VEH-NEARFIELD360", min_length=1)
    override_ttl_hours: float = Field(default=720.0, gt=0.0, le=87600.0, allow_inf_nan=False)
    default_key_id: str = Field(default="k1", min_length=1)
    crossview_rollback_enabled: bool = Field(default=True)
    require_signed_revocation_list: bool = Field(default=True)
    ledger_max_entries: int = Field(default=10000, ge=1, le=1000000)

    @model_validator(mode="after")
    def _gates_ordered(self) -> SelfCalConfig:
        if self.association_gate_end_m > self.association_gate_start_m:
            raise ValueError("association_gate_end_m must not exceed association_gate_start_m")
        return self

    @model_validator(mode="after")
    def _thresholds_ordered(self) -> SelfCalConfig:
        if not self.warning_deg < self.recalibrate_deg < self.fault_deg:
            raise ValueError(
                "drift thresholds must satisfy warning_deg < recalibrate_deg < fault_deg"
            )
        if not self.recalibrate_deg <= self.max_compensation_deg <= self.fault_deg:
            raise ValueError("max_compensation_deg must lie between recalibrate_deg and fault_deg")
        return self


class ProjectConfig(BaseSettings):
    """Top-level NearField360 settings.

    Environment variables use ``NEARFIELD360_`` plus ``__`` for nesting. For
    example, ``NEARFIELD360_PATHS__DATASET_ROOT`` overrides the YAML value.
    """

    model_config = SettingsConfigDict(
        env_prefix="NEARFIELD360_",
        env_nested_delimiter="__",
        env_ignore_empty=True,
        extra="forbid",
        frozen=True,
        nested_model_default_partial_update=True,
    )

    paths: PathsConfig = Field(default_factory=PathsConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    geometry: GeometryConfig = Field(default_factory=GeometryConfig)
    bev: BevConfig = Field(default_factory=BevConfig)
    occupancy: OccupancyConfig = Field(default_factory=OccupancyConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    robustness: RobustnessConfig = Field(default_factory=RobustnessConfig)
    health: CameraHealthConfig = Field(default_factory=CameraHealthConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    forecast: OccupancyForecastConfig = Field(default_factory=OccupancyForecastConfig)
    slots: ParkingSlotConfig = Field(default_factory=ParkingSlotConfig)
    planner: ParkingPlannerConfig = Field(default_factory=ParkingPlannerConfig)
    control: ParkingControlConfig = Field(default_factory=ParkingControlConfig)
    mission: MissionConfig = Field(default_factory=MissionConfig)
    mapping: MappingConfig = Field(default_factory=MappingConfig)
    fleet: FleetConfig = Field(default_factory=FleetConfig)
    charging: ChargingConfig = Field(default_factory=ChargingConfig)
    billing: BillingConfig = Field(default_factory=BillingConfig)
    tenant: TenantConfig = Field(default_factory=TenantConfig)
    curbside: CurbsideConfig = Field(default_factory=CurbsideConfig)
    teleop: TeleopConfig = Field(default_factory=TeleopConfig)
    floor: MultiFloorConfig = Field(default_factory=MultiFloorConfig)
    emergency: EmergencyConfig = Field(default_factory=EmergencyConfig)
    gate: GateConfig = Field(default_factory=GateConfig)
    coop: CoopConfig = Field(default_factory=CoopConfig)
    v2g: V2GConfig = Field(default_factory=V2GConfig)
    operations: OperationsConfig = Field(default_factory=OperationsConfig)
    can: CANConfig = Field(default_factory=CANConfig)
    sensor: SensorConfig = Field(default_factory=SensorConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    ota: OTAConfig = Field(default_factory=OTAConfig)
    csms: CSMSConfig = Field(default_factory=CSMSConfig)
    acoustic: AcousticConfig = Field(default_factory=AcousticConfig)
    odd: ODDConfig = Field(default_factory=ODDConfig)
    dssad: DSSADConfig = Field(default_factory=DSSADConfig)
    digitalkey: DigitalKeyConfig = Field(default_factory=DigitalKeyConfig)
    wpt: WPTConfig = Field(default_factory=WPTConfig)
    inspection: InspectionConfig = Field(default_factory=InspectionConfig)
    hdmap: HDMapConfig = Field(default_factory=HDMapConfig)
    selfcal: SelfCalConfig = Field(default_factory=SelfCalConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Give process environment values precedence over file values."""
        del settings_cls, dotenv_settings
        return env_settings, init_settings, file_secret_settings


def _read_yaml_mapping(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise ConfigurationError(f"Configuration file does not exist: {path}")
    if path.stat().st_size > MAX_CONFIG_BYTES:
        raise ConfigurationError(
            f"Configuration file exceeds the {MAX_CONFIG_BYTES}-byte safety limit: {path}"
        )

    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Unable to read configuration file {path}: {exc}") from exc

    if document is None:
        return {}
    if not isinstance(document, Mapping):
        raise ConfigurationError(f"Configuration root must be a mapping: {path}")
    if not all(isinstance(key, str) for key in document):
        raise ConfigurationError(f"Configuration keys must be strings: {path}")
    return document


def load_config(path: Path | None = None) -> ProjectConfig:
    """Load validated settings from YAML, then apply environment overrides."""
    values = {} if path is None else dict(_read_yaml_mapping(path))
    return ProjectConfig(**values)


__all__ = [
    "MAX_CONFIG_BYTES",
    "BevConfig",
    "BillingConfig",
    "CameraHealthConfig",
    "ChargingConfig",
    "ConfigurationError",
    "CoopConfig",
    "CurbsideConfig",
    "EmergencyConfig",
    "FleetConfig",
    "GateConfig",
    "GeometryConfig",
    "InferenceConfig",
    "LoggingConfig",
    "MappingConfig",
    "MissionConfig",
    "MultiFloorConfig",
    "OTAConfig",
    "OccupancyConfig",
    "OccupancyForecastConfig",
    "ParkingControlConfig",
    "ParkingPlannerConfig",
    "ParkingSlotConfig",
    "PathsConfig",
    "ProjectConfig",
    "RiskConfig",
    "RobustnessConfig",
    "RuntimeConfig",
    "SafetyConfig",
    "SensorConfig",
    "TeleopConfig",
    "TenantConfig",
    "TrackingConfig",
    "load_config",
]
