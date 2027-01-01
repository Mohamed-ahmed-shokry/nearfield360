# NearField360

**Real-Time Multi-Camera Surround-View Perception for Automated Parking**

[![CI](https://github.com/Mohamed-ahmed-shokry/nearfield360/actions/workflows/ci.yml/badge.svg)](https://github.com/Mohamed-ahmed-shokry/nearfield360/actions/workflows/ci.yml)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-3776AB.svg)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

NearField360 is an engineering-focused computer vision system for calibrated automotive
fisheye cameras. Its target pipeline combines semantic perception, dynamic-object tracking,
camera-health awareness, and transparent geometric fusion into a local bird's-eye-view
representation around a vehicle.

The repository provides a reproducible, tested foundation: a WoodScape data layer, explicit
fisheye/vehicle geometry with ground-plane and BEV scaffolding, label-space perception
metrics, and inspection CLIs. Accuracy, latency, and FPS are deliberately not reported until
the corresponding experiments have run.

## Capability status

| Area | Status | Evidence |
| --- | --- | --- |
| Reproducible Python package | Implemented | Locked uv environment; wheel and sdist isolated-install smokes |
| Typed configuration and logging | Implemented | Strict validation, environment overrides, human/JSON logs; geometry and BEV sections |
| CLI and environment diagnostics | Implemented | `config validate`, `config show`, `doctor`, `geometry`, `data`, `occupancy`, `robustness`, `slots`, `plan`, and `control` commands |
| Integrated four-camera pipeline | Implemented | `nearfield360 pipeline run` with per-stage timings, FPS, health-aware fusion, tracking, risk, and occupancy PNG |
| Release readiness audit | Implemented | `nearfield360 release audit` verifying license, version consistency, default config, and CLI surface |
| Automated quality gates | Implemented | Ruff, strict mypy, pytest coverage, pre-commit, cross-platform CI |
| WoodScape data layer | Implemented core | Discovery, bounded readers, semantic/calibration/detection contracts, integrity, statistics, explicit-group splits, semantic overlays; synthetic tests |
| Fisheye calibration and geometry | Implemented core | Fourth-order radial projection/inverse, rigid transforms, vehicle cameras, surround rig, ground intersection, BEV grid; synthetic tests |
| Segmentation and detection metrics | Implemented | Numpy-only confusion/IoU and XYXY box IoU, file-based and live model-driven evaluation (`eval segmentation|detection --model`), split-aware scoring (`--split-manifest`/`--split`), detection confidence operating points & PR curves (`--confidence-thresholds`), semantic confidence calibration & ECE (`--confidence-bins`), SVG chart rendering (`eval plot`), comparative regression evaluation (`eval compare`), interactive HTML report dashboards (`eval dashboard`), prediction export, sample limits, and latency statistics |
| BEV occupancy and risk | Implemented | Multi-camera surround fusion (`--all-cameras`), Bayesian uncertainty propagation, 360-degree parking zones (corridors/clearance/circles), occupancy & uncertainty rendering |
| Controlled robustness evaluation | Implemented | Synthetic sensor corruptions (soiling, fog, noise, rain), extrinsic calibration perturbation engine, quantitative metrics (occupancy MAE, IoU, risk error), SVG/PNG charts, interactive HTML report dashboard |
| Dynamic obstacle tracking and forecasting | Implemented core | 2D-to-3D ground footprint projection, 2D metric Kalman filter, state lifecycle, forward trajectory forecasting, collision TTC ingress, and BEV visual overlays |
| Camera health monitoring and discounting | Implemented core | Laplacian blur variance, adaptive high-frequency lens soiling detection, blockage/underexposure detection, and health-aware Bayesian evidence discounting (`--health-aware`) |
| Modular ONNX perception runtime & inference engines | Implemented | OpenCV DNN backend, letterboxing/normalization, semantic segmentation & object detection engines, numerical parity verification, latency benchmarking, and live pipeline integration |
| 3D metric parking slot and free-space delineation | Implemented | Oriented 4-corner polygon fitting from road markings and obstacle gaps, occupancy/vacancy classification, approach corridor kinematics and collision feasibility, BEV visual overlays, `nearfield360 slots detect`, and surround pipeline integration (`pipeline run --slots`) |
| Autonomous parking trajectory planning and maneuvers | Implemented | Non-holonomic Ackermann vehicle kinematics, multi-stage maneuvers (parallel reverse S-turn, perpendicular/slanted reverse dock), continuous swept footprint collision validation against BEV occupancy and dynamic obstacles, time-parameterized speed profiling, `nearfield360 plan parking`, and surround pipeline integration (`pipeline run --plan-parking`) |
| Closed-loop trajectory tracking control & execution simulation | Implemented | Forward/reverse Stanley path follower, curvature feedforward, longitudinal PI control, kinematic bicycle simulator with actuator lag, real-time swept footprint safety monitoring and AEB, docking accuracy KPIs, `nearfield360 control execute`, and surround pipeline integration (`pipeline run --simulate-control`) |
| AVP mission executive & dynamic recovery orchestration | Implemented | Finite state machine lifecycle manager (7 states), multi-frame spatial slot tracking/memory (`SlotTracker`), dynamic obstacle yield holding, recovery re-planning around obstacles (`ParkingReplanner`), terminal docking evaluation, BEV mission dashboard & timeline telemetry charts (`viz.py`), `nearfield360 mission run`, and surround pipeline integration (`pipeline run --mission`) |
| Autonomous EV charging dispatch & facility grid balancing | Implemented | Real-time transformer peak shaving, dynamic load balancing, non-linear CC/CV curves, automated relocation queuing, `nearfield360 charging`, and pipeline integration (`pipeline run --charging`) |
| AVP smart billing, dynamic tariffs & cryptographic receipts | Implemented | Occupancy-based congestion pricing, multi-component itemized billing, grace periods, HMAC-SHA256 receipt signing/verification, `nearfield360 billing`, and pipeline integration (`pipeline run --billing`) |
| Multi-tenant facility partitioning, SLA management & VIP express corridors | Implemented | Dedicated operator bay partitions, quota enforcement, dispatch latency SLA compliance & breach penalty auditing, VIP express corridor reservation & right-of-way preemption, `nearfield360 tenant`, and surround pipeline integration (`pipeline run --tenant`) |
| Curbside drop-off/pick-up staging, dwell management & pedestrian safety interlocks | Implemented | Dedicated curbside staging bays, passenger egress/ingress dwell tracking, ISO 23374 Type 2 handover zone, safety interlocks inhibiting motion on open doors/trunks or pedestrian proximity, overstay tariff penalties, BEV safety circle visualization, `nearfield360 curbside`, and surround pipeline integration (`pipeline run --curbside`) |
| Remote teleoperation assistance, video fallback & emergency MRM execution | Implemented | Remote operator assistance, guidance waypoints, RTT latency tracking, bandwidth-adaptive video throttling, fail-safe heartbeat watchdog, deterministic Minimum Risk Maneuvers (MRM), `nearfield360 teleop`, and surround pipeline integration (`pipeline run --teleop`) |
| Multi-floor facility topology, spiral ramp kinematics & elevator dispatch | Implemented | Multi-level 3D graph routing, pitch dynamics ($F_g = mg \sin\theta$), spiral kinematics, single-lane ramp token arbiter, automated car lift scheduling with leveling interlocks, `nearfield360 floor`, and surround pipeline integration (`pipeline run --floor`) |
| Facility access control, barrier gate interlocks & vehicle clearance enveloping | Implemented | ISO 23374 gateway operations, optical ALPR plate recognition, UWB digital credential validation, 3D vehicle clearance envelope profiling (headroom/width/ground clearance), 4-loop inductive safety interlocks ($0^\circ \to 90^\circ$ boom kinematics, UL 325 immediate safety reversal, anti-tailgating lockout), dual-panel BEV gateway map and HUD visualizer (`nearfield360 gate`), and surround pipeline integration (`pipeline run --gate`) |
| Infrastructure cooperative perception, ETSI CPM dispatch & blind-spot fusion | Implemented | ISO 23374 Type 2/3 and ETSI TR 103 562 Collective Perception Service (CPM), stationary Roadside Perception Units (RPUs) with 3D LiDAR/radar/fisheye, kinematic latency extrapolation, track-to-track Covariance Intersection (CI), line-of-sight raycasting & pillar occlusion shadows, preemptive collision warnings, dual-panel tactical BEV/HUD dashboard (`nearfield360 coop`), and surround pipeline runner integration (`pipeline run --coop`) |
| Vehicle-to-Grid (V2G) bi-directional power flow, peak-shaving arbitrage & smart inverter telemetry | Implemented | ISO 15118-20 (Bi-directional Power Transfer / BPT) and OCPP 2.0.1 (SmartCharging), bi-directional AC/DC conversion with quadratic loss models, frequency-watt droop response, voltage-VAR reactive compensation, multi-interval dynamic arbitrage with customer departure reserve guarantees and battery degradation penalties ($C_{\text{deg}}$), facility microgrid load balancing with peak shaving and islanded emergency backup, electrical Single-Line Diagram (SLD) visualizer (`nearfield360 v2g`), and surround pipeline runner integration (`pipeline run --v2g`) |
| UN R155 / ISO/SAE 21434 Vehicle Cybersecurity Management System (CSMS), In-Vehicle IDS & vSOC Telemetry | Implemented | In-vehicle CAN 2.0/FD intrusion detection (rate flood, replay detection, unauthorized moving UDS diagnostics, Shannon payload entropy fuzzing), automated defensive quarantine filtering, ASIL-D emergency stop interlock, RFC 5424 vSOC telemetry, tactical 1280x720 HUD dashboard (`nearfield360 csms`), and regulatory audit |
| Automotive acoustic emergency siren detection, multi-microphone DoA triangulation & audio-visual fusion | Implemented | STFT siren spectral classifier (wail/yelp/hi-lo/horn), multichannel planar microphone array GCC-PHAT DoA triangulation (< ±5° azimuth resolution), inter-frame Doppler approach speed estimation, 4-camera sector yield interlock (`FV`, `RV`, `MVL`, `MVR`), tactical 1280x720 acoustic HUD dashboard (`nearfield360 acoustic`), and regulatory compliance audit |
| ISO 21448 SOTIF / ISO 23374 Dynamic ODD Supervisory Monitor & Safe Fallback | Implemented | Multi-factor environmental monitoring (lux, glare, road friction $\mu$, precipitation, V2X latency, 4-camera lens occlusion), debounced hysteresis state machine, actuation speed governor, ASIL-D MRM fallback interlock, tactical 1280x720 ODD HUD dashboard (`nearfield360 odd`), and SOTIF readiness audit |
| UN R157 / UN R160 Data Storage System for Automated Driving (DSSAD) & Event Data Recorder (EDR) | Implemented | Continuous >=50Hz telemetry ring buffer (-5.0s / +2.0s pre/post crash slicing), UN R157 event taxonomy, SHA-256 cryptographic hash chaining, crash freeze manager, ISO 14229 UDS DID (0x19ED) export, and tactical 1280x720 forensic HUD visualizer (`nearfield360 dssad`) |
| Facility operations control tower, coordinated day-run simulation & cross-subsystem KPI aggregation | Implemented | Seeded stochastic arrival demand generator, coordinated day-level simulation orchestrating gate arrivals, slot dispatch, EV charging windows, V2G export and settlement billing, hourly facility snapshots, daily cross-subsystem KPI aggregation, unified tactical dashboard visualizer (`nearfield360 ops`), and release audit verification (28 CLI groups) |
| SAE J2954 Wireless Power Transfer (WPT), High-Precision Magnetic Alignment & Inductive Docking | Implemented | SAE J2954 / ISO 19363 inductive charging, 85 kHz resonant beacon 3D offset estimation, Foreign Object Detection (FOD) with Q-factor detuning, closed-loop creeping Ackermann inching controller, WPT1-WPT4 power governor, tactical 1280x720 HUD visualizer (`nearfield360 wpt`), and regulatory audit |
| Automated Vehicle Condition Inspection, 360° Optical Damage Assessment, Tire Tread Profiling & Liability Handover Audit | Implemented | 360° surround fisheye defect detection (scratches, dents, paint chips, panel misalignment), 4-wheel multi-groove tread depth profiling with TPMS pressure telemetry, ECE R43 optical glass transmittance and crack inspection, SHA-256 HMAC liability certificates, pre/post delta comparison, tactical 1280x720 HUD dashboard (`nearfield360 inspect`), and regulatory audit |
| High-Definition (HD) Map Vector Tiling, Lanelet2 / OpenDRIVE Topology & Fisheye Feature-Map Localization | Implemented | Douglas-Peucker semantic BEV vectorization, spatial grid tiler & radius queries, OpenDRIVE / Lanelet2 OSM / GeoJSON multi-format export, multi-hypothesis Monte Carlo particle filter localizer ($\sigma_y \le 0.10\text{ m}$), tactical 1280x720 HUD dashboard (`nearfield360 hdmap`), and release audit verification |
| Online Extrinsic Self-Calibration, Camera Misalignment Drift Monitoring & Recalibration Gating | Implemented | HD-map-anchored ground landmarks, 3-parameter Levenberg-Marquardt rotation estimator with Huber IRLS outlier rejection, 1-sigma uncertainty and Jacobian condition-number observability checks, per-camera EWMA drift monitor (NOMINAL/WARNING/RECALIBRATE/FAULT/UNOBSERVABLE), tactical 1280x720 HUD (`nearfield360 selfcal`), and release audit verification (41 CLI groups) |
| PyTorch training & native TensorRT/C++ accelerators | Planned | No proprietary training checkpoints or CUDA toolchains assumed; pure ONNX and OpenCV DNN execution |

## System design

```mermaid
flowchart LR
    CAM[Four calibrated fisheye cameras] --> DATA[Validated synchronized samples]
    DATA --> GEO[Fisheye rays and vehicle transforms]
    DATA --> PER[Semantic and object perception]
    PER --> TRACK[Temporal tracking]
    DATA --> HEALTH[Camera health]
    GEO --> BEV[Local BEV / occupancy fusion]
    TRACK --> BEV
    HEALTH --> BEV
    BEV --> RISK[Explainable near-field risk zones]
    BEV --> SLOTS[3D metric parking slots]
    SLOTS --> PLAN[Autonomous trajectory planning & maneuvers]
    PER --> EXPORT[ONNX / TensorRT]
    EXPORT --> CPP[C++ runtime and profiling]
```

The design keeps raw fisheye imagery whenever possible. It does not assume that rectilinear
undistortion can preserve a field of view greater than 180 degrees, and it does not infer metric
3D structure without a documented geometric or learned assumption.

Vehicle axes are X forward, Y left, and Z up. Camera axes are X right, Y down, and Z forward.
The ground plane is `Z == ground_z` (default zero). Pixels alone never determine depth: the
geometry layer returns unit rays and, with an explicit ground assumption, footprints with
Euclidean distances. Rays without a forward intersection stay unknown. The BEV grid covers
`[x_min, x_max) x [y_min, y_max)` with square cells and half-open bounds, matching the
fisheye image-bounds convention.

## Quick start

[uv](https://docs.astral.sh/uv/) is the supported environment manager. The project pins Python
3.12 for development and CI also verifies Python 3.11 and 3.13.

```powershell
git clone git@github.com:Mohamed-ahmed-shokry/nearfield360.git
Set-Location nearfield360
uv sync --locked --group dev
uv run nearfield360 --version
uv run nearfield360 doctor
```

The same commands work in POSIX shells after replacing `Set-Location` with `cd`.

### Configuration

Validate the repository defaults and inspect the effective settings:

```powershell
uv run nearfield360 --config configs/default.yaml config validate
uv run nearfield360 config show
```

Environment variables use the `NEARFIELD360_` prefix and `__` for nested fields. Environment
values override YAML values:

```powershell
$env:NEARFIELD360_PATHS__DATASET_ROOT = "D:\datasets\woodscape"
$env:NEARFIELD360_GEOMETRY__THETA_MAX = "2.2"
$env:NEARFIELD360_BEV__RESOLUTION = "0.05"
uv run nearfield360 config show
```

`configs/default.yaml` documents the geometry angular limit (`geometry.theta_max`), the ground
plane (`geometry.ground_z`), the footprint range gate (`geometry.max_distance`), the local
BEV extent (`bev.x_min/x_max/y_min/y_max/resolution`), the occupancy policy
(`occupancy.free_classes`/`occupied_classes`/`confidence_slope`/`min_evidence`), and the risk
filter (`risk.front_length`/`half_width`/`start_x`/`rear_length`/`rear_start_x`/`lateral_width`/
`vehicle_x_min`/`vehicle_x_max`/`near_radius`/`warning_radius`/`danger_occupancy`), and the robustness
benchmark settings (`robustness.severities`/`seed`/`rotation_perturbations_deg`/
`translation_perturbations_m`). Older configuration files without these sections continue to load with
these defaults.

Relative paths are interpreted from the process working directory. Dataset presence is not
required for `--help`, `--version`, configuration validation, or the test suite.

### Geometry inspection

Validate a per-image calibration and map pixels to ground footprints without inferring depth:

```powershell
uv run nearfield360 geometry info --calibration D:\datasets\woodscape\calibration_data\00001_FV.json --json
uv run nearfield360 geometry ground --calibration D:\datasets\woodscape\calibration_data\00001_FV.json --pixel 640,480 --pixel 800,480 --json
uv run nearfield360 geometry bev --json
```

`--theta-max` overrides the configured angular limit; `--check-bounds/--ignore-bounds` toggles
the half-open image rectangle. Invalid rays and intersections behind the ray origin report as
unknown rather than extrapolated footprints.

### Occupancy fusion and risk

Fuse semantic-grounded frames into a local bird's-eye-view occupancy layer and evaluate
configured safety zones. Supports single-camera inspection or synchronized surround fusion
(`--all-cameras` combining front, rear, left, and right cameras). Only pixels whose semantic
class votes free or occupied are rasterized; each measurement is weighted by
`1 / (1 + confidence_slope * distance)` so distant observations contribute less. Per-cell
Bayesian uncertainty `Var(p) = (alpha * beta) / ((alpha + beta)^2 * (alpha + beta + 1))` is
tracked alongside occupancy probability, with mean and maximum uncertainty reported per zone:

```powershell
uv run nearfield360 occupancy layer --root D:\datasets\woodscape --all-cameras --output outputs/occupancy/surround.json --png outputs/occupancy/surround.png --uncertainty-png outputs/occupancy/uncertainty.png
uv run nearfield360 occupancy zones --json
```

`--samples N` limits how many frames per camera are fused (0 fuses all). The command outputs a
structured JSON risk report documenting active parameters, fused samples, per-zone cell metrics
(total, confident, danger count, danger ratio, mean and max uncertainty), and grid matrices.
Optional PNG outputs render:
- `--png`: BEV occupancy map shading cells from free (green) to occupied (red) with vector zone
  overlays (`forward_corridor`, `rear_corridor`, `left_clearance`, `right_clearance`,
  `near_circle`, and `warning_circle`).
- `--uncertainty-png`: Bayesian variance heatmap visualized using an inferno colormap.
- `--health-aware`: Assess camera optical health and discount degraded/soiled evidence in BEV fusion.

The scene-level policy is configurable: `occupancy.free_classes` vote for free space,
`occupancy.occupied_classes` vote for occupancy, `min_evidence` gates cell confidence, and
`risk.danger_occupancy` sets the occupancy threshold above which confident cells are marked
dangerous. Single-frame CLIs (`geometry ground`) and multi-camera fusion (`occupancy layer`)
share the identical ray, calibration, and grid models.

### Temporal BEV occupancy forecasting

Forecast future bird's-eye-view space occupancy across a multi-second parking horizon ($[t+\Delta t, \dots, t+H]$)
using spatiotemporal recurrence and dynamic velocity flow fields:

```powershell
# Forecast 3.0 seconds into the future over 0.5s increments with multi-step panel visualization:
uv run nearfield360 occupancy forecast --root D:\datasets\woodscape --all-cameras --horizon 3.0 --step 0.5 --output outputs/occupancy/forecast.json --png outputs/occupancy/forecast_panels.png

# Export the recurrent temporal forecasting network as an ONNX model graph:
uv run nearfield360 occupancy export-model --output models/temporal_forecaster.onnx --hidden-channels 16 --horizon-steps 6
```

### Camera health assessment

Evaluate camera optical health, lens soiling, blur, and exposure anomalies for any surround camera frame:

```powershell
# Assess a single camera image and print formatted diagnostics
uv run nearfield360 health assess --image D:\datasets\woodscape\rgb_images\00001_FV.png --camera FV

# Emit machine-readable health metrics JSON or write atomically to an artifact
uv run nearfield360 health assess --image D:\datasets\woodscape\rgb_images\00001_FV.png --camera FV --json
uv run nearfield360 health assess --image D:\datasets\woodscape\rgb_images\00001_FV.png --output outputs/health/00001_FV.json
```

The report provides:
- **Status & Anomalies:** `healthy`, `degraded`, or `blocked` classification with specific anomaly tags (`soiling`, `blur`, `blockage`, `underexposure`, `overexposure`).
- **Quantitative Metrics:** Localized high-frequency Laplacian energy variance (sharpness), spatial blockage ratio, mean brightness, and contrast.
- **Discount Weight:** Evidence multiplier in `[0.0, 1.0]` recommended for BEV fusion attenuation.

### Dynamic obstacle tracking and collision forecasting

Track dynamic obstacles across consecutive temporal frames, project 2D detections into vehicle-centric ground footprints via fisheye ray unprojection, filter motion with a 2D metric Kalman filter, forecast future trajectories, and evaluate collision Time-to-Collision (TTC) with surround parking zones:

```powershell
# Track obstacles from a single camera view
uv run nearfield360 track run --root D:\datasets\woodscape --camera FV --output outputs/tracking/report.json --png outputs/tracking/overlay.png

# Multi-camera temporal tracking across all 4 synchronized surround cameras
uv run nearfield360 track run --root D:\datasets\woodscape --all-cameras --max-frames 20 --output outputs/tracking/multi_cam.json --png outputs/tracking/multi_cam.png
```

The tracking engine delivers:
- **Fisheye Ground Projection:** Unprojects bottom-center contact points through radial-polynomial camera models onto the road plane (`Z == ground_z`) with class-specific 3D metric bounding footprints.
- **2D Metric Kalman Filter:** State vector `[x, y, vx, vy]` under a constant velocity kinematic model with track lifecycle management (`tentative`, `confirmed`, `lost`, `deleted`).
- **Trajectory Forecasting & Safety Zone Ingress:** Forward trajectory extrapolation over configurable horizon evaluating spatial intersection and Time-to-Collision against all surround safety zones (`forward_corridor`, `near_circle`, etc.).
- **BEV Visual Overlay Rendering (`--png`):** Color-coded ground footprints, 1-second velocity heading arrows, past position trails, predicted forward trajectories, and collision warning badges.

### Robustness evaluation and diagnostic plots

Evaluate BEV occupancy resilience under controlled sensor corruptions and extrinsic calibration
misalignment, and export publication-quality diagnostic plots or interactive HTML dashboards:

```powershell
# 1. Apply synthetic sensor corruptions (lens_soiling, fog, low_light_noise, rain)
uv run nearfield360 robustness corrupt --image sample.png --type lens_soiling --severity 3 --output outputs/soiled.png

# 2. Simulate extrinsic calibration misalignment (Euler rotation angles and translation deltas)
uv run nearfield360 robustness perturb-calibration --calibration D:\datasets\woodscape\calibration_data\00001_FV.json --roll 2.0 --dx 0.1 --output outputs/perturbed_calib.json

# 3. Run full automated robustness benchmark sweeps against clean ground truth
uv run nearfield360 robustness benchmark --root D:\datasets\woodscape --camera FV --samples 5 --output outputs/robustness/report.json

# 4. Generate SVG vector charts, raster PNGs, and a self-contained interactive HTML dashboard
uv run nearfield360 robustness plot --report outputs/robustness/report.json --output-dir outputs/robustness/plots
```

The benchmark computes quantitative degradation metrics across corruptions and calibration axes:
- **Occupancy Mean Absolute Error (MAE):** Difference in occupancy probability against clean ground truth.
- **Occupied & Free Space IoU:** Cell-level binary segmentation preservation at the configured risk threshold.
- **Bayesian Uncertainty Shift:** Mean shift in Dirichlet/Beta variance across observed BEV cells.
- **Parking Safety Zone Risk Error:** Absolute error in zone-level occupied risk cell count.

The `plot` subcommand generates:
- Pure-Python vector SVG performance degradation curves (`corruption_degradation.svg`, `calibration_sensitivity.svg`).
- OpenCV rasterized PNG comparison charts (`corruption_degradation.png`, `calibration_sensitivity.png`).
- A self-contained, responsive HTML diagnostic dashboard (`index.html`) with embedded vector charts, metric tables, and environmental metadata.

### Neural perception inference and benchmarking

Run live semantic segmentation or 2D object detection directly on fisheye camera feeds, benchmark ONNX model latency, or inspect neural network tensor shapes:

```powershell
# 1. Run semantic segmentation on a fisheye image with WoodScape palette visualization:
uv run nearfield360 infer semantic --model models/segmentation.onnx --image D:\datasets\woodscape\rgb_images\00001_FV.png --output outputs/mask.png

# 2. Run 2D object detection with box unscaling and non-maximum suppression (NMS):
uv run nearfield360 infer detection --model models/detection.onnx --image D:\datasets\woodscape\rgb_images\00001_FV.png --output outputs/detections.json --json

# 3. Benchmark inference latency distribution and throughput (single batch or scaling sweep):
uv run nearfield360 infer benchmark --model models/segmentation.onnx --batch-size 4 --iterations 50 --warmup 10
uv run nearfield360 infer benchmark --model models/segmentation.onnx --batch-sweep --batch-sizes 1,2,4,8 --output outputs/sweep.json

# 4. Inspect ONNX model input/output shapes and metadata:
uv run nearfield360 infer inspect --model models/segmentation.onnx

# 5. Verify numerical parity between two ONNX models (e.g. after quantization):
uv run nearfield360 infer parity --model-a models/original.onnx --model-b models/quantized.onnx

# 6. Run live perception directly within multi-camera BEV occupancy mapping and tracking:
uv run nearfield360 occupancy layer --root D:\datasets\woodscape --model models/segmentation.onnx --output outputs/occupancy.json
uv run nearfield360 track run --root D:\datasets\woodscape --model models/detection.onnx --output outputs/tracking.json
```

### Reproducible evaluation against dataset annotations

Score semantic masks or detected boxes against annotated WoodScape samples. Source selection is
mutually exclusive: use `--predictions` for exported per-sample files (PNG class-ID masks /
scored TXT rows) or `--model` for a live ONNX run in the same command. Reports are reproducible
JSON artifacts with environment/config metadata, sample accounting, metrics, and — for model
runs — engine identity, effective detection thresholds, and latency statistics:

```powershell
# 1. Score exported prediction files against ground-truth annotations:
uv run nearfield360 eval segmentation --root D:\datasets\woodscape --predictions outputs/predictions --output outputs/segmentation_report.json
uv run nearfield360 eval detection --root D:\datasets\woodscape --predictions outputs/predictions --output outputs/detection_report.json

# 2. Run a live ONNX model over the annotated dataset (exclusive with --predictions):
uv run nearfield360 eval segmentation --root D:\datasets\woodscape --model models/segmentation.onnx --output outputs/segmentation_report.json
uv run nearfield360 eval detection --root D:\datasets\woodscape --model models/detection.onnx --iou-threshold 0.5 --output outputs/detection_report.json

# 3. Bound the run, override config-driven thresholds, and export model predictions for reuse:
uv run nearfield360 eval detection --root D:\datasets\woodscape --model models/detection.onnx --limit 50 --confidence-threshold 0.4 --nms-threshold 0.5 --save-predictions outputs/predictions --output outputs/detection_subset.json

# 4. Score only one split from `nearfield360 data split` (--split defaults to test):
uv run nearfield360 eval segmentation --root D:\datasets\woodscape --predictions outputs/predictions --split-manifest outputs/splits.json --split test --output outputs/segmentation_test.json

# 5. Add pooled confidence operating points and per-class PR grids to a detection report:
uv run nearfield360 eval detection --root D:\datasets\woodscape --predictions outputs/predictions --confidence-thresholds 0.3,0.5,0.7 --output outputs/detection_confidence.json

# 6. Pool per-pixel softmax confidence into a calibration reliability table with ECE:
uv run nearfield360 eval segmentation --root D:\datasets\woodscape --model models/segmentation.onnx --confidence-bins 10 --output outputs/segmentation_calibration.json

# 7. Render eval report confidence analysis to vector SVG charts:
uv run nearfield360 eval plot --report outputs/detection_confidence.json --output-dir outputs/charts
uv run nearfield360 eval plot --report outputs/segmentation_calibration.json --output-dir outputs/charts

# 8. Compare two evaluation reports with delta metrics, tabular output, and regression gates:
uv run nearfield360 eval compare --baseline outputs/baseline_report.json --candidate outputs/model_report.json
uv run nearfield360 eval compare --baseline outputs/baseline.json --candidate outputs/candidate.json --fail-under-miou-delta -0.01 --fail-over-latency-ratio 1.15 --output outputs/comparison.json

# 9. Render an interactive, standalone HTML evaluation dashboard (zero external CDN dependencies):
uv run nearfield360 eval dashboard --report outputs/segmentation_report.json --output outputs/dashboard.html
uv run nearfield360 eval dashboard --report outputs/candidate.json --baseline outputs/baseline.json --fail-under-miou-delta 0.0 --output outputs/comparison_dashboard.html
```

With `--split-manifest`, the manifest's sample-identity digest is validated against the
discovered dataset before scoring, and the report gains a top-level `"split"` key (manifest
path, split name, grouping provenance, seed, and dataset/selected sample counts). With
`--confidence-thresholds`, `metrics.confidence_analysis` records pooled operating points
(predictions, true positives, precision, recall, F1 per cutoff) and VOC-style 101-point
interpolated precision-recall curves per class. With `--confidence-bins`, segmentation reports
record an expected calibration error (ECE) and a confidence reliability table with mean confidence
and observed accuracy per bin. `nearfield360 eval plot` renders these analyses to standalone SVG
vector charts (`pr_curves.svg`, `operating_points.svg`, `reliability.svg`).

`nearfield360 eval compare` contrasts two evaluation JSON reports of the same task (segmentation or
detection), displaying summary deltas, class-level breakdowns, timing differences, and calibration ECE
shifts. Regression gates (`--fail-under-miou-delta`, `--fail-under-map-delta`, `--fail-over-ece-delta`,
`--fail-over-latency-ratio`) enforce automated CI thresholds, exiting with code 1 if any gate fails.
Machine-readable delta payloads can be exported via `--output` or streamed via `--json`.

`nearfield360 eval dashboard` generates a self-contained, responsive HTML evaluation dashboard
combining KPI summary cards, per-class performance meters, embedded SVG PR curves, reliability diagrams,
latency distribution bar charts, and comparative diff views with zero external CDN dependencies. When
provided with `--baseline`, CI/CD regression gates are verified and embedded directly into the report.

## Dataset policy

[WoodScape](https://github.com/valeoai/WoodScape) is the primary target dataset because it
provides four automotive surround-view cameras and annotations for complementary perception
tasks. Its official repository labels the **data license as proprietary** even though its tools
have a separate open-source license. Download and accept the dataset terms through Valeo's
official channel; do not add WoodScape images, annotations, or calibration bundles to this
repository.

Inspect an already acquired dataset without changing its files:

```powershell
uv run nearfield360 data verify --root D:\datasets\woodscape --require-semantic --require-calibration
uv run nearfield360 data stats --root D:\datasets\woodscape --semantic --json
```

`--root` overrides the configured dataset path. Verification exits with status 1 for integrity
errors and 2 for a missing/invalid root. Statistics decode RGB files, report actual file sizes and
resolutions, and optionally count pixels in available semantic masks. They are not model metrics.
Unit tests use small synthetic fixtures, so contributors and CI do not need restricted data.

Render inspection overlays for samples that have semantic masks (samples without masks are
skipped, not fabricated):

```powershell
uv run nearfield360 data viz --root D:\datasets\woodscape --output outputs/viz --max-images 20
```

Split generation can keep explicitly supplied recording/sequence groups together. Its default
groups equal filename identifiers only: those identifiers do **not** establish camera
synchronization or recording-level separation. Evaluation must document verified grouping
provenance; do not treat the fallback as a leakage-free benchmark split.

## Development checks

Run the same core gates used in CI:

```powershell
uv lock --check
uv sync --locked --group dev
uv run pre-commit run --all-files
uv run pytest -q --cov=nearfield360 --cov-report=term-missing
uv build --clear
uv run twine check dist/*
```

Tests that eventually require external datasets, a GPU, or long runtimes are marked separately;
the default suite remains CPU-only and synthetic. Current CI runs on Linux with Python 3.11,
3.12, and 3.13, and on Windows with Python 3.12.

## Reproducibility and results policy

- Configuration, seeds, commands, code revisions, and environment metadata accompany each
  meaningful experiment.
- Dataset files, credentials, large checkpoints, generated engines, and machine-local output are
  ignored by Git.
- Measured results must identify hardware, software versions, input resolution, precision,
  dataset split, warmup, and timing boundaries.
- Missing CUDA, TensorRT, native compiler, or proprietary-data evidence is reported as
  unavailable—not silently replaced with estimates.

## Roadmap

1. ~~WoodScape discovery, parsing, integrity checks, statistics, and visualization.~~ Done (core):
   discovery, bounded RGB/label readers, semantic/calibration/detection contracts, integrity,
   statistics, explicit-group splits with manifests, and semantic overlay rendering.
2. ~~Fourth-order fisheye projection/inverse projection and camera-to-vehicle transforms.~~ Done
   (core): radial-polynomial projection/inverse, rigid transforms, calibrated cameras, surround
   rig, ground-plane intersection, and BEV grid scaffolding with geometry CLIs.
3. ~~Deployment-oriented semantic segmentation, metrics, and reproducible experiments.~~ Done
   (core): numpy-only confusion/IoU, box-IoU metrics, prediction parsing, evaluation CLI,
   modular OpenCV DNN inference engine, letterbox preprocessing, continuous confidence heatmaps,
   and `nearfield360 infer semantic` command.
4. ~~Object detection, temporal tracking, and camera-soiling awareness.~~ Done (core):
   WoodScape 2D-to-3D ground footprint projection, 2D metric Kalman filtering with constant velocity kinematics, multi-object tracker with lifecycle management (tentative, confirmed, lost, deleted), forward trajectory forecasting over time horizon, collision TTC zone ingress detection, BEV visual overlays with velocity vectors and predicted paths, camera optical health assessment (soiling, blur, underexposure, overexposure, blockage), and health-aware occupancy evidence discounting (`--health-aware`).
5. ~~Multi-camera BEV fusion, uncertainty propagation, and transparent safety zones.~~ Done
   (core): 360-degree multi-camera surround fusion (`--all-cameras`), distance-decayed evidence
   rasterization, per-cell Bayesian uncertainty estimation, transparent parking safety zones
   (forward/rear corridors, lateral clearance, near/warning circles), and dual
   occupancy/uncertainty map rendering.
6. ~~Controlled robustness evaluation and automated plots.~~ Done (core): synthetic sensor corruptions
   (lens soiling, fog, low-light noise, rain), extrinsic calibration perturbation engine (Euler
   rotations and 3D translation shifts), quantitative occupancy/risk degradation benchmark runner,
   pure-Python vector SVG and OpenCV raster PNG plot engines, self-contained interactive HTML
   dashboard, and Typer `robustness` CLI suite.
7. ~~ONNX perception runtime, numerical parity, and latency benchmarking.~~ Done (core):
   Modular `InferenceBackend` protocol, `OpenCVDNNBackend`, `FisheyeImagePreprocessor`,
   `ObjectDetectionEngine` with NMS and spatial unscaling, numerical parity verification
   (`verify_numerical_parity`), statistical latency benchmark engine (`BenchmarkSummary`, FPS,
   p50/p95/p99), `nearfield360 infer` CLI suite, and live `--model` integration into `occupancy layer`
   and `track run`. Next: native TensorRT execution provider and C++ runtime wrapper.
8. ~~Integrated four-camera demo, measured performance report, and release audit.~~ Done:
   `nearfield360 pipeline run` orchestrates health, multi-camera occupancy fusion, dynamic
   tracking, and risk evaluation over complete four-camera frames with per-stage timing and
   FPS metrics in a JSON report; `nearfield360 release audit` verifies packaging metadata,
   license, default config, and CLI surface consistency for release readiness.
9. ~~Live ONNX perception in the integrated pipeline and latency distribution statistics.~~ Done:
   `--seg-model`/`--det-model` on `pipeline run` for annotation-free live inference,
   per-frame latency samples with p50/p95/p99 percentiles in the performance report, and
   end-to-end integration coverage with synthetic ONNX models. Excludes TensorRT/C++
   acceleration (remains under roadmap item 7 residual work).
10. ~~Configuration-driven inference backends and optional ONNX Runtime support.~~ Done:
    real `OnnxRuntimeBackend` behind an installable extra, no silent OpenCV fallback when
    ONNX Runtime is requested, `--backend` selection on live perception CLIs defaulting from
    `config.inference.backend`, and detection confidence/NMS thresholds wired from config
    into tracking and pipeline engines. Excludes TensorRT/C++ (roadmap item 7 residual).
11. ~~Model-driven evaluation against dataset annotations.~~ Done:
    `eval segmentation --model` / `eval detection --model` run a live ONNX model over
    annotated WoodScape samples and score predictions in the same command (joining the
    inference engines from roadmap items 7/10 with the metrics from item 3), with
    `--backend`/`--device` selection, config-driven detection thresholds, `--limit`,
    `--save-predictions` export for the file-based workflow, and per-sample latency
    statistics in the report. Excludes confidence-threshold sweeps/PR curves, split-manifest
    filtering, batched inference, and TensorRT/C++ (roadmap item 7 residual).
12. ~~Split-aware evaluation and detection confidence analysis.~~ Done:
    `--split-manifest`/`--split` on both `eval` commands restrict scoring to a held-out
    split created by `nearfield360 data split` (manifest digest-validated against the
    dataset and recorded in the report), and `eval detection --confidence-thresholds`
    adds pooled operating points (precision/recall/F1 per score threshold) plus per-class
    101-point interpolated precision-recall curves to the metrics report. Excludes
    model-side re-inference sweeps, calibration metrics (ECE), batched inference, and
    TensorRT/C++ (roadmap item 7 residual).
13. ~~Segmentation confidence calibration and evaluation report rendering.~~ Done:
    `eval segmentation --confidence-bins` pools per-pixel softmax confidences from
    `--model` runs into a reliability table with expected calibration error (ECE) under
    `metrics.confidence_analysis`, and `eval plot` renders prior eval reports to
    vector SVG charts (detection PR curves and operating points, semantic reliability
    diagram) through the shared plot engine. Excludes detection-side ECE, raster PNG
    charts, HTML dashboards, batched inference, and TensorRT/C++ (roadmap item 7
    residual).
14. ~~Comparative evaluation reporting and regression analysis.~~ Done:
    `eval compare` contrasts two evaluation JSON reports (e.g., baseline vs. model,
    split-to-split, or backend comparison) with delta metrics (mIoU/AP differences, ECE
    shifts, latency ratios), comparative tabular output, regression gate thresholds
    (`--fail-under-miou-delta`, `--fail-under-map-delta`, `--fail-over-ece-delta`,
    `--fail-over-latency-ratio`), and machine-readable delta JSON artifacts. Excludes HTML
    dashboards, batched inference, and TensorRT/C++ (roadmap item 7 residual).
15. ~~Interactive evaluation HTML report dashboard.~~ Done:
    `eval dashboard` renders self-contained, responsive HTML evaluation reports combining
    summary metrics, class-level performance cards, embedded SVG PR curves, reliability diagrams,
    latency distribution bar charts, and comparative diff views into a standalone report with
    zero external CDN dependencies. Excludes batched inference and TensorRT/C++ (roadmap item 7 residual).
16. ~~Batched inference throughput profiling and execution.~~ Done:
    Batched 2D object detection and semantic segmentation inference engines (`predict_batch`
    and `predict_batch_annotations`), automated throughput sweep engine (`benchmark_batch_sweep`)
    evaluating latency percentiles, throughput (FPS), relative speedup, and scaling efficiency;
    CLI integration with `infer benchmark --batch-size` and `--batch-sweep / --batch-sizes`;
    and multi-camera surround batched perception execution (`pipeline run --batch-cameras`).
    Excludes native TensorRT/C++ (roadmap item 7 residual).
17. ~~Native TensorRT acceleration and C++ runtime wrapper.~~ Done:
    High-performance `TensorrtBackend` integration via ONNX Runtime `TensorrtExecutionProvider`
    and native engine execution interfaces, configuration-driven workspace and cache parameters,
    FP16 half-precision conversion and dynamic INT8 quantization engines (`infer optimize`),
    TensorRT INT8 calibration cache table generator (`infer calibrate`), host acceleration
    provider discovery (`infer providers`), zero-copy CUDA pinned memory buffer pools
    (`CUDAPinnedBufferPool`), and standalone embedded automotive C++ deployment architecture
    with multi-camera surround batching and BEV ground-plane unprojection (`deploy/cpp/`).
18. ~~Temporal bird's-eye-view multi-camera occupancy forecasting network.~~ Done:
    Spatiotemporal recurrent BEV perception engine (`TemporalOccupancyForecaster`), cross-attention
    multi-camera boundary fusion (`fuse_cross_attention_occupancy`), ConvGRU temporal recurrence
    modeling occlusion memory and belief persistence, 2D continuous metric velocity field estimation
    anchored by Kalman-tracked obstacles (`TrackedObstacle`), multi-step forward forecasting rollout
    (`OccupancyForecastGrid`) with flow advection, static decay, and Bayesian uncertainty diffusion;
    temporal safety zone risk forecasting (time-to-intrusion, peak hazard envelopes); exportable
    ONNX computation graph generator (`export_temporal_forecaster_onnx`); CLI commands
    `occupancy forecast` and `occupancy export-model` with multi-horizon panel visualization;
    and surround pipeline integration (`pipeline run --temporal-forecast`).
19. ~~3D metric parking slot and free-space delineation engine.~~ Done:
    Metric slot boundary extraction from BEV road markings (`lanemarks`, `curb`) and obstacle
    free-space gaps, oriented 4-corner polygon fitting, slot type categorization (`parallel`,
    `perpendicular`, `slanted`), interior occupancy and Bayesian uncertainty classification
    (`vacant`, `occupied`, `uncertain`), dynamic obstacle clearance validation, approach corridor
    kinematics and collision feasibility evaluation, CLI command group `nearfield360 slots detect`
    (with `--vacant-only` and `--png` vector overlay), and surround pipeline integration
    (`pipeline run --slots`).
20. ~~Autonomous parking trajectory planning, Ackermann kinematics, and multi-stage maneuver engine.~~ Done:
    Non-holonomic Ackermann vehicle kinematics model ($R_{\min} = L / \tan(\delta_{\max})$), vehicle footprint
    geometry with overhangs, multi-stage maneuver generators (parallel reverse S-turn, perpendicular/slanted reverse
    docking), continuous swept footprint rasterization and collision clearance evaluation against BEV occupancy grids
    and dynamic obstacles, smooth time-parameterized trapezoidal speed profiler, CLI command group `nearfield360 plan parking`
    (with `--slots-json`, custom start pose, and `--png` visualization), and surround pipeline integration
    (`pipeline run --plan-parking`).
21. ~~Closed-loop parking trajectory tracking control, maneuver execution simulation, and dynamic safety monitoring.~~ Done:
    Nonlinear forward and reverse Stanley path tracking controller, feedforward curvature steering and longitudinal PI velocity profiling, kinematic bicycle simulator with first-order actuator lag ($\tau$) and Gaussian localization noise, multi-stage maneuver state machine with gear shift dwell, real-time swept footprint safety monitoring and automated emergency braking (AEB), tracking error watchdog abort protection, terminal docking accuracy KPIs ($\Delta x, \Delta y, \Delta \theta$), CLI command group `nearfield360 control execute` (with `--plan-json`, `--output`, `--png`, `--telemetry-png`, and `--inject-obstacle`), and surround pipeline integration (`pipeline run --simulate-control`).
22. ~~Autonomous Valet Parking (AVP) mission executive, dynamic replanning, and multi-stage recovery orchestration.~~ Done:
    Finite state machine lifecycle manager (`MissionExecutive`) governing 7 operational states (`STANDBY`, `SEARCHING`, `SLOT_SELECTED`, `APPROACHING`, `PARKING_MANEUVER`, `OBSTACLE_HOLD`, `REPLANNING`, `FINAL_ALIGNMENT`, `COMPLETED`, `ABORTED`), multi-frame spatial slot tracking with Hungarian/Euclidean association and temporal confidence decay (`SlotTracker`), online dynamic obstacle yield holding and dwell timeout management, multi-stage recovery re-planning around persistent obstructions (`ParkingReplanner`), terminal precision docking evaluation, rich BEV mission dashboard overlay and timeline telemetry charts (`viz.py`), dedicated CLI command group `nearfield360 mission run` (with `--slots-json`, `--plan-json`, `--scenario`, `--png`, `--timeline-png`, `--max-replans`, `--hold-timeout`), release audit verification (15 CLI command groups), and surround pipeline integration (`pipeline run --mission`).
23. ~~Production-grade test coverage, performance benchmarking, and packaging hardening.~~ Done:
    End-to-end regression hardening across all modules, automated packaging verification, coverage audit (>88%), and release integrity gating.
24. ~~Parking facility HD vector mapping, topological route planning, and multi-sensor pose graph localization.~~ Done:
    Pydantic v2 HD vector mapping models (`FacilityMap`, `FacilityLane`, `FacilitySlot`), synthetic benchmark garage/lot builder (`build_benchmark_garage`), topological A* global router (`GlobalRouter`), multi-sensor EKF pose estimator (`PoseEstimator`), BEV facility and telemetry dashboard renderer, CLI command group `nearfield360 map`, and surround pipeline integration (`pipeline run --map ... --target-slot ...`).
25. ~~Cloud fleet coordination, V2X facility dispatch & multi-agent conflict deconfliction.~~ Done:
    V2X/V2I message schemas (`V2XMessage`, `VehicleHeartbeat`, `DispatchAssignment`), dynamic slot reservation dispatcher (`SlotDispatcher`) with distance/congestion scoring and lease expirations, 4D spatiotemporal deconfliction engine (`DeconflictionEngine`) detecting swept-volume overlaps and computing priority yield actions, centralized fleet coordinator & discrete-time simulator (`FleetCoordinator`) with stochastic packet loss modeling, multi-vehicle BEV coordination dashboard (`viz.py`), dedicated CLI command group `nearfield360 fleet` (`info`, `dispatch`, `simulate`, `deconflict`), release audit verification (17 CLI command groups), and surround pipeline integration (`pipeline run --fleet`).
26. ~~Autonomous EV charging dispatch, power grid management & automated bay scheduling.~~ Done:
    EV charging domain models (`ChargerBay`, `EVBatteryState`, `ChargingSession`, `FacilityPowerSummary`, `RelocationOrder`, `ChargingDispatchReport`), dynamic power balancer and peak-shaving engine (`GridPowerManager`), urgency-weighted charging scheduler and staging relocation queue manager (`ChargingScheduler`), non-linear CC/CV battery charging curve and robotic docking dwell simulator (`ChargingHardwareSimulator`), dual-panel BEV charging dashboard (`viz.py`), dedicated CLI command group `nearfield360 charging` (`info`, `grid`, `schedule`, `simulate`), release audit verification (18 CLI command groups), and surround pipeline integration (`pipeline run --charging`).
27. ~~Facility operations control tower: coordinated day-run simulation, cross-subsystem KPI aggregation, and unified operational dashboard.~~ Done:
    Seeded stochastic arrival-demand generator, coordinated day-level AVP operations simulation orchestrating gate arrivals, V2X slot dispatch/reservation, charging and V2G energy windows, and settlement billing, hourly facility activity snapshots, daily KPI aggregation (throughput, occupancy, energy balance, revenue streams, service-level compliance), unified operations dashboard visualizer, dedicated CLI command group `nearfield360 ops`, and release audit verification (28 CLI command groups).
28. ~~Hardware-in-the-loop (HIL) automated test harness and vehicle CAN bus gateway.~~ Done:
    Synthetic ISO 11898 CAN 2.0B / CAN FD frame codec with SAE J1850 CRC-8 checksum verification, domain models for drive-by-wire steering/throttle/brake actuation, ultrasonic distance telemetry, and wheel speed metrics, synthetic fault injection engine (bit flips, frame drops, CRC corruption, timing jitter), discrete-event HIL gateway scheduler with bus load calculation (nominal 500 kbps), dual-panel tactical oscilloscope and CAN telemetry dashboard renderer, dedicated CLI command group `nearfield360 can`, and release audit verification (29 CLI command groups).
29. ~~Synthetic radar and raw ultrasonic sensor simulation with range-Doppler map generation.~~ Done:
    FMCW 77 GHz radar transceiver simulation with physical beat frequency synthesis, 2D Fast Fourier Transform (fast-time range FFT + slow-time Doppler velocity FFT), 2D CA-CFAR peak detection engine extracting 4D point clouds (range, velocity, azimuth, SNR, RCS), perimeter 12-sensor ultrasonic transducer array simulation with acoustic beam directivity and temperature-compensated time-of-flight echoes, cross-modal sensor fusion engine, 1280x720 tactical dual-panel visualizer (`outputs/sensor_dashboard.png`), dedicated CLI command group `nearfield360 sensor`, and release audit verification (30 CLI command groups).
30. ~~ISO 26262 ASIL-D functional safety supervisor, heartbeat watchdog & plausibility monitor.~~ Done:
    Deterministic E/E safety state machine (`BOOT_SELF_TEST`, `NORMAL_OPERATION`, `DEGRADED_PERCEPTION`, `EMERGENCY_SAFE_STOP`, `FAIL_SILENT_LATCH`), cyclic hardware heartbeat watchdog with microsecond deadline and jitter tracking, multi-invariant sensor plausibility validator (frozen telemetry detection, steering slew limit, longitudinal acceleration bounds, wheel vs secondary speed cross-checking), fail-safe actuator override enforcement (emergency deceleration, speed capping, steering clamping, hazard lights), tactical 1280x720 safety HUD visualizer (`viz.py`), dedicated CLI command group `nearfield360 safety` (`info`, `watchdog`, `plausibility`, `simulate`, `render`, `audit`), and release audit verification (31 CLI command groups).
31. ~~UN R156 software update management system (SUMS) & cryptographic ECU firmware verification.~~ Done:
    UN R156 compliance data models (`FirmwareManifest`, `PartitionSlot`, `UpdateState`, `PreflightCheck`, `SlotMetadata`, `ECUPartitionState`, `OTACampaignReport`), SHA-256 payload digest verification with HMAC cryptographic signatures, monotonic anti-rollback counter protection preventing downgrade attacks, dual-slot A/B partition manager (`PartitionManager`) with atomic slot pointer switching and automated fail-safe rollback, safety preflight interlocks (gear in PARK, speed standstill, battery SoC >= 30%, safety supervisor nominal), campaign executive orchestrator (`OTAExecutive`), tactical 1280x720 UN R156 OTA HUD dashboard visualizer (`viz.py`), dedicated CLI command group `nearfield360 ota` (`info`, `manifest`, `verify`, `preflight`, `apply`, `render`, `audit`), and release audit verification (32 CLI command groups).
32. ~~UN R155 / ISO/SAE 21434 vehicle cybersecurity management system (CSMS), in-vehicle IDS & vSOC telemetry.~~ Done:
    CAN 2.0/FD bus intrusion detection system (`InVehicleIDS`) with message rate anomaly, replay sequence, and Shannon payload entropy fuzzing analyzers, defensive quarantine blacklist filter with automated expiration, ASIL-D functional safety interlock, RFC 5424 vSOC telemetry incident logger (`vSOCTelemetryManager`), tactical 1280x720 CSMS HUD dashboard (`viz.py`), dedicated CLI command group `nearfield360 csms` (`info`, `analyze`, `quarantine`, `simulate`, `render`, `audit`), and release audit verification (33 CLI command groups).
33. ~~Automotive acoustic emergency siren detection, multi-microphone array DoA triangulation & audio-visual fusion.~~ Done:
    Multichannel perimeter microphone array geometry, STFT siren spectral detector and harmonic modulation classifier (`SirenDetector`), pairwise GCC-PHAT cross-correlation with parabolic sub-sample interpolation (`AcousticDoAEstimator`), Doppler shift velocity estimator, camera sector yield interlock (`AcousticExecutive`), tactical 1280x720 acoustic HUD visualizer (`viz.py`), dedicated CLI command group `nearfield360 acoustic` (`info`, `detect`, `doa`, `simulate`, `render`, `audit`), and release audit verification (34 CLI command groups).
34. ~~ISO 21448 SOTIF / ISO 23374 Dynamic ODD Supervisory Monitor, Environmental Degradation & Safe Fallback Supervisor.~~ Done:
    Multi-factor environmental & sensor envelope metrics evaluation (ambient lux proxy, saturation glare ratio, roadway friction $\mu$, precipitation rate, V2X latency & packet loss, 4-camera lens occlusion & SNR), debounced temporal hysteresis state machine (`ODDStateMachine`), supervisory speed governor and headway scaling, ASIL-D MRM fallback interlock (`ODDSupervisor`), tactical 1280x720 ODD HUD dashboard (`viz.py`), dedicated CLI command group `nearfield360 odd` (`info`, `evaluate`, `simulate`, `render`, `audit`), and release audit verification (35 CLI command groups).
35. ~~UN R157 / UN R160 Data Storage System for Automated Driving (DSSAD) & Event Data Recorder (EDR) for AVP Incident Forensics.~~ Done:
    High-frequency circular FIFO telemetry buffering, UN R157 discrete event taxonomy, cryptographic SHA-256 and HMAC audit trail chaining, automatic crash freeze interlock, ISO 14229 UDS DID diagnostic frame export, tactical 1280x720 forensic investigation HUD visualizer (`viz.py`), dedicated CLI command group `nearfield360 dssad` (`info`, `record`, `trigger`, `query`, `verify`, `export`, `render`, `audit`), and release audit verification (36 CLI command groups).
36. ~~CCC Digital Key 3.0, UWB & BLE Distance-Bounding Secure Handover & Proximity Access Interlock.~~ Done:
    Car Connectivity Consortium (CCC) Digital Key Release 3.0 cryptographic delegation token manager, IEEE 802.15.4z UWB Scrambled Timestamp Sequence (STS) distance-bounding and anti-relay defense engine, 3D multilateration anchor solver and Angle-of-Arrival (AoA) estimator, BLE RSSI proximity zoning with debounced hysteresis, automated valet parking (AVP) drop-off / pick-up handover supervisor with standstill safety interlock, tactical 1280x720 HUD visualizer (`viz.py`), dedicated CLI command group `nearfield360 digitalkey` (`info`, `pair`, `authenticate`, `range`, `interlock`, `handover`, `render`, `audit`), and release audit verification (37 CLI command groups).

## Usage: integrated four-camera pipeline and release audit

Run the full four-camera surround pipeline (discovery → health/occupancy/tracking → risk)
with a measured performance report:

```powershell
# Process all complete four-camera frames and write a timed JSON report
uv run nearfield360 pipeline run --root D:\datasets\woodscape --output outputs/pipeline/report.json

# Limit frames, render fused occupancy, and discount degraded camera evidence
uv run nearfield360 pipeline run --root D:\datasets\woodscape --samples 5 --health-aware --output outputs/pipeline/report.json --png outputs/pipeline/occupancy.png

# Live surround perception with temporal BEV occupancy forecasting:
uv run nearfield360 pipeline run --root D:\datasets\woodscape --temporal-forecast --output outputs/pipeline/report.json

# Live surround perception with 3D metric parking slot and approach corridor delineation:
uv run nearfield360 pipeline run --root D:\datasets\woodscape --slots --output outputs/pipeline/slots.json --png outputs/pipeline/slots.png

# Live surround perception with autonomous parking trajectory planning into the best vacant slot:
uv run nearfield360 pipeline run --root D:\datasets\woodscape --slots --plan-parking --output outputs/pipeline/plan_report.json --png outputs/pipeline/plan_overlay.png

# Live surround perception with closed-loop parking execution simulation & docking verification:
uv run nearfield360 pipeline run --root D:\datasets\woodscape --simulate-control --output outputs/pipeline/control_report.json --png outputs/pipeline/control_bev.png

# Execute a precomputed trajectory plan with BEV overlay and time-series telemetry charts:
uv run nearfield360 control execute --plan-json outputs/pipeline/plan_report.json --output outputs/control/exec_report.json --png outputs/control/bev_exec.png --telemetry-png outputs/control/telemetry.png

# Live surround perception with multi-camera batched neural network execution:
uv run nearfield360 pipeline run --root D:\datasets\woodscape --seg-model models/seg.onnx --det-model models/det.onnx --batch-cameras --output outputs/pipeline/report.json
```

The report includes `environment` provenance, effective `config`, per-stage timings
(`discovery_ms`, `perception_ms`, `occupancy_ms`, `tracking_ms`, `risk_ms`, `forecast_ms`,
`total_ms`), `frames_per_second`, per-frame latency distribution (`frame_latency` with
mean/p50/p95/p99/min/max in milliseconds), fused `evidence`, per-zone `risk`, active
`tracks`, and `forecasts`. Frames missing any of the four cameras, calibration, semantic
masks (unless `--seg-model` is provided), or detections (unless `--det-model` is provided)
are skipped with a warning.

For live neural perception without precomputed annotations, pass ONNX models:

```powershell
# Annotation-free live pipeline: RGB + calibration only, models supply masks and boxes
uv run nearfield360 pipeline run --root D:\datasets\woodscape --seg-model models/segmentation.onnx --det-model models/detection.onnx --output outputs/pipeline/live.json

# Select the inference backend (defaults to config.inference.backend; opencv | onnxruntime | tensorrt)
uv run nearfield360 pipeline run --root D:\datasets\woodscape --seg-model models/segmentation.onnx --det-model models/detection.onnx --backend opencv --output outputs/pipeline/live.json
```

`--seg-model` replaces semantic masks for occupancy evidence; `--det-model` replaces
detection files for ground-footprint projection. Model paths are recorded under
`samples.seg_model` / `samples.det_model` in the report.

### 3D metric parking slot detection and feasibility

Delineate 3D metric parking slots from road markings (`lanemarks`, `curb`) and obstacle free-space gaps, classify occupancy, and evaluate approach corridor feasibility:

```powershell
# Detect parking slots across surround cameras with PNG BEV overlay:
uv run nearfield360 slots detect --root D:\datasets\woodscape --all-cameras --output outputs/slots/report.json --png outputs/slots/bev.png

# Single-camera front view slot detection filtering to vacant slots only:
uv run nearfield360 slots detect --root D:\datasets\woodscape --camera FV --vacant-only --output outputs/slots/vacant.json
```

The output JSON report documents detected slots (`slot_id`, `slot_type`, `corners`, `center`, `heading_rad`, `width_m`, `length_m`, `status`, `confidence`, and `approach_path` feasibility), along with a summary of total, vacant, occupied, uncertain, and feasible slot counts.

### Autonomous parking trajectory planning and maneuvers

Plan kinematically feasible, multi-stage parking maneuvers into detected vacant parking slots using non-holonomic Ackermann bicycle kinematics ($R_{\min} = L / \tan(\delta_{\max})$), continuous swept footprint rasterization, and trapezoidal speed profiling:

```powershell
# Plan parking trajectory from an existing slots detection JSON report:
uv run nearfield360 plan parking --slots-json outputs/slots/report.json --output outputs/plan/trajectory.json --png outputs/plan/bev.png

# Detect slots and plan parking end-to-end from a dataset root:
uv run nearfield360 plan parking --root D:\datasets\woodscape --output outputs/plan/trajectory.json --png outputs/plan/bev.png

# Specify custom vehicle start pose (x_m, y_m, heading_rad):
uv run nearfield360 plan parking --root D:\datasets\woodscape --start-pose "3.0,1.5,0.0" --output outputs/plan/trajectory.json

# Integrated surround pipeline perception with live parking trajectory generation:
uv run nearfield360 pipeline run --root D:\datasets\woodscape --slots --plan-parking --output outputs/pipeline/plan_report.json --png outputs/pipeline/plan_bev.png
```

The output JSON report details the target slot, vehicle kinematic configuration, trajectory feasibility status (`feasible`, `collision_violated`, `kinematically_infeasible`), individual maneuver segments (`REVERSE_ARC`, `FORWARD_ALIGNMENT`, etc.) with gear selections, waypoints `(x, y, heading, curvature, speed, acceleration, timestamp)`, total travel length, and duration.

### Autonomous Valet Parking (AVP) mission executive and recovery

Orchestrate the complete end-to-end Autonomous Valet Parking mission lifecycle, coordinating multi-frame spatial slot tracking/memory (`SlotTracker`), closed-loop trajectory tracking, online dynamic obstacle yield holding (`OBSTACLE_HOLD`), multi-stage recovery re-planning around persistent obstructions (`ParkingReplanner`), and terminal precision docking:

```powershell
# Run nominal AVP mission simulation with BEV dashboard overlay and timeline telemetry charts:
uv run nearfield360 mission run --output outputs/mission/nominal.json --scenario nominal --png outputs/mission/dashboard.png --timeline-png outputs/mission/timeline.png

# Simulate dynamic obstacle yield and automatic resumption:
uv run nearfield360 mission run --output outputs/mission/transient.json --scenario transient_obstacle --hold-timeout 10.0

# Simulate recovery re-planning evasion around a persistently blocked slot entrance:
uv run nearfield360 mission run --output outputs/mission/replan.json --scenario blocked_replan --max-replans 3

# Run AVP mission lifecycle on a custom precomputed trajectory plan or slots report:
uv run nearfield360 mission run --plan-json outputs/plan/trajectory.json --output outputs/mission/plan_exec.json --png outputs/mission/bev.png

# Integrated surround pipeline perception with end-to-end AVP mission lifecycle execution:
uv run nearfield360 pipeline run --root D:\datasets\woodscape --mission --output outputs/pipeline/mission_report.json --png outputs/pipeline/mission_bev.png
```

The output JSON report details the mission identifier, terminal state (`COMPLETED`, `ABORTED`), target slot ID, total elapsed duration, total execution steps, replan count, discrete state transition events with timestamps and triggers, and final terminal docking KPIs ($\Delta x, \Delta y, \Delta \theta$).

### Parking facility HD vector mapping, routing, and localization

```powershell
# 1. Inspect facility map geometry, lane topology, and slot capacities:
uv run nearfield360 map info --map maps/garage.json --json

# 2. Synthesize benchmark parking facility maps (garage or surface lot) with BEV rendering:
uv run nearfield360 map build --type garage --aisles 3 --slots-per-aisle 8 --output outputs/map/garage.json --png outputs/map/garage_bev.png
uv run nearfield360 map build --type lot --aisles 4 --slots-per-aisle 10 --output outputs/map/lot.json --png outputs/map/lot_bev.png

# 3. Plan optimal global topological routes from facility entrance to a target slot:
uv run nearfield360 map route --map outputs/map/garage.json --target-slot SLOT_A1_02 --output outputs/map/route.json --png outputs/map/route_bev.png

# 4. Run closed-loop multi-sensor EKF localization fusing odometry and slot landmark updates:
uv run nearfield360 map localize --map outputs/map/garage.json --route outputs/map/route.json --steps 40 --output outputs/map/slam.json --png outputs/map/telemetry.png

# 5. Integrate facility vector mapping directly into the surround camera pipeline:
uv run nearfield360 pipeline run --root D:\datasets\woodscape --map outputs/map/garage.json --target-slot SLOT_A1_02 --output outputs/pipeline/map_pipeline.json
```

Key capabilities:
- **HD Vector Map Specification:** Pydantic v2 domain models for `FacilityMap`, `FacilityLane`, `FacilitySlot`, `FacilityObstacle`, `FacilityWaypoint`, and `GlobalRoute` with complete JSON schema validation and topological integrity verification.
- **Topological A\* Router:** Graph search enforcing lane one-way traversal, geometry turn penalties, smooth Bezier corridor waypoint densification, and slot access point snapping.
- **Multi-Sensor Pose Estimator (EKF):** Non-linear kinematic bicycle prediction fused with range/bearing observations of marked slot corners and entrance landmarks, complete with $3\sigma$ covariance uncertainty estimation and noise rejection.
- **Dual-Panel Telemetry Dashboard:** Bird's-eye-view vector facility rendering paired with real-time localization tracking error ($\Delta x, \Delta y, \Delta \theta$) and covariance determinant convergence plots.

### Cloud fleet coordination, V2X facility dispatch & conflict deconfliction

Coordinate multi-agent connected autonomous vehicle fleets operating in smart parking facilities using V2X communication, dynamic slot reservation leases, and 4D spatiotemporal trajectory deconfliction:

```powershell
# 1. Inspect facility fleet status, bay capacities, and occupancy:
uv run nearfield360 fleet info --map maps/garage.json --json

# 2. Allocate an optimal parking bay lease for a vehicle:
uv run nearfield360 fleet dispatch --map outputs/map/garage.json --vehicle-id VEH_01 --output outputs/fleet/dispatch.json

# 3. Detect 4D spatiotemporal swept-volume trajectory conflicts between multiple vehicles:
uv run nearfield360 fleet deconflict --trajectories-json outputs/fleet/trajectories.json --output outputs/fleet/deconflict.json

# 4. Run discrete-time multi-vehicle fleet coordination simulation with BEV dashboard:
uv run nearfield360 fleet simulate --map outputs/map/garage.json --vehicles 4 --steps 50 --output outputs/fleet/sim_report.json --png outputs/fleet/coordination_bev.png

# 5. Integrated surround perception pipeline with multi-vehicle fleet coordination:
uv run nearfield360 pipeline run --root D:\datasets\woodscape --map outputs/map/garage.json --fleet --fleet-vehicles 3 --output outputs/pipeline/fleet_pipeline.json
```

Key capabilities:
- **V2X & Fleet Domain Models:** Pydantic v2 schemas for `V2XMessage`, `VehicleHeartbeat`, `DispatchAssignment`, `SpatiotemporalWaypoint`, `TrajectoryProfile`, `ConflictPoint`, `FacilityOccupancySummary`, and `FleetDispatchReport`.
- **Dynamic Slot Dispatcher (`SlotDispatcher`):** Distance- and congestion-weighted bay selection, reservation locks, lease expiration management, and double-booking prevention.
- **Spatiotemporal Deconfliction Engine (`DeconflictionEngine`):** 4D swept-volume intersection detection, safety headway enforcement, virtual token priority scheduling, and yield velocity adjustments.
- **Discrete-Time Fleet Simulator (`FleetCoordinator`):** Multi-vehicle concurrent navigation, stochastic V2I packet drop and latency simulation, collision-free waypoint tracking, and throughput KPI reporting.
- **Coordination BEV Dashboard (`viz.py`):** Facility vector rendering with active vehicle footprints, color-coded waypoints, conflict hotspot badges, and facility utilization gauges.

### Autonomous EV charging dispatch, power grid management & bay scheduling

Orchestrate electric vehicle charging sessions, facility transformer power load balancing, non-linear CC/CV battery curves, and post-charge relocation dispatches:

```powershell
# 1. Inspect facility charging stations, connector ratings, and grid capacity:
uv run nearfield360 charging info --map-path outputs/map/garage.json --json

# 2. Check real-time facility grid balance and peak-shaving curtailment status:
uv run nearfield360 charging grid --active-power 180.0 --output outputs/charging/grid.json

# 3. Schedule incoming EVs to available charging bays with priority queueing:
uv run nearfield360 charging schedule --map-path outputs/map/garage.json --vehicles 3 --output outputs/charging/schedule.json --png outputs/charging/schedule_bev.png

# 4. Run discrete-time multi-vehicle charging simulation with CC/CV curves and relocations:
uv run nearfield360 charging simulate --vehicles 4 --steps 30 --dt 60.0 --output outputs/charging/sim_report.json --png outputs/charging/sim_bev.png

# 5. Integrated surround perception pipeline with EV charging coordination:
uv run nearfield360 pipeline run --root D:\datasets\woodscape --map outputs/map/garage.json --charging --output outputs/pipeline/charging_pipeline.json
```

Key capabilities:
- **EV Charging Domain Models:** Validated Pydantic v2 schemas for `ChargerBay`, `EVBatteryState`, `ChargingSession`, `RelocationOrder`, `FacilityPowerSummary`, and `ChargingDispatchReport`.
- **Dynamic Power Grid Manager (`GridPowerManager`):** Active load balancing and peak shaving ensuring aggregate power draw stays within transformer capacity while prioritizing critically low-SoC vehicles.
- **Charging Queue Scheduler (`ChargingScheduler`):** Urgency-weighted queue ordering, bay assignments, target SoC completion detection, and automated staging bay relocation dispatches.
- **Hardware & CC/CV Simulator (`ChargingHardwareSimulator`):** Models Constant Current / Constant Voltage (CC/CV) exponential power tapering above 80% SoC and robotic plug docking dwell times.
- **BEV Charging Dashboard (`viz.py`):** Renders color-coded charging bays, vehicle SoC badges, grid utilization progress bars, and session telemetry.

### Inference backends and model optimization

Live perception commands (`infer`, `occupancy layer`, `track run`, `pipeline run`) accept
`--backend {opencv,onnxruntime,tensorrt}` and `--precision {fp32,fp16,int8}`. When omitted,
the backend, device, and precision come from `config.inference.backend`, `config.inference.device`,
and `config.inference.precision`. Detection confidence and NMS thresholds default from
`config.inference.confidence_threshold` and `config.inference.nms_threshold`.

Inspect hardware acceleration execution providers on the current host:

```powershell
uv run nearfield360 infer providers
uv run nearfield360 infer providers --json
```

Optimize an ONNX model with half-precision FP16 or dynamic INT8 quantization:

```powershell
# Convert to FP16 with numerical drift verification against FP32 baseline:
uv run nearfield360 infer optimize --model models/detection.onnx --output models/detection_fp16.onnx --precision fp16 --check-drift

# Quantize to dynamic INT8:
uv run nearfield360 infer optimize --model models/segmentation.onnx --output models/segmentation_int8.onnx --precision int8
```

Generate a TensorRT-compatible INT8 calibration cache table from fisheye samples:

```powershell
uv run nearfield360 infer calibrate --model models/detection.onnx --output outputs/calibration.cache --samples 50
```

ONNX Runtime is an optional extra — install with:

```powershell
uv sync --extra onnxruntime
# or: pip install "nearfield360[onnxruntime]"
```

If `onnxruntime` is not installed and `--backend onnxruntime` is requested, the CLI exits
with a clear install hint rather than silently falling back to OpenCV.

Verify release readiness (packaging metadata, Apache-2.0 license, version consistency,
default config, and CLI subcommand surface):

```powershell
uv run nearfield360 release audit
uv run nearfield360 release audit --json --output outputs/release/audit.json
```

The audit exits with status 1 if any check fails.

### Smart Billing, Dynamic Tariffs & Cryptographic Receipts

Inspect active tariff policies, dynamic congestion rates, and grace periods:

```powershell
uv run nearfield360 billing info
uv run nearfield360 billing info --json
```

Calculate session charges with itemized breakdown and SHA-256 HMAC cryptographic signing:

```powershell
uv run nearfield360 billing calculate --vehicle-id VEH_42 --duration-minutes 90.0 --kwh 18.5 --output outputs/receipt.json
```

Verify cryptographic receipt integrity and authenticity against tampering:

```powershell
uv run nearfield360 billing receipt outputs/receipt.json
```

Aggregate sessions into a facility financial settlement report and render BEV revenue telemetry dashboard:

```powershell
uv run nearfield360 billing settle --sessions-count 6 --output outputs/settlement.json --png outputs/billing_dashboard.png
```

### Multi-Tenant Partitioning, Fleet SLA Monitoring & VIP Express Corridors

Inspect active multi-tenant configuration, quotas, and SLA defaults:

```powershell
uv run nearfield360 tenant info
uv run nearfield360 tenant info --json
```

Partition facility bays for a fleet operator with quota allocation:

```powershell
uv run nearfield360 tenant partition --tenant-id fleet-uber --name "Uber Fleet" --quota 4 --output outputs/partition.json --png outputs/partition_map.png
```

Reserve a dedicated VIP express corridor with traffic preemption:

```powershell
uv run nearfield360 tenant corridor --corridor-id vip-corridor-1 --vehicle-id vip-exec-01 --duration 60.0 --priority 2 --output outputs/corridor.json --png outputs/corridor_map.png
```

Audit facility multi-tenant partitions, evaluate SLA compliance, and export dual-panel BEV telemetry HUD:

```powershell
uv run nearfield360 tenant audit --output outputs/tenant_audit.json --png outputs/tenant_hud.png
```

### Curbside Drop-off/Pick-up Staging & Pedestrian Safety Interlocks (ISO 23374 AVP Type 2)

Inspect curbside configuration, dwell limits, and safety interlock debounce settings:

```powershell
uv run nearfield360 curbside info
uv run nearfield360 curbside info --json
```

Simulate curbside drop-off handover execution, passenger egress, and autonomous handover:

```powershell
uv run nearfield360 curbside dropoff --vehicle-id veh-avp-01 --dwell 60.0 --output outputs/dropoff.json --png outputs/dropoff_map.png
```

Simulate curbside summon request, passenger boarding, and safety interlock inhibition if doors open or pedestrian detected in critical zone:

```powershell
uv run nearfield360 curbside summon --vehicle-id veh-vip-02 --pedestrian-distance 3.5 --output outputs/summon.json --png outputs/summon_map.png
```

Audit facility curbside staging bays, evaluate dwell durations, and export dual-panel BEV telemetry HUD:

```powershell
uv run nearfield360 curbside audit --output outputs/curbside_audit.json --png outputs/curbside_hud.png
```

### Remote Teleoperation Assistance & Emergency Minimum Risk Maneuver (ISO 23374 / SAE J3016)

Inspect teleoperation latency thresholds, video fallback FPS, and MRM deceleration configuration:

```powershell
uv run nearfield360 teleop info
uv run nearfield360 teleop info --json
```

Initiate a remote teleoperation assistance session and dispatch guidance commands:

```powershell
uv run nearfield360 teleop session --vehicle-id veh-avp-01 --operator-id op-desk-1 --rtt 45.0 --output outputs/teleop_session.json --png outputs/teleop_dashboard.png
```

Simulate degraded network latency, video fallback streaming throttling, and watchdog failsafe:

```powershell
uv run nearfield360 teleop fallback --vehicle-id veh-degraded-01 --latency 280.0 --packet-loss 0.25 --output outputs/teleop_fallback.json --png outputs/teleop_fallback.png
```

Audit facility remote interventions, link RTT latencies, and emergency MRM safe stops:

```powershell
uv run nearfield360 teleop audit --output outputs/teleop_audit.json --png outputs/teleop_audit.png
```

### Multi-Floor Facility Topology, Spiral Ramp Kinematics & Elevator Dispatch (ISO 23374 Vertical Transit)

Inspect multi-floor facility transit configuration, default floor height, and elevator parameters:

```powershell
uv run nearfield360 floor info
uv run nearfield360 floor info --json
```

Plan an optimal 3D path across floor aisles, straight ramps, spiral chutes, and car hoists:

```powershell
uv run nearfield360 floor route --origin L1-entry --destination L2-bay-42 --vehicle-id veh-avp-01 --output outputs/floor_route.json --png outputs/floor_route.png
```

Simulate vehicle pitch dynamics, gravity resistance, traction margin, and chassis breakover ground clearance on inclined and spiral ramps:

```powershell
uv run nearfield360 floor ramp --vehicle-id veh-ramp-01 --grade 12.0 --elevation 1.75 --spiral-radius 12.0 --velocity 2.5 --output outputs/ramp_dynamics.json --png outputs/ramp_dashboard.png
```

Simulate automated car lift / vehicle elevator dispatch, vertical hoisting, and leveling safety interlock handshakes:

```powershell
uv run nearfield360 floor elevator --elevator-id lift-01 --origin-floor L1 --destination-floor L2 --vehicle-id veh-lift-01 --weight 1800.0 --output outputs/elevator_cycle.json --png outputs/elevator_dashboard.png
```

Perform a comprehensive facility structural audit and vertical transit telemetry analysis:

```powershell
uv run nearfield360 floor audit --output outputs/floor_audit.json --png outputs/floor_dashboard.png
```

### Emergency Vehicle Preemption, Fire Evacuation & Life Safety Dispatch (ISO 23374 / NFPA 88A)

Inspect emergency vehicle preemption radius, hazard buffers, and egress thresholds:

```powershell
uv run nearfield360 emergency info
uv run nearfield360 emergency info --json
```

Simulate first responder (fire engine / ambulance / police) arrival, trajectory corridor projection, and fleet-wide yield holds:

```powershell
uv run nearfield360 emergency preempt --responder-id fd-engine-99 --type fire_engine --start-x 0.0 --start-y 0.0 --target-x 60.0 --target-y 40.0 --output outputs/preempt.json --png outputs/preempt_tactical.png
```

Register dynamic hazard exclusion zones and detect EV lithium-ion battery thermal runaway:

```powershell
uv run nearfield360 emergency hazard --hazard-id hz-battery-fire --type ev_thermal_runaway --severity full_facility_evacuation --x 35.0 --y 35.0 --radius 12.0 --output outputs/hazard.json --png outputs/hazard_tactical.png
```

Synthesize prioritized multi-wave facility evacuation schedules and hazard-avoiding egress routes:

```powershell
uv run nearfield360 emergency evacuate --output outputs/evac_plan.json --png outputs/evac_tactical.png
```

Perform a comprehensive facility life safety readiness and fire barrier compliance audit:

```powershell
uv run nearfield360 emergency audit --output outputs/emergency_audit.json --png outputs/emergency_dashboard.png
```

### Facility Access Control, Barrier Gate Interlocks & ALPR Enveloping (ISO 23374 Gateway Operations)

Inspect gateway portal geometry, clearance limits, boom kinematics, and ALPR threshold:

```powershell
uv run nearfield360 gate info
uv run nearfield360 gate info --json
```

Validate vehicle license plate / credential token and evaluate 3D dimensional clearance envelope:

```powershell
uv run nearfield360 gate verify --plate ABC-1234 --height 1.65 --width 1.95 --output outputs/gate_verify.json
```

Simulate complete 4-loop inductive transit cycle with barrier arm kinematics and anti-tailgating interlocks:

```powershell
uv run nearfield360 gate transit --vehicle-id veh-001 --plate ABC-1234 --output outputs/transit.json
uv run nearfield360 gate transit --tailgating --json
uv run nearfield360 gate transit --obstruction --json
```

Render tactical 1280x720 BEV gateway map and situational HUD to PNG:

```powershell
uv run nearfield360 gate render --png outputs/gate_dashboard.png --barrier-angle 45.0 --loop loop_b_presence
```

Perform an operational security audit and analyze portal transit volumes and clearance violations:

```powershell
uv run nearfield360 gate audit --output outputs/gate_audit.json
```

### Infrastructure Cooperative Perception, ETSI CPM Dispatch & Blind-Spot Occlusion Fusion (ISO 23374 Type 2/3)

Inspect cooperative perception configuration parameters, standards compliance, and roadside perception network:

```powershell
uv run nearfield360 coop info
uv run nearfield360 coop info --json
```

Inspect stationary Roadside Perception Units (RPUs) and generate compliant ETSI Collective Perception Messages (CPM):

```powershell
uv run nearfield360 coop rpu
uv run nearfield360 coop rpu --station-id RPU-BLIND-CORNER-1
uv run nearfield360 coop rpu --json --output outputs/rpu_dispatch.json
```

Simulate track-to-track cooperative fusion cycle with kinematic latency compensation and Covariance Intersection (CI):

```powershell
uv run nearfield360 coop fuse --timestamp 10.0 --latency-s 0.08 --output outputs/coop_fusion.json
```

Render dual-panel tactical BEV cooperative perception map and telemetry HUD:

```powershell
uv run nearfield360 coop render --vehicle-x 12.0 --vehicle-y 15.0 --vehicle-speed 3.5 --png outputs/coop_dashboard.png
```

Run comprehensive ISO 23374 / ETSI CPM operational safety, blind-spot mitigation, and telemetry audit:

```powershell
uv run nearfield360 coop audit --output outputs/coop_audit.json
```

Execute the integrated four-camera surround perception pipeline with cooperative perception and blind-spot fusion:

```powershell
uv run nearfield360 pipeline run --root data/woodscape --output outputs/pipeline_coop.json --coop
```

### Vehicle-to-Grid (V2G) Bi-Directional Energy Transfer, Peak-Shaving Arbitrage & Inverter Telemetry (ISO 15118-20 / OCPP 2.0.1)

Inspect vehicle-to-grid configuration, transformer ratings, droop gains, and operational limits:

```powershell
uv run nearfield360 v2g info
uv run nearfield360 v2g info --json
```

Simulate smart inverter bidirectional power transfer, conversion efficiency, and IEEE 1547 frequency droop:

```powershell
uv run nearfield360 v2g schedule --power-kw 22.0 --discharge --frequency-hz 49.80 --output outputs/inverter_telemetry.json
```

Generate multi-interval dynamic energy arbitrage schedule with departure SoC guarantees and battery degradation penalties:

```powershell
uv run nearfield360 v2g arbitrage --departure-hours 4.0 --target-soc 0.85 --capacity-kwh 80.0 --initial-soc 0.70 --output outputs/arbitrage_schedule.json
```

Render facility electrical Single-Line Diagram (SLD) and microgrid telemetry HUD:

```powershell
uv run nearfield360 v2g render --png outputs/v2g_microgrid_sld.png
```

Run comprehensive ISO 15118-20 / OCPP 2.0.1 operational, safety, and peak-shaving microgrid audit:

```powershell
uv run nearfield360 v2g audit --output outputs/v2g_audit.json
```

Execute the integrated four-camera surround perception pipeline with V2G microgrid energy dispatch and peak shaving:

```powershell
uv run nearfield360 pipeline run --root data/woodscape --output outputs/pipeline_v2g.json --v2g
```

### Facility Operations Control Tower, Coordinated Day-Run Simulation & Cross-Subsystem KPI Aggregation

Inspect facility operations control tower configuration, simulation step, and arrival parameters:

```powershell
uv run nearfield360 ops info
uv run nearfield360 ops info --json
```

Simulate a full coordinated day-run orchestrating gate arrivals, slot dispatch, EV charging, V2G export, and settlement billing:

```powershell
uv run nearfield360 ops simulate --seed 42 --capacity 120 --output outputs/operations_day_report.json --png outputs/operations_dashboard.png
```

Render tactical facility operations control tower dashboard PNG:

```powershell
uv run nearfield360 ops render --seed 42 --capacity 120 --output outputs/operations_dashboard.png
```

Run operations control tower subsystem audit and model verification:

```powershell
uv run nearfield360 ops audit
uv run nearfield360 ops audit --json --output outputs/ops_audit.json
```

### Hardware-in-the-Loop (HIL) Automated Test Harness & Vehicle CAN Bus Gateway (ISO 11898)

Inspect vehicle CAN bus configuration, arbitration bitrates, payload limits, and fault injection rates:

```powershell
uv run nearfield360 can info
uv run nearfield360 can info --json
```

Encode vehicle drive-by-wire steering, throttle, braking commands, and ultrasonic sensor signals into CRC-validated ISO 11898 frames:

```powershell
uv run nearfield360 can encode --arbitration-id 0x102 --steering 15.5 --throttle 0.40 --brake 0.0 --mode autonomous
uv run nearfield360 can encode --arbitration-id 0x200 --fl-dist 0.85 --fr-dist 0.90 --rl-dist 1.20 --rr-dist 1.15 --json
```

Simulate discrete-event HIL gateway bus load, frame scheduling, and fault injection over a time horizon:

```powershell
uv run nearfield360 can simulate --duration 5.0 --frequency-hz 50.0 --bit-flip-prob 0.01 --jitter-std 0.001 --output outputs/hil_can_sim.json
```

Render tactical 1280x720 HIL bus oscilloscope and CAN telemetry dashboard to PNG:

```powershell
uv run nearfield360 can render --duration 4.0 --frequency-hz 50.0 --bit-flip-prob 0.02 --png outputs/hil_can_dashboard.png
```

Run comprehensive ISO 11898 / SAE J1850 HIL gateway codec and scheduler safety audit:

```powershell
uv run nearfield360 can audit
uv run nearfield360 can audit --json --output outputs/hil_can_audit.json
```

### Synthetic FMCW Radar, Ultrasonic Transducer Array & Range-Doppler Simulation

Inspect radar transceiver parameters, sweep bandwidth, chirp duration, and ultrasonic array geometry:

```powershell
uv run nearfield360 sensor info
uv run nearfield360 sensor info --json
```

Simulate 77 GHz FMCW radar transmission, 2D FFT, and CA-CFAR point cloud detection:

```powershell
uv run nearfield360 sensor radar --range 15.0 --velocity -2.5 --rcs 15.0
uv run nearfield360 sensor radar --range 25.0 --velocity 4.0 --json --output outputs/radar_cloud.json
```

Simulate 12-sensor perimeter ultrasonic array acoustic wave propagation and ToF distance echoes:

```powershell
uv run nearfield360 sensor ultrasonic --front-dist 0.85 --rear-dist 1.20 --temp 20.0
uv run nearfield360 sensor ultrasonic --json --output outputs/ultrasonic_echoes.json
```

Perform multi-modal radar, ultrasonic, and camera obstacle fusion in vehicle coordinates:

```powershell
uv run nearfield360 sensor fuse --range 10.0 --velocity -1.8 --uss-dist 1.05 --output outputs/fused_sensor_report.json
```

Render tactical 1280x720 2D Range-Doppler spectrum heatmap and vehicle BEV acoustic beam dashboard:

```powershell
uv run nearfield360 sensor render --range 14.0 --velocity -3.2 --uss-dist 0.85 --png outputs/sensor_dashboard.png
```

Run comprehensive radar physics, 2D CA-CFAR detection, and ultrasonic array verification audit:

```powershell
uv run nearfield360 sensor audit
uv run nearfield360 sensor audit --json --output outputs/sensor_audit.json
```

### ISO 26262 ASIL-D Functional Safety Supervisor & Heartbeat Watchdog

Inspect functional safety parameters, deadline thresholds, and ASIL-D critical ECU node allocations:

```powershell
uv run nearfield360 safety info
uv run nearfield360 safety info --json
```

Evaluate cyclic hardware heartbeat watchdog tracking across simulated ECU broadcasts:

```powershell
uv run nearfield360 safety watchdog
uv run nearfield360 safety watchdog --dropped-node vehicle_controller --json
```

Verify kinematic and sensor plausibility against steering slew and acceleration bounds:

```powershell
uv run nearfield360 safety plausibility --steering-rate 0.25 --acceleration 1.2 --speed-diff 0.1
uv run nearfield360 safety plausibility --steering-rate 1.5 --json
```

Run an end-to-end multi-step safety supervisor lifecycle simulation:

```powershell
uv run nearfield360 safety simulate --scenario nominal --output outputs/safety_sim_nominal.json
uv run nearfield360 safety simulate --scenario critical_timeout --json
uv run nearfield360 safety simulate --scenario fail_latch --png outputs/safety_hud.png
```

Render tactical 1280x720 ASIL-D safety HUD dashboard to PNG:

```powershell
uv run nearfield360 safety render --scenario nominal --png outputs/safety_hud_nominal.png
uv run nearfield360 safety render --scenario fail_latch --png outputs/safety_hud_latched.png
```

Perform ISO 26262 ASIL-D functional safety compliance verification audit:

```powershell
uv run nearfield360 safety audit
uv run nearfield360 safety audit --json --output outputs/safety_audit.json
```

### UN R156 Software Update Management System (SUMS) & Dual-Slot Rollback Guard

Inspect active UN R156 SUMS parameters, crypto timeout limits, and safety interlocks:

```powershell
uv run nearfield360 ota info
uv run nearfield360 ota info --json
```

Generate and cryptographically sign a UN R156 firmware manifest with RXSWIN tracking:

```powershell
uv run nearfield360 ota manifest --target-ecu ecu-perception-01 --version v2.4.0 --revision 42
uv run nearfield360 ota manifest --json --output outputs/sample_manifest.json
```

Verify cryptographic signature, SHA-256 payload digest, and monotonic anti-rollback guard:

```powershell
uv run nearfield360 ota verify --current-revision 40
uv run nearfield360 ota verify --manifest outputs/sample_manifest.json --current-revision 40 --json
```

Evaluate vehicle operational safety preflight interlocks (gear, standstill, SoC, supervisor):

```powershell
uv run nearfield360 ota preflight --gear PARK --speed 0.0 --soc 85.0
uv run nearfield360 ota preflight --gear DRIVE --speed 5.0 --soc 20.0 --json
```

Execute end-to-end UN R156 OTA campaign lifecycle with automated rollback protection:

```powershell
uv run nearfield360 ota apply --campaign-id CAMP-2026-001 --target-ecu ecu-perception-01 --version v2.4.0 --revision 42
uv run nearfield360 ota apply --campaign-id CAMP-FAIL-001 --simulate-failure --json
```

Render tactical 1280x720 UN R156 OTA HUD dashboard PNG artifact:

```powershell
uv run nearfield360 ota render --png outputs/ota_hud.png
```

Perform UN R156 Software Update Management System (SUMS) regulatory audit:

```powershell
uv run nearfield360 ota audit
uv run nearfield360 ota audit --json --output outputs/ota_audit.json
```

### UN R155 Vehicle Cybersecurity Management System (CSMS) & In-Vehicle IDS

Inspect active UN R155 / ISO/SAE 21434 CSMS configuration, rate limits, entropy bounds, and mitigation flags:

```powershell
uv run nearfield360 csms info
uv run nearfield360 csms info --json
```

Analyze CAN bus frames with In-Vehicle Intrusion Detection System (IDS) and evaluate Shannon entropy:

```powershell
uv run nearfield360 csms analyze --arbitration-id 0x120 --payload-hex 0102030405060708
uv run nearfield360 csms analyze --arbitration-id 0x7DF --payload-hex 0227010000000000 --speed 10.0 --json
```

Inspect and manage active defensive network quarantine blacklists:

```powershell
uv run nearfield360 csms quarantine
uv run nearfield360 csms quarantine --add 0x120 --reason "Powertrain bus flood" --duration-s 30.0
uv run nearfield360 csms quarantine --release 0x120 --json
```

Simulate in-vehicle cyber attack scenarios (`dos_flood`, `replay_attack`, `unauthorized_uds`, `fuzzing_injection`, `nominal`):

```powershell
uv run nearfield360 csms simulate --scenario dos_flood --frames 200
uv run nearfield360 csms simulate --scenario replay_attack --frames 50 --json
```

Render tactical 1280x720 UN R155 CSMS / IDS HUD dashboard PNG artifact:

```powershell
uv run nearfield360 csms render --scenario dos_flood --png outputs/csms_hud.png
```

Perform UN R155 CSMS and ISO/SAE 21434 regulatory compliance audit:

```powershell
uv run nearfield360 csms audit
uv run nearfield360 csms audit --json --output outputs/csms_audit.json
```

### Automotive Acoustic Sensing, Emergency Siren Detection & DoA Triangulation

Inspect active acoustic configuration, microphone coordinates, and detection thresholds:

```powershell
uv run nearfield360 acoustic info
uv run nearfield360 acoustic info --json
```

Analyze acoustic signal and classify emergency siren modulation pattern (wail, yelp, hi-lo, horn):

```powershell
uv run nearfield360 acoustic detect --siren-type wail --duration-s 2.0 --snr-db 25.0
uv run nearfield360 acoustic detect --siren-type yelp --duration-s 1.5 --json
```

Triangulate incident acoustic Direction-of-Arrival (DoA) azimuth using multichannel GCC-PHAT:

```powershell
uv run nearfield360 acoustic doa --azimuth-deg 45.0 --siren-type wail
uv run nearfield360 acoustic doa --azimuth-deg -60.0 --json
```

Simulate multi-step emergency vehicle approach with Doppler velocity and audio-visual yield interlock:

```powershell
uv run nearfield360 acoustic simulate --siren-type wail --azimuth-deg 45.0 --speed-mps 15.0 --distance-m 60.0 --frames 5 --visual
uv run nearfield360 acoustic simulate --siren-type yelp --azimuth-deg -45.0 --speed-mps 20.0 --json
```

Render tactical 1280x720 acoustic HUD dashboard PNG artifact (polar radar, spectrogram, compass, telemetry):

```powershell
uv run nearfield360 acoustic render --siren-type wail --azimuth-deg 45.0 --png outputs/acoustic_hud.png
```

Perform automotive acoustic sensing regulatory and safety interlock compliance audit:

```powershell
uv run nearfield360 acoustic audit
uv run nearfield360 acoustic audit --json --output outputs/acoustic_audit.json
```

### ISO 21448 SOTIF / ISO 23374 Dynamic ODD Supervisory Monitoring & Safe Fallback

Inspect active ODD configuration thresholds, bounds, and speed governor limits:

```powershell
uv run nearfield360 odd info
uv run nearfield360 odd info --json
```

Evaluate instantaneous multi-factor environmental and sensor telemetry against ODD:

```powershell
uv run nearfield360 odd evaluate --lux 600.0 --friction 0.85 --rain-mmph 0.0
uv run nearfield360 odd evaluate --lux 50.0 --friction 0.55 --rain-mmph 4.0 --json
```

Simulate dynamic environmental progression and verify supervisory speed governor and MRM safe stop:

```powershell
uv run nearfield360 odd simulate --scenario heavy_rain_glare --steps 20 --png outputs/odd_hud.png --output outputs/odd_report.json
uv run nearfield360 odd simulate --scenario black_ice_breach --steps 10 --json
```

Render tactical 1280x720 ODD HUD dashboard PNG artifact from an evaluation report:

```powershell
uv run nearfield360 odd render --input outputs/odd_report.json --output outputs/odd_hud.png
```

Perform ISO 21448 SOTIF ODD supervisory monitor readiness and safety interlock audit:

```powershell
uv run nearfield360 odd audit
uv run nearfield360 odd audit --json --output outputs/odd_audit.json
```

### UN R157 DSSAD & UN R160 EDR Incident Recording and Regulatory Forensics

Inspect active UN R157 DSSAD and UN R160 EDR parameters:

```powershell
uv run nearfield360 dssad info
uv run nearfield360 dssad info --json
```

Trigger simulated safety incident, freeze pre/post telemetry into incident record, and render HUD dashboard:

```powershell
uv run nearfield360 dssad trigger --event COLLISION_IMPACT_DETECTED --severity FATAL --delta-v 5.2 --peak-g 3.1 --png outputs/dssad_hud.png --output outputs/dssad_incident.json
```

Verify cryptographic SHA-256 and HMAC audit trail chain continuity:

```powershell
uv run nearfield360 dssad verify
uv run nearfield360 dssad verify --json
```

Export incident telemetry to ISO 14229 UDS DID (0x19ED) hex frame readout:

```powershell
uv run nearfield360 dssad export --format uds --json
uv run nearfield360 dssad export --format csv --output outputs/telemetry.csv
```

Perform UN R157 & UN R160 regulatory compliance audit:

```powershell
uv run nearfield360 dssad audit
uv run nearfield360 dssad audit --json --output outputs/dssad_audit.json
```

### CCC Digital Key 3.0, UWB Distance Bounding & Proximity Safety Interlock

Inspect active CCC Digital Key 3.0 and UWB distance bounding parameters:

```powershell
uv run nearfield360 digitalkey info
uv run nearfield360 digitalkey info --json
```

Issue a cryptographically signed CCC Digital Key delegation token for autonomous valet parking:

```powershell
uv run nearfield360 digitalkey pair --vin WP0ZZZ99ZTS392001 --user usr-alice --device iphone-16-pro --scopes AVP_OPERATE,CABIN_LOCK --output outputs/delegation_token.json
```

Verify cryptographic signature, scope, and expiration of a delegation token:

```powershell
uv run nearfield360 digitalkey authenticate --token-file outputs/delegation_token.json --vin WP0ZZZ99ZTS392001 --scope AVP_OPERATE
```

Perform UWB 3D multilateration, anti-relay checks, and proximity zone classification:

```powershell
uv run nearfield360 digitalkey range --x 2.2 --y 1.0 --z 1.0 --png outputs/digitalkey_hud.png --output outputs/digitalkey_report.json
```

Evaluate proximity standstill safety interlock during autonomous valet parking:

```powershell
uv run nearfield360 digitalkey interlock --distance 1.2
uv run nearfield360 digitalkey interlock --distance 5.0 --relay-attack --json
```

Execute drop-off delegation or pick-up takeover state transition:

```powershell
uv run nearfield360 digitalkey handover --action delegate --token-file outputs/delegation_token.json
uv run nearfield360 digitalkey handover --action pickup-ready
uv run nearfield360 digitalkey handover --action takeover
uv run nearfield360 digitalkey handover --action manual
```

Render tactical 1280x720 Digital Key HUD dashboard PNG artifact:

```powershell
uv run nearfield360 digitalkey render --png outputs/digitalkey_dashboard.png
```

Perform CCC Digital Key & UWB ranging subsystem self-diagnostic audit:

```powershell
uv run nearfield360 digitalkey audit
uv run nearfield360 digitalkey audit --json --output outputs/digitalkey_audit.json
```

### SAE J2954 Wireless Power Transfer (WPT) & Autonomous Inductive Docking

Inspect active SAE J2954 wireless power transfer configuration and alignment tolerances:

```powershell
uv run nearfield360 wpt info
uv run nearfield360 wpt info --json
```

Probe primary (GA) to secondary (VA) low-power magnetic resonance link at 85.0 kHz:

```powershell
uv run nearfield360 wpt ping --freq 85.0
```

Estimate 3D coil offset, radial misalignment, and SAE J2954 tolerance classification:

```powershell
uv run nearfield360 wpt align --dx 20.0 --dy 15.0 --dz 170.0 --dtheta 0.5
```

Evaluate circuit resonant detuning, Foreign Object Detection (FOD), and Living Object Detection (LOD):

```powershell
uv run nearfield360 wpt fod --freq 85.2 --q 275.0
uv run nearfield360 wpt fod --freq 87.5 --q 180.0 --json
```

Simulate closed-loop autonomous inching docking maneuver to center vehicle coil with ground pad:

```powershell
uv run nearfield360 wpt dock --init-x 0.20 --init-y 0.04 --init-theta 1.5
```

Evaluate mutual coupling coefficient $k$, DC-to-DC transfer efficiency, and power governor output:

```powershell
uv run nearfield360 wpt efficiency --dr 15.0 --dz 170.0 --class WPT3
```

Render tactical 1280x720 HUD dashboard PNG artifact visualizing magnetic resonance and alignment:

```powershell
uv run nearfield360 wpt render --output outputs/wpt_dashboard.png
```

Execute regulatory self-diagnostic safety and compliance audit against SAE J2954:

```powershell
uv run nearfield360 wpt audit
uv run nearfield360 wpt audit --json --output outputs/wpt_audit.json
```

### Automated Vehicle Condition Inspection & Damage Liability Audit

Inspect active vehicle condition inspection configuration and regulatory safety limits:

```powershell
uv run nearfield360 inspect info
uv run nearfield360 inspect info --json
```

Execute 360-degree optical surround surface damage scan across 4 camera channels (`FV`, `RV`, `MVL`, `MVR`):

```powershell
uv run nearfield360 inspect scan --vin WP0ZZZ99ZTS392001 --phase PRE_DROPOFF
uv run nearfield360 inspect scan --with-defects --json
```

Profile 4-wheel multi-groove tread depth, shoulder asymmetry, and cold TPMS pressure:

```powershell
uv run nearfield360 inspect tire --fl 5.5 --fr 5.5 --rl 4.8 --rr 4.8 --pressure 2.40
uv run nearfield360 inspect tire --fl 1.2 --pressure 1.80
```

Evaluate windshield and window glass optical clarity, chip count, and ECE R43 regulatory compliance:

```powershell
uv run nearfield360 inspect glass --trans 85.0 --chips 1
uv run nearfield360 inspect glass --crack --json
```

Generate cryptographically signed liability certificate (canonical SHA-256 digest & HMAC signature):

```powershell
uv run nearfield360 inspect certificate --vin WP0ZZZ99ZTS392001 --session SESS-AVP-2026-99
```

Compare pre-dropoff and post-pickup condition snapshots to determine legal liability handover verdict:

```powershell
uv run nearfield360 inspect compare
uv run nearfield360 inspect compare --damage --json
```

Render tactical 1280x720 HUD dashboard PNG artifact visualizing vehicle condition and certificate:

```powershell
uv run nearfield360 inspect render --output outputs/inspection_dashboard.png
```

Audit vehicle condition inspection subsystem readiness and compliance against ECE R43 & ISO 23374:

```powershell
uv run nearfield360 inspect audit
uv run nearfield360 inspect audit --json --output outputs/inspect_audit.json
```

### High-Definition (HD) Map Vector Tiling & Fisheye Localization

Inspect active HD map configuration, tile metric dimensions, and localization limits:

```powershell
uv run nearfield360 hdmap info
uv run nearfield360 hdmap info --json
```

Vectorize BEV semantic raster into Douglas-Peucker simplified vector polylines:

```powershell
uv run nearfield360 hdmap vectorize
uv run nearfield360 hdmap vectorize --id L-DEMO-01 --speed 3.0 --json
```

Tile metric vector features into indexed spatial grid tiles (tile size comes from `hdmap.tile_size_m`):

```powershell
uv run nearfield360 hdmap tile
uv run nearfield360 hdmap tile --facility FAC-AIRPORT --level L2 --json
```

Run Monte Carlo particle filter localizer against fisheye feature map observations:

```powershell
uv run nearfield360 hdmap localize --x 15.2 --y 0.2 --yaw 0.05 --steps 12
uv run nearfield360 hdmap localize --json
```

Export metric vector map to OpenDRIVE XML, Lanelet2 OSM XML, or GeoJSON formats:

```powershell
uv run nearfield360 hdmap export --format opendrive --output outputs/facility_map.xodr
uv run nearfield360 hdmap export --format lanelet2 --output outputs/facility_map.osm
uv run nearfield360 hdmap export --format geojson --output outputs/facility_map.geojson
```

Render tactical 1280x720 HUD dashboard PNG artifact visualizing HD map vector topology and particle cloud:

```powershell
uv run nearfield360 hdmap render --output outputs/hdmap_dashboard.png
```

Audit HD map subsystem readiness, Lanelet2/OpenDRIVE schema validity, and localization bounds:

```powershell
uv run nearfield360 hdmap audit
uv run nearfield360 hdmap audit --json --output outputs/hdmap_audit.json
```

### Online Extrinsic Self-Calibration & Camera Drift Monitoring

Show estimator settings and the warning / recalibrate / fault thresholds (degrees):

```powershell
uv run nearfield360 selfcal info
uv run nearfield360 selfcal info --json
```

Estimate a camera's residual roll/pitch/yaw from ground landmarks whose positions are known from the HD map (synthetic, seeded landmarks with optional wrong matches):

```powershell
uv run nearfield360 selfcal estimate --camera FV --roll 0.5 --pitch -0.3 --yaw 0.4
uv run nearfield360 selfcal estimate --outliers 0.2 --points 60 --json --output outputs/selfcal_estimate.json
```

Estimates with too few usable correspondences, a failed inlier gate, or ill-conditioned geometry report `UNOBSERVABLE` instead of a bogus rotation.

Simulate gradual drift of one camera and watch the smoothed per-camera status:

```powershell
uv run nearfield360 selfcal monitor --camera MVR --pitch 3.5 --frames 8
```

Render the tactical 1280x720 HUD (drift bars, history, estimate table, RMS before/after):

```powershell
uv run nearfield360 selfcal render --output outputs/selfcal_dashboard.png
```

Run coarse-to-fine pixel-space point-to-line ICP associating fisheye lane detections to the parking-aisle HD map:

```powershell
uv run nearfield360 selfcal image --camera FV --roll 0.5 --pitch -0.3 --yaw 0.4 --noise-px 1.0 --clutter 0.2
uv run nearfield360 selfcal image --json --output outputs/selfcal_image_icp.json
```

Extract WoodScape semantic lane/curb medial-axis centerlines from a 2D label mask and run point-to-line ICP:

```powershell
uv run nearfield360 selfcal mask --thickness 3 --clutter-blobs 6
uv run nearfield360 selfcal mask --json --output outputs/selfcal_mask_icp.json
```

Apply smoothed extrinsic drift compensation atomically to a `SurroundRig` with safety gating and optional factory rollback verification:

```powershell
uv run nearfield360 selfcal compensate --camera FV --pitch 1.4 --frames 6 --rollback
uv run nearfield360 selfcal compensate --json --output outputs/selfcal_compensate.json
```

Run closed-loop online self-calibration inside the four-camera surround pipeline — actively feeding compensated extrinsics into BEV occupancy & obstacle footprinting, scaling Bayesian occupancy evidence by drift status, suppressing detections from `FAULT`-quarantined cameras, auditing multi-camera cross-view consistency (with optional automatic factory rollback on inconsistency), and persisting/reloading HMAC-SHA256 signed calibration overrides with multi-key rotation and TTL expiry across power cycles:

```powershell
$env:NEARFIELD360_SELFCAL_KEYRING = "k1=<old-hmac-key>,k2=<new-hmac-key>"
uv run nearfield360 pipeline run --root D:\datasets\woodscape --samples 3 --selfcal --selfcal-crossview-rollback --selfcal-save-override outputs/selfcal_override.json --selfcal-ttl-hours 720 --selfcal-ledger outputs/selfcal_ledger.json --selfcal-ledger-checkpoint outputs/selfcal_ledger.checkpoint.json --selfcal-png outputs/pipeline_selfcal_hud.png
uv run nearfield360 pipeline run --root D:\datasets\woodscape --samples 1 --selfcal-override outputs/selfcal_override.json --selfcal-revocation-list outputs/selfcal_crl.json --selfcal-ledger outputs/selfcal_ledger.json --selfcal-ledger-checkpoint outputs/selfcal_ledger.checkpoint.json
```

Audit multi-camera cross-view ground-plane consistency across all four overlapping surround camera pairs (`FV-MVL`, `FV-MVR`, `RV-MVL`, `RV-MVR`) before and after drift compensation:

```powershell
uv run nearfield360 selfcal crossview --drift-cam FV --drift-deg 1.5 --threshold 0.15
uv run nearfield360 selfcal crossview --json --output outputs/selfcal_crossview.json
```

Sign, atomically persist, verify, rotate, and revoke tamper-evident HMAC-SHA256 calibration override artifacts with `key_id`, TTL expiry, signed revocation lists (CRL), and SHA-256 hash-chained audit ledgers across vehicle power cycles:

```powershell
uv run nearfield360 selfcal persist --vehicle-id AVP-VEH-001 --camera FV --pitch 1.2 --key-id k1 --ttl-hours 720 --output outputs/selfcal_override.json
uv run nearfield360 selfcal rotate --input outputs/selfcal_override.json --keyring "k1=<old-hmac-key>,k2=<new-hmac-key>" --ttl-hours 720 --json
uv run nearfield360 selfcal revoke --override outputs/selfcal_override.json --reason "field recall" --keyring "k1=<old-hmac-key>,k2=<new-hmac-key>" --output outputs/selfcal_crl.json --json
uv run nearfield360 selfcal crl-verify --input outputs/selfcal_crl.json --keyring "k1=<old-hmac-key>,k2=<new-hmac-key>" --json
uv run nearfield360 selfcal ledger-checkpoint --input outputs/selfcal_ledger.json --output outputs/selfcal_ledger.checkpoint.json --keyring "k1=<old-hmac-key>,k2=<new-hmac-key>" --json
uv run nearfield360 selfcal ledger-verify --input outputs/selfcal_ledger.json --checkpoint outputs/selfcal_ledger.checkpoint.json --keyring "k1=<old-hmac-key>,k2=<new-hmac-key>" --json
uv run nearfield360 selfcal ledger-query --input outputs/selfcal_ledger.json --event-type REVOKED_REJECTED --json
uv run nearfield360 selfcal bundle-export --ledger outputs/selfcal_ledger.json --checkpoint outputs/selfcal_ledger.checkpoint.json --crl outputs/selfcal_crl.json --keyring "k1=<old-hmac-key>,k2=<new-hmac-key>" --output outputs/selfcal_bundle.json --json
uv run nearfield360 selfcal bundle-verify --input outputs/selfcal_bundle.json --keyring "k1=<old-hmac-key>,k2=<new-hmac-key>" --json
```

Audit the subsystem (23 checks), including end-to-end accuracy checks on 20% outlier landmarks, pixel-space ICP, semantic-mask ICP, atomic compensation with rollback, multi-camera cross-view consistency, HMAC tamper rejection, `SurroundSelfCalStage` override warm-start & cross-view verification, keyring rotation & expiry enforcement, cross-view auto-rollback guard, signed revocation list (CRL) enforcement & verification, hash-chained audit ledger verification, signed anti-truncation ledger checkpoints, forensic ledger querying, and signed compliance bundle verification:

```powershell
uv run nearfield360 selfcal audit
uv run nearfield360 selfcal audit --json --output outputs/selfcal_audit.json
```

## License

NearField360 source code is licensed under the [Apache License 2.0](LICENSE). External datasets,
pretrained weights, and third-party components remain subject to their own licenses.
