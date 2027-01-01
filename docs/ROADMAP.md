# Autonomous Valet Parking (AVP) Development Roadmap

## Phase 25: Cloud Fleet Coordination, V2X Facility Dispatch & Multi-Agent Conflict Deconfliction

### 1. Objective & Expected Outcome

Deliver an end-to-end Cloud Fleet Coordination, V2X Facility Dispatch, and Multi-Agent Conflict Deconfliction subsystem for NearField360. Building directly upon Phase 24's HD Vector Mapping, Topological Route Planning, and Multi-Sensor Pose Graph Localization, Phase 25 connects individual autonomous vehicles to an intelligent facility management cloud. The system coordinates multi-vehicle fleet assignments, dispatches target bays dynamically based on facility occupancy status, synchronizes vehicle telematics over standardized V2I/V2V message schemas, predicts multi-agent spatiotemporal trajectory intersections at narrow aisles and intersections, and executes reservation-based priority scheduling and cooperative yield protocols to ensure deadlock-free facility throughput.

### 2. Scope

- **Configuration (`src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `FleetConfig` specifying heartbeat interval (`heartbeat_interval_s`), telematics timeout (`telematics_timeout_s`), time-space conflict buffer radius (`conflict_radius_m`), temporal headway margin (`temporal_headway_s`), max speed in conflict zones, and yield priority policy (`FIRST_COME_FIRST_SERVED`, `DISTANCE_TO_CONFLICT`, `MISSION_PRIORITY`).
- **Domain Models & V2X Protocols (`src/nearfield360/fleet/models.py`)**:
  - `V2XMessage` envelope with protocol version, sender ID, timestamp, and message type.
  - V2I/V2V payload schemas:
    - `VehicleHeartbeat`: Vehicle ID, timestamp, estimated pose $(x, y, \theta)$, linear velocity, current mission state, battery/fuel status, target slot ID.
    - `DispatchAssignment`: Assigned vehicle ID, assigned parking slot ID, assigned topological route ID/waypoints, expected ETA, dynamic priority level.
    - `FacilityOccupancyState`: Real-time map of vacant, occupied, reserved, and obstructed parking bays.
    - `YieldRequest` / `YieldGrant`: Negotiated right-of-way handshake at intersecting conflict points.
  - `FleetVehicleState`: Server-side representation of registered vehicles in the facility.
  - `SpatiotemporalWaypoint`: Waypoint $(x, y, \theta, t)$ defining expected arrival time window $[t_{\min}, t_{\max}]$.
  - `ConflictPoint`: Identified spatial collision zone between two vehicle trajectories with intersection point, conflicting vehicle IDs, arrival times, and resolution status.
  - `FleetDispatchReport`: Comprehensive facility telemetry and coordination report.
- **Dynamic Slot Dispatcher & Fleet Allocator (`src/nearfield360/fleet/dispatcher.py`)**:
  - Optimal slot assignment matching incoming drop-off vehicles with available facility bays (proximity, aisle congestion, slot geometry compatibility).
  - Dynamic re-assignment and lock reservation engine preventing race conditions when multiple vehicles target the same aisle.
- **Multi-Agent Spatiotemporal Deconfliction Engine (`src/nearfield360/fleet/deconfliction.py`)**:
  - Continuous trajectory sweeping detecting overlapping swept-volumes across time horizons.
  - Reservation-based intersection and aisle access control (Virtual Traffic Signal / Priority Token).
  - Speed-profile adjustment and virtual hold waypoints instructing approaching vehicles to decelerate or wait at pre-intersection staging areas until the corridor is cleared.
- **Fleet Simulator & Cloud Management Server (`src/nearfield360/fleet/server.py`)**:
  - In-process facility dispatch server simulating cloud-to-vehicle (V2I) communication, message queues, latency jitter, and packet loss tolerance.
  - Multi-agent discrete-time simulation step coordinating multiple concurrent AVP vehicles navigating through the facility simultaneously.
- **BEV Fleet Visualization & Coordination Dashboard (`src/nearfield360/fleet/viz.py`)**:
  - Multi-vehicle BEV layout rendering: each vehicle footprint color-coded by mission state and ID, planned routes, active conflict zones marked with warning halos, and slot reservation status.
  - Telemetry HUD showing fleet throughput, active conflicts resolved, average wait time, and facility capacity utilization.
- **CLI Command Group & Pipeline Integration (`src/nearfield360/cli/fleet.py`, `src/nearfield360/cli/pipeline.py`)**:
  - Dedicated CLI command group: `nearfield360 fleet` with `info`, `dispatch`, `simulate`, and `deconflict` subcommands.
  - Update release readiness audit for 17 CLI command groups.
  - Four-camera pipeline integration: `nearfield360 pipeline run --fleet-server <config>`.
- **Comprehensive Verification Suite**:
  - Unit and integration tests covering fleet config, V2X models, dispatcher, deconfliction algorithm, multi-vehicle simulation, visualization, CLI, and release audit.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `FleetConfig` defined with Pydantic validation and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Pydantic domain models for V2X protocols, heartbeats, dispatch assignments, and conflict points | `uv run pytest tests/unit/fleet/test_fleet_models.py` |
| AC-3 | `SlotDispatcher` allocates optimal bays, prevents double-booking, and handles dynamic reservation releases | `uv run pytest tests/unit/fleet/test_dispatcher.py` |
| AC-4 | `DeconflictionEngine` detects multi-agent spatiotemporal trajectory intersections and generates speed-profile adjustments / yield holds | `uv run pytest tests/unit/fleet/test_deconfliction.py` |
| AC-5 | `FleetCoordinator` simulates multi-vehicle concurrent navigation without deadlocks or collisions | `uv run pytest tests/unit/fleet/test_coordinator.py` |
| AC-6 | Multi-vehicle BEV visualization renders fleet positions, routes, conflict zones, and reservation HUD to valid PNG | `uv run pytest tests/unit/fleet/test_fleet_viz.py` |
| AC-7 | Dedicated CLI command group `nearfield360 fleet` executes `info`, `dispatch`, `simulate`, and `deconflict` | `uv run pytest tests/unit/test_fleet_cli.py` |
| AC-8 | Root CLI registers `fleet` command group, passing release audit with 17 groups | `uv run nearfield360 release audit` |
| AC-9 | Surround pipeline runner integrates fleet dispatch options and exports multi-vehicle telemetry | `uv run pytest tests/unit/test_pipeline_fleet.py` |
| AC-10 | Full test suite passes with zero failures, clean `mypy`, clean `ruff`, and successful build | `uv run pytest`, `uv run mypy`, `uv run ruff check .`, `uv build` |

### 4. Validation Plan

1. Unit tests covering config, models, dispatcher, deconfliction, coordinator, viz, CLI, and pipeline.
2. CLI integration tests verifying `nearfield360 fleet dispatch`, `fleet simulate`, `fleet deconflict` with JSON/PNG outputs.
3. Static analysis: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`.
4. Release audit: `uv run nearfield360 release audit`.
5. Full test suite: `uv run pytest -q`.

### 5. Exclusions

- Public cellular 5G-NR modem AT commands and physical SIM authentication.
- Payment billing gateways and credit card processing for commercial parking garages.
- High-frequency RF channel propagation ray-tracing (stochastic network packet loss model used).

### 6. Task List & Micro-Commit Plan

1. **Task 1: Roadmap & Fleet Config Foundation**
   - [x] 1.1 `docs: establish Phase 25 fleet coordination and V2X dispatch roadmap`
   - [x] 1.2 `feat(config): add FleetConfig and update default yaml configuration`
   - [x] 1.3 `test(config): add unit tests for FleetConfig validation`
2. **Task 2: V2X Protocols & Fleet Domain Models**
   - [x] 2.1 `feat(fleet): implement V2X message schemas, heartbeats, and dispatch models`
   - [x] 2.2 `feat(fleet): implement spatiotemporal waypoints and conflict point models`
   - [x] 2.3 `test(fleet): verify fleet domain models, serialization, and validation`
3. **Task 3: Dynamic Slot Dispatcher & Reservation Manager**
   - [x] 3.1 `feat(fleet): implement dynamic slot dispatcher with distance/congestion scoring`
   - [x] 3.2 `feat(fleet): implement bay reservation lock and lease expiry engine`
   - [x] 3.3 `test(fleet): verify dispatcher allocation fairness, collision avoidance, and slot release`
4. **Task 4: Multi-Agent Spatiotemporal Deconfliction Engine**
   - [x] 4.1 `feat(fleet): implement trajectory swept-volume intersection and headway analysis`
   - [x] 4.2 `feat(fleet): implement virtual token priority scheduling and yield velocity profiling`
   - [x] 4.3 `test(fleet): verify conflict detection, headway compliance, and deadlock prevention`
5. **Task 5: Fleet Coordinator & Multi-Vehicle Simulation**
   - [x] 5.1 `feat(fleet): implement centralized fleet coordinator and discrete-time simulation step`
   - [x] 5.2 `feat(fleet): implement V2I communication channel simulation with latency and packet drop`
   - [x] 5.3 `test(fleet): verify multi-vehicle simulation throughput, collision-free execution, and KPIs`
6. **Task 6: Multi-Vehicle BEV Layout & Coordination Visualizer**
   - [x] 6.1 `feat(fleet): implement multi-vehicle BEV layout and route conflict rendering`
   - [x] 6.2 `feat(fleet): implement fleet telemetry dashboard with throughput and utilization charts`
   - [x] 6.3 `test(fleet): verify fleet visualizer exports valid PNG artifacts`
7. **Task 7: Package Exports & CLI Command Group**
   - [x] 7.1 `feat(fleet): export public fleet API from package init`
   - [x] 7.2 `feat(cli): implement nearfield360 fleet command group (info, dispatch, simulate, deconflict)`
   - [x] 7.3 `feat(cli): register fleet CLI group and update release audit expected count to 17`
   - [x] 7.4 `feat(pipeline): integrate --fleet options into surround pipeline runner`
   - [x] 7.5 `test(cli): verify fleet CLI commands, JSON payloads, and visual outputs`
   - [x] 7.6 `test(pipeline): verify pipeline fleet integration workflow`
8. **Task 8: End-to-End Documentation, Self-Review & Delivery**
   - [x] 8.1 `docs: update README with Phase 25 fleet coordination capabilities and CLI usage`
   - [x] 8.2 `docs(progress): document completed Phase 25 milestone, Decision Log, and verification gates`
   - [x] 8.3 `test: verify full suite, strict typing, linting, formatting, coverage, and release audit`

---

## Phase 26: Autonomous EV Charging Dispatch, Power Grid Management & Robot/Automated Bay Scheduling

### 1. Objective & Expected Outcome

Deliver an end-to-end Autonomous EV Charging Dispatch, Facility Grid Power Management, and Automated Charging Bay Scheduling subsystem for NearField360. Building on Phase 24's HD Vector Mapping and Phase 25's Cloud Fleet Coordination, Phase 26 empowers smart AVP facilities to autonomously schedule electric vehicles (EVs) for charging sessions, model dynamic battery state-of-charge (SoC) profiles, respect facility transformer power limits through peak-shaving and dynamic load balancing, orchestrate multi-phase parking (regular bay → charging bay → relocation to staging bay upon target SoC), and simulate automated robotic arm / conductive underbody charging hardware.

### 2. Scope

- **Configuration (`src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `ChargingConfig` specifying total facility grid power capacity (`facility_grid_power_kw`), peak-shaving threshold (`peak_shaving_threshold_ratio`), charger station default specs (Level 2 AC vs DC Fast), default target SoC (`default_target_soc`), critical low SoC threshold (`critical_soc_threshold`), idle penalty tariff (`idle_penalty_per_min`), and robotic plug docking dwell time (`plug_dock_dwell_s`).
- **Domain Models & Charging Protocol (`src/nearfield360/charging/models.py`)**:
  - `ChargerType` (`AC_LEVEL_2`, `DC_FAST_50KW`, `DC_FAST_150KW`, `ROBOTIC_UNDERBODY_PDU`).
  - `ChargerPortStatus` (`AVAILABLE`, `OCCUPIED_CHARGING`, `OCCUPIED_COMPLETE_WAITING_RELOCATION`, `OUT_OF_SERVICE`).
  - `ChargerBay`: ID, slot ID reference, charger type, max power rating (kW), current power deliverable (kW), hardware status, efficiency rating ($0.0 - 1.0$).
  - `EVBatteryState`: Vehicle ID, battery capacity (kWh), current SoC ($0.0 - 1.0$), max acceptance rate (kW), target SoC, degradation factor.
  - `ChargingSession`: Session ID, vehicle ID, charger bay ID, start timestamp, completion timestamp, energy delivered (kWh), peak power (kW), status (`PENDING_DOCKING`, `ACTIVE_CHARGING`, `TOPPING_OFF`, `COMPLETED`, `IDLE_OVERSTAY`), estimated time to target SoC (ETA).
  - `FacilityPowerSummary`: Total capacity, instantaneous draw, available headroom, active sessions count, throttled sessions count, load factor.
  - `ChargingDispatchReport`: Full telemetry report of all bays, sessions, grid load, and relocation queues.
- **Dynamic Power Balancer & Peak Shaving Engine (`src/nearfield360/charging/grid.py`)**:
  - `GridPowerManager`: Real-time allocation of power across active charging sessions ensuring the instantaneous aggregate draw never exceeds `facility_grid_power_kw`. Proportional and priority-weighted curtailment (e.g. low SoC vehicles receive higher power shares during grid peak demand).
- **EV Charging Scheduler & Relocation Queue Manager (`src/nearfield360/charging/scheduler.py`)**:
  - `ChargingScheduler`: Prioritizes charging queue based on arrival urgency, current SoC, departure deadlines, and charger hardware compatibility.
  - Generates multi-phase AVP missions: dispatching vehicle to a charging bay, monitoring charge completion, and triggering automated relocation dispatches to free the charging bay for the next vehicle once target SoC is reached.
- **Automated Charging Hardware Simulation (`src/nearfield360/charging/hardware.py`)**:
  - Simulates non-linear CC/CV (Constant Current / Constant Voltage) battery charging curves, robotic plug mating/unmating sequences, connector safety handshakes, and fault protection.
- **BEV Charging Facility Visualizer & Telemetry Dashboard (`src/nearfield360/charging/viz.py`)**:
  - Dual-panel BEV layout rendering: left panel shows facility map with highlighted charging bays (color-coded by charger status: green=available, amber=charging, cyan=completed/relocating, red=faulted), active cable/plug lines to vehicle footprints, SoC gauge badges; right panel displays real-time grid power consumption curves, capacity limit line, individual vehicle SoC progress bars, and queue status.
- **CLI Command Group (`nearfield360 charging`) & Release Audit (`src/nearfield360/cli/charging.py`, `src/nearfield360/cli/release.py`)**:
  - Subcommands: `info` (inspect facility charging stations and power capacity), `schedule` (schedule vehicles for charging sessions), `simulate` (step multi-vehicle charging simulation with dynamic power throttling), and `grid` (inspect grid power status).
  - Register `charging` CLI command group in `app.py` and update release audit expected count from 17 to 18 groups.
- **Pipeline Runner Integration (`src/nearfield360/cli/pipeline.py`)**:
  - Support `--charging` flag on `nearfield360 pipeline run` to integrate charging session telemetry into the multi-camera perception pipeline report.
- **Comprehensive Verification Suite**:
  - Unit tests covering configuration, domain models, power balancer, scheduling & relocation queue, hardware simulation, visualization, CLI, and pipeline integration.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `ChargingConfig` defined with Pydantic validation and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Pydantic domain models for charger bays, battery states, charging sessions, and grid summaries | `uv run pytest tests/unit/charging/test_charging_models.py` |
| AC-3 | `GridPowerManager` enforces peak shaving and dynamically balances power across sessions without exceeding grid limit | `uv run pytest tests/unit/charging/test_grid.py` |
| AC-4 | `ChargingScheduler` prioritizes queue, assigns bays, and issues relocation dispatches upon reaching target SoC | `uv run pytest tests/unit/charging/test_scheduler.py` |
| AC-5 | Charging hardware simulator models CC/CV charging curves and robotic connector docking dwell | `uv run pytest tests/unit/charging/test_hardware.py` |
| AC-6 | Dual-panel BEV visualizer renders charging bays, vehicle SoC badges, and grid power telemetry HUD to valid PNG | `uv run pytest tests/unit/charging/test_charging_viz.py` |
| AC-7 | Dedicated CLI command group `nearfield360 charging` executes `info`, `schedule`, `simulate`, and `grid` | `uv run pytest tests/unit/test_charging_cli.py` |
| AC-8 | Root CLI registers `charging` command group, passing release audit with 18 groups | `uv run nearfield360 release audit` |
| AC-9 | Surround pipeline runner integrates `--charging` option and exports charging telemetry in report | `uv run pytest tests/unit/test_pipeline_charging.py` |
| AC-10 | Full test suite passes with zero failures, clean `mypy`, clean `ruff`, and successful build | `uv run pytest`, `uv run mypy`, `uv run ruff check .`, `uv build` |

### 4. Validation Plan

1. Unit tests covering config, models, grid power manager, scheduler, hardware, viz, CLI, and pipeline.
2. CLI integration tests verifying `nearfield360 charging schedule`, `charging simulate`, `charging grid` with JSON/PNG outputs.
3. Static analysis: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`.
4. Release audit: `uv run nearfield360 release audit`.
5. Full test suite: `uv run pytest -q`.

### 5. Exclusions

- High-voltage physical electrical wiring diagrams and inverter hardware firmware flashing.
- ISO 15118 TLS certificate cryptographic chain verification with external cloud payment clearinghouses.
- Three-phase AC waveform harmonics and reactive power (kVAR) modeling (active power kW modeled).

### 6. Task List & Micro-Commit Plan

1. **Task 1: Roadmap & Charging Config Foundation**
   - [x] 1.1 `docs: establish Phase 26 EV charging dispatch and power management roadmap`
   - [x] 1.2 `feat(config): add ChargingConfig and update default yaml configuration`
   - [x] 1.3 `test(config): add unit tests for ChargingConfig validation and environment overrides`
2. **Task 2: Charging Domain Models & Session Protocols**
   - [x] 2.1 `feat(charging): implement charger bays, battery state, and charging session models`
   - [x] 2.2 `feat(charging): implement facility power summary and dispatch report models`
   - [x] 2.3 `test(charging): verify charging domain models, serialization, and validation`
3. **Task 3: Grid Power Manager & Dynamic Load Balancing**
   - [x] 3.1 `feat(charging): implement grid power manager with dynamic load balancing and peak shaving`
   - [x] 3.2 `test(charging): verify power curtailment, priority allocation, and grid limit compliance`
4. **Task 4: EV Charging Scheduler & Relocation Queue Manager**
   - [x] 4.1 `feat(charging): implement charging queue scheduler with priority scoring and bay allocation`
   - [x] 4.2 `feat(charging): implement charge completion monitoring and relocation queue generation`
   - [x] 4.3 `test(charging): verify scheduling fairness, bay assignments, and relocation triggers`
5. **Task 5: Charging Hardware & Non-Linear CC/CV Battery Simulation**
   - [x] 5.1 `feat(charging): implement non-linear CC/CV battery curve and robotic docking simulation`
   - [x] 5.2 `test(charging): verify battery charging curves, docking dwell, and energy calculations`
6. **Task 6: BEV Charging Visualizer & Telemetry Dashboard**
   - [x] 6.1 `feat(charging): implement BEV charging layout rendering with SoC badges and cable connections`
   - [x] 6.2 `feat(charging): implement grid power curve and vehicle SoC progress telemetry charts`
   - [x] 6.3 `test(charging): verify charging visualizer exports valid PNG artifacts`
7. **Task 7: Package Exports, CLI Command Group & Pipeline Integration**
   - [x] 7.1 `feat(charging): export public charging API from package init`
   - [x] 7.2 `feat(cli): implement nearfield360 charging command group (info, schedule, simulate, grid)`
   - [x] 7.3 `feat(cli): register charging CLI group and update release audit expected count to 18`
   - [x] 7.4 `feat(pipeline): integrate --charging options into surround pipeline runner`
   - [x] 7.5 `test(cli): verify charging CLI commands, JSON payloads, and visual outputs`
   - [x] 7.6 `test(pipeline): verify pipeline charging integration workflow`
8. **Task 8: End-to-End Documentation, Self-Review & Delivery**
   - [x] 8.1 `docs: update README with Phase 26 EV charging dispatch capabilities and CLI usage`
   - [x] 8.2 `docs(progress): document completed Phase 26 milestone, Decision Log, and verification gates`
   - [x] 8.3 `test: verify full suite, strict typing, linting, formatting, coverage, and release audit`

---

## Phase 27: Autonomous Valet Parking Smart Billing, Dynamic Tariffs & Cryptographic Session Receipts

### 1. Objective & Expected Outcome

Deliver an end-to-end Autonomous Valet Parking Smart Billing, Dynamic Tariffs, and Cryptographically Signed Session Receipts subsystem for NearField360. Building on Phase 24's HD Vector Mapping, Phase 25's Cloud Fleet Coordination, and Phase 26's EV Charging Dispatch, Phase 27 provides facilities with automated parking fee calculation, dynamic demand tariffs (congestion pricing and peak-hour multipliers), multi-component billing (parking dwell time, EV energy consumed, charging idle overstay fines, and priority valet premium fees), cryptographic SHA-256 HMAC session receipt signing for tamper-evident auditing, and exportable financial settlement reports.

### 2. Scope

- **Configuration (`src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `BillingConfig` specifying base parking hourly rate (`base_hourly_rate`), peak-hour congestion multiplier (`peak_multiplier`), energy tariff per kWh (`kwh_tariff`), charging idle overstay penalty per minute (`idle_overstay_per_min`), valet service flat fee (`valet_service_fee`), free grace period in minutes (`grace_period_minutes`), and receipt HMAC secret key (`receipt_hmac_secret`).
- **Domain Models & Billing Protocol (`src/nearfield360/billing/models.py`)**:
  - `TariffTier` (`STANDARD`, `PEAK_CONGESTION`, `EV_PREMIUM`, `OVERNIGHT_DISCOUNT`).
  - `PaymentStatus` (`PENDING`, `SETTLED`, `WAIVED`, `DISPUTED`).
  - `BillingItem`: Line item description, category (`PARKING_TIME`, `EV_ENERGY`, `IDLE_OVERSTAY`, `VALET_SERVICE`), quantity, unit price, total amount.
  - `ParkingReceipt`: Receipt ID, vehicle ID, entry timestamp, exit timestamp, duration minutes, itemized charges list, subtotal, tax, total charged, tariff tier, payment status, cryptographic HMAC signature, and verification digest.
  - `FinancialSettlementReport`: Total revenue, parking revenue, energy revenue, penalty revenue, transactions count, average session dwell, and settlement timestamp.
- **Dynamic Tariff & Pricing Engine (`src/nearfield360/billing/tariffs.py`)**:
  - `TariffEngine`: Calculates dynamic hourly rate based on facility occupancy load factor (dynamic congestion pricing) and time-of-day multipliers. Applies grace period deductions (sessions shorter than grace period incur zero parking charge).
- **Billing Calculator & Session Auditor (`src/nearfield360/billing/calculator.py`)**:
  - `BillingCalculator`: Combines parking dwell durations, EV energy delivered, and charger overstay dwell to compute itemized line items.
  - Generates verifiable `ParkingReceipt` with cryptographic SHA-256 HMAC signature using facility secret key.
  - `ReceiptVerifier`: Validates receipt integrity and detects tampering or forged billing amounts.
- **Financial Settlement & Facility Revenue Reporter (`src/nearfield360/billing/settlement.py`)**:
  - Aggregates multi-session receipts into `FinancialSettlementReport`.
  - Calculates occupancy-revenue correlation, average revenue per bay, and EV charging gross profit.
- **BEV Billing & Revenue Visualizer (`src/nearfield360/billing/viz.py`)**:
  - Dual-panel BEV layout rendering: left panel shows facility map with bays color-coded by revenue generation status and active billing badges; right panel displays revenue breakdown chart (parking vs energy vs penalty), tariff curve, and financial KPI summary.
- **CLI Command Group (`nearfield360 billing`) & Release Audit (`src/nearfield360/cli/billing.py`, `src/nearfield360/cli/release.py`)**:
  - Subcommands: `info` (inspect active tariff schedule and pricing policies), `calculate` (compute bill for completed session), `receipt` (generate signed receipt and verify cryptographic signature), `settle` (generate facility settlement report).
  - Register `billing` CLI command group in `app.py` and update release audit expected count from 18 to 19 groups.
- **Pipeline Runner Integration (`src/nearfield360/cli/pipeline.py`)**:
  - Support `--billing` flag on `nearfield360 pipeline run` to integrate billing calculations and receipt generation into perception pipeline summary.
- **Comprehensive Verification Suite**:
  - Unit tests covering configuration, domain models, tariff engine, billing calculator, cryptographic receipt verification, settlement aggregator, visualizer, CLI, and pipeline integration.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `BillingConfig` defined with Pydantic validation and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Pydantic domain models for billing items, parking receipts, tariff tiers, and settlement reports | `uv run pytest tests/unit/billing/test_billing_models.py` |
| AC-3 | `TariffEngine` calculates dynamic pricing based on occupancy load and enforces grace period rules | `uv run pytest tests/unit/billing/test_tariffs.py` |
| AC-4 | `BillingCalculator` computes itemized parking, EV charging, and overstay charges accurately | `uv run pytest tests/unit/billing/test_calculator.py` |
| AC-5 | Cryptographic SHA-256 HMAC receipt signing and verification detects tampered receipt payloads | `uv run pytest tests/unit/billing/test_receipt_crypto.py` |
| AC-6 | `SettlementAggregator` generates comprehensive financial reports with revenue breakdown | `uv run pytest tests/unit/billing/test_settlement.py` |
| AC-7 | Dual-panel BEV visualizer renders facility revenue map and financial telemetry charts to PNG | `uv run pytest tests/unit/billing/test_billing_viz.py` |
| AC-8 | Dedicated CLI command group `nearfield360 billing` executes `info`, `calculate`, `receipt`, and `settle` | `uv run pytest tests/unit/test_billing_cli.py` |
| AC-9 | Root CLI registers `billing` command group, passing release audit with 19 groups | `uv run nearfield360 release audit` |
| AC-10 | Surround pipeline runner integrates `--billing` option and exports billing telemetry in report | `uv run pytest tests/unit/test_pipeline_billing.py` |
| AC-11 | Full test suite passes with zero failures, clean `mypy`, clean `ruff`, and successful build | `uv run pytest`, `uv run mypy`, `uv run ruff check .`, `uv build` |

### 4. Validation Plan

1. Unit tests covering config, models, tariffs, calculator, crypto verification, settlement, viz, CLI, and pipeline.
2. CLI integration tests verifying `nearfield360 billing calculate`, `billing receipt`, `billing settle` with JSON/PNG outputs.
3. Static analysis: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`.
4. Release audit: `uv run nearfield360 release audit`.
5. Full test suite: `uv run pytest -q`.

### 5. Exclusions

- Integration with external bank clearinghouses, payment gateways (Stripe/PayPal), or credit card PCI-DSS terminal hardware.
- Real-time tax authority online fiscal register submission protocols.
- Cash collection / coin vault mechatronics.

### 6. Task List & Micro-Commit Plan

1. **Task 1: Roadmap & Billing Config Foundation**
   - [x] 1.1 `docs: establish Phase 27 AVP smart billing and cryptographic receipts roadmap`
   - [x] 1.2 `feat(config): add BillingConfig and update default yaml configuration`
   - [x] 1.3 `test(config): add unit tests for BillingConfig validation and environment overrides`
2. **Task 2: Billing Domain Models & Protocol Schemas**
   - [x] 2.1 `feat(billing): implement tariff tiers, billing items, and receipt models`
   - [x] 2.2 `feat(billing): implement financial settlement report models`
   - [x] 2.3 `test(billing): verify billing domain models, serialization, and validation`
3. **Task 3: Dynamic Tariff Engine & Congestion Pricing**
   - [x] 3.1 `feat(billing): implement dynamic tariff engine with occupancy load multipliers and grace period`
   - [x] 3.2 `test(billing): verify dynamic pricing tiers, peak multipliers, and grace period deduction`
4. **Task 4: Billing Calculator & Cryptographic Receipt Signing**
   - [x] 4.1 `feat(billing): implement itemized billing calculator for dwell, energy, and overstay fines`
   - [x] 4.2 `feat(billing): implement cryptographic SHA-256 HMAC receipt signing and verification`
   - [x] 4.3 `test(billing): verify billing calculation accuracy, HMAC signature generation, and tamper detection`
5. **Task 5: Financial Settlement Aggregator**
   - [x] 5.1 `feat(billing): implement financial settlement aggregator and revenue metrics calculator`
   - [x] 5.2 `test(billing): verify settlement aggregation, revenue categorization, and KPIs`
6. **Task 6: BEV Billing Visualizer & Telemetry Dashboard**
   - [x] 6.1 `feat(billing): implement BEV revenue map and bay billing badge visualizer`
   - [x] 6.2 `feat(billing): implement financial breakdown telemetry charts and KPI rendering`
   - [x] 6.3 `test(billing): verify billing visualizer exports valid PNG artifacts`
7. **Task 7: Package Exports, CLI Command Group & Pipeline Integration**
   - [x] 7.1 `feat(billing): export public billing API from package init`
   - [x] 7.2 `feat(cli): implement nearfield360 billing command group (info, calculate, receipt, settle)`
   - [x] 7.3 `feat(cli): register billing CLI group and update release audit expected count to 19`
   - [x] 7.4 `feat(pipeline): integrate --billing options into surround pipeline runner`
   - [x] 7.5 `test(cli): verify billing CLI commands, JSON payloads, and visual outputs`
   - [x] 7.6 `test(pipeline): verify pipeline billing integration workflow`
8. **Task 8: End-to-End Documentation, Self-Review & Delivery**
   - [x] 8.1 `docs: update README with Phase 27 smart billing capabilities and CLI usage`
   - [x] 8.2 `docs(progress): document completed Phase 27 milestone, Decision Log, and verification gates`
   - [x] 8.3 `test: verify full suite, strict typing, linting, formatting, coverage, and release audit`

---

## Phase 28: Multi-Tenant Facility Partitioning, Fleet Operator SLA Management & Reserved VIP Corridor Access

### 1. Objective & Expected Outcome

Deliver an end-to-end Multi-Tenant Facility Partitioning, Fleet Operator SLA Management, and Reserved VIP Corridor Access subsystem for NearField360. Building on Phase 24's HD Vector Mapping, Phase 25's Cloud Fleet Coordination, Phase 26's EV Charging Dispatch, and Phase 27's Smart Billing, Phase 28 enables autonomous valet parking garages to partition facilities into dedicated tenant zones (e.g. ride-hail fleets, car-sharing services, hotel guest VIPs, and public transient parkers). The system enforces operator quota allocations, monitors Service Level Agreements (SLAs: wait times, turnaround guarantees, breach penalties), and schedules exclusive VIP express corridors to grant prioritized vehicles right-of-way through congested facility bottlenecks.

### 2. Scope

- **Configuration (`src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `TenantConfig` specifying default tenant zone quota ratio (`default_quota_ratio`), SLA max dispatch wait time in seconds (`sla_max_dispatch_wait_s`), SLA breach penalty rate per minute (`sla_breach_penalty_per_min`), VIP priority weight multiplier (`vip_priority_multiplier`), express corridor preemption time buffer in seconds (`express_preemption_buffer_s`), and max concurrent tenant partitions (`max_tenant_partitions`).
- **Domain Models & Multi-Tenant Protocol (`src/nearfield360/tenant/models.py`)**:
  - `TenantTier` (`PUBLIC_TRANSIENT`, `COMMERCIAL_FLEET`, `CAR_SHARING`, `VIP_EXECUTIVE`).
  - `AccessPermission` (`STANDARD_ACCESS`, `PRIORITY_ACCESS`, `RESTRICTED_ACCESS`, `EXCLUSIVE_VIP`).
  - `TenantPartition`: Partition ID, tenant name, tier, assigned slot IDs, dedicated bay quota, current bay occupancy, active vehicle count, and access permissions.
  - `TenantSLAContract`: Contract ID, tenant ID, max allowed dispatch latency seconds, target bay availability ratio, breach penalty rate, and breach count.
  - `VIPExpressCorridor`: Corridor ID, designated lane IDs, active reservation vehicle ID, reservation start timestamp, reservation duration seconds, and preemption status.
  - `TenantPartitionReport`: Summary of all partitions, quota utilization, SLA compliance rates, breach penalties, and active VIP corridors.
- **Tenant Partitioning & Quota Enforcement Engine (`src/nearfield360/tenant/manager.py`)**:
  - `TenantManager`: Allocates and validates slot assignments respecting tenant zone boundaries. Blocks unauthorized vehicles from entering restricted tenant partitions. Dynamically recalculates quota usage and triggers overflow policies.
- **Fleet Operator SLA Monitor & Breach Auditor (`src/nearfield360/tenant/sla.py`)**:
  - `SLAMonitor`: Tracks vehicle dispatch request-to-arrival dwell times. Evaluates SLA contract compliance and calculates monetary breach penalties incurred by the facility when wait thresholds are exceeded.
- **VIP Express Corridor Reservation & Preemption Engine (`src/nearfield360/tenant/corridor.py`)**:
  - `VIPCorridorManager`: Reserves dedicated express driving lanes for high-priority VIP/commercial vehicles. Issues virtual preemption hold tokens to standard fleet vehicles approaching designated corridor intersections, clearing the route before the VIP vehicle arrives.
- **BEV Multi-Tenant Partition Visualizer (`src/nearfield360/tenant/viz.py`)**:
  - Dual-panel BEV layout rendering: left panel shows facility map with parking bays color-coded by tenant partition (e.g., green=Public, blue=Ride-Hail Fleet, purple=Car-Sharing, gold=VIP Executive), with glowing express corridor routes; right panel displays tenant quota gauge charts, SLA compliance gauges, and active corridor reservations.
- **CLI Command Group (`nearfield360 tenant`) & Release Audit (`src/nearfield360/cli/tenant.py`, `src/nearfield360/cli/release.py`)**:
  - Subcommands: `info` (inspect tenant partitions, quotas, and SLAs), `partition` (configure/assign bays to a tenant), `corridor` (reserve/preempt an express corridor), `audit` (evaluate SLA compliance and generate tenant report).
  - Register `tenant` CLI command group in `app.py` and update release audit expected count from 19 to 20 groups.
- **Pipeline Runner Integration (`src/nearfield360/cli/pipeline.py`)**:
  - Support `--tenant` flag on `nearfield360 pipeline run` to integrate tenant zone partition status and SLA metrics into perception pipeline summary.
- **Comprehensive Verification Suite**:
  - Unit tests covering configuration, domain models, partition manager, SLA monitor, corridor preemption, visualizer, CLI, and pipeline integration.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `TenantConfig` defined with Pydantic validation and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Pydantic domain models for tenant partitions, SLA contracts, express corridors, and reports | `uv run pytest tests/unit/tenant/test_tenant_models.py` |
| AC-3 | `TenantManager` partitions bays, enforces quota constraints, and restricts unauthorized access | `uv run pytest tests/unit/tenant/test_manager.py` |
| AC-4 | `SLAMonitor` measures dispatch latency, tracks SLA compliance, and calculates breach penalties | `uv run pytest tests/unit/tenant/test_sla.py` |
| AC-5 | `VIPCorridorManager` reserves express lanes and preempts standard traffic at conflict points | `uv run pytest tests/unit/tenant/test_corridor.py` |
| AC-6 | Dual-panel BEV visualizer renders tenant partitions, VIP lanes, and SLA dashboard to PNG | `uv run pytest tests/unit/tenant/test_tenant_viz.py` |
| AC-7 | Dedicated CLI command group `nearfield360 tenant` executes `info`, `partition`, `corridor`, and `audit` | `uv run pytest tests/unit/test_tenant_cli.py` |
| AC-8 | Root CLI registers `tenant` command group, passing release audit with 20 groups | `uv run nearfield360 release audit` |
| AC-9 | Surround pipeline runner integrates `--tenant` option and exports tenant telemetry in report | `uv run pytest tests/unit/test_pipeline_tenant.py` |
| AC-10 | Full test suite passes with zero failures, clean `mypy`, clean `ruff`, and successful build | `uv run pytest`, `uv run mypy`, `uv run ruff check .`, `uv build` |

### 4. Validation Plan

1. Unit tests covering config, models, partition manager, SLA monitor, corridor manager, viz, CLI, and pipeline.
2. CLI integration tests verifying `nearfield360 tenant partition`, `tenant corridor`, `tenant audit` with JSON/PNG outputs.
3. Static analysis: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`.
4. Release audit: `uv run nearfield360 release audit`.
5. Full test suite: `uv run pytest -q`.

### 5. Exclusions

- Multi-facility cross-city roaming federated identity management (SAML/OAuth2).
- Integration with municipal Department of Transportation public traffic lights.
- Biometric facial recognition at driver pickup lounge.

### 6. Task List & Micro-Commit Plan

1. **Task 1: Roadmap & Tenant Config Foundation**
   - [x] 1.1 `docs: establish Phase 28 multi-tenant partitioning and SLA corridors roadmap`
   - [x] 1.2 `feat(config): add TenantConfig and update default yaml configuration`
   - [x] 1.3 `test(config): add unit tests for TenantConfig validation and environment overrides`
2. **Task 2: Tenant Domain Models & Partition Schemas**
   - [x] 2.1 `feat(tenant): implement tenant partitions, SLA contracts, and corridor models`
   - [x] 2.2 `feat(tenant): implement tenant partition summary and audit report models`
   - [x] 2.3 `test(tenant): verify tenant domain models, serialization, and validation`
3. **Task 3: Tenant Partitioning & Quota Enforcement Engine**
   - [x] 3.1 `feat(tenant): implement tenant partition manager with quota enforcement and access control`
   - [x] 3.2 `test(tenant): verify partition slot allocation, quota limits, and access rejection`
4. **Task 4: Fleet Operator SLA Monitor & Breach Auditor**
   - [x] 4.1 `feat(tenant): implement SLA monitor with dispatch latency tracking and penalty calculation`
   - [x] 4.2 `test(tenant): verify SLA compliance scoring, latency measurements, and breach penalties`
5. **Task 5: VIP Express Corridor Reservation & Preemption Engine**
   - [x] 5.1 `feat(tenant): implement VIP express corridor reservation and traffic preemption`
   - [x] 5.2 `test(tenant): verify corridor reservations, conflict clearance, and preemption holds`
6. **Task 6: BEV Multi-Tenant Partition Visualizer**
   - [x] 6.1 `feat(tenant): implement BEV tenant partition zone map and VIP corridor rendering`
   - [x] 6.2 `feat(tenant): implement quota utilization gauges and SLA telemetry HUD`
   - [x] 6.3 `test(tenant): verify tenant visualizer exports valid PNG artifacts`
7. **Task 7: Package Exports, CLI Command Group & Pipeline Integration**
   - [x] 7.1 `feat(tenant): export public tenant API from package init`
   - [x] 7.2 `feat(cli): implement nearfield360 tenant command group (info, partition, corridor, audit)`
   - [x] 7.3 `feat(cli): register tenant CLI group and update release audit expected count to 20`
   - [x] 7.4 `feat(pipeline): integrate --tenant options into surround pipeline runner`
   - [x] 7.5 `test(cli): verify tenant CLI commands, JSON payloads, and visual outputs`
   - [x] 7.6 `test(pipeline): verify pipeline tenant integration workflow`
8. **Task 8: End-to-End Documentation, Self-Review & Delivery**
   - [x] 8.1 `docs: update README with Phase 28 multi-tenant partitioning capabilities and CLI usage`
   - [x] 8.2 `docs(progress): document completed Phase 28 milestone, Decision Log, and verification gates`
   - [x] 8.3 `test: verify full suite, strict typing, linting, formatting, coverage, and release audit`

---

## Phase 29: Curbside Drop-off/Pick-up Staging, Dwell Management & Pedestrian Safety Interlocks

### 1. Objective & Expected Outcome

Deliver an end-to-end Curbside Drop-off & Pick-up (DOPU) Staging, Dwell Management, and Pedestrian Safety Interlock subsystem for NearField360. Building on Phase 24's HD Vector Mapping, Phase 25's Fleet Coordination, Phase 26's Charging Dispatch, Phase 27's Smart Billing, and Phase 28's Multi-Tenant Partitioning, Phase 29 implements the critical Human-Machine Interface Handover Zone (ISO 23374 AVP Type 2). The system manages dedicated curbside drop-off and pick-up staging bays, tracks driver/passenger egress and ingress, enforces safety interlocks that inhibit autonomous motion while doors/trunks are open or pedestrians are detected in the active clearance envelope, optimizes curbside dwell times, queues vehicles awaiting available pick-up bays, and visualizes curbside telemetry and safety interlock statuses.

### 2. Scope

- **Configuration (`src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `CurbsideConfig` specifying max drop-off dwell time (`max_dropoff_dwell_s`), max pick-up boarding dwell time (`max_pickup_dwell_s`), pedestrian critical safety radius (`pedestrian_safety_radius_m`), interlock clearance hold debounce duration (`interlock_clearance_hold_s`), curbside staging bays capacity (`staging_capacity`), and overstay penalty tariff (`overstay_penalty_per_min`).
- **Domain Models & Handover Schemas (`src/nearfield360/curbside/models.py`)**:
  - `HandoverType`: Enum representing `DROPOFF` and `PICKUP`.
  - `BayStatus`: Enum representing `VACANT`, `OCCUPIED_UNLOADING`, `OCCUPIED_BOARDING`, `HANDOVER_READY`, and `CLEARING`.
  - `SafetyInterlockStatus`: Enum representing `ENGAGED_DOOR_OPEN`, `ENGAGED_PEDESTRIAN_PROXIMITY`, `ENGAGED_TRUNK_OPEN`, and `DISENGAGED_CLEAR`.
  - `CurbsideBay`: ID, bay type, status, occupied vehicle ID, occupancy start timestamp, current interlock state.
  - `CurbsideMission`: Mission ID, vehicle ID, handover type, assigned bay ID, requested at, completed at, dwell seconds, interlock events count, overstay penalty.
  - `PedestrianDetection`: ID, distance_m, relative_bearing_rad, in_critical_zone: bool.
  - `CurbsideReport`: Comprehensive facility curbside handover audit report.
- **Pedestrian Safety Interlock Engine (`src/nearfield360/curbside/safety.py`)**:
  - `SafetyInterlockEngine`: Enforces safety invariants inhibiting vehicle motion (`is_motion_permitted == False`) when doors/trunks are unlatched or pedestrians encroach within `pedestrian_safety_radius_m`.
  - Implements temporal debounce clearance holding ensuring uninterrupted clearance for `interlock_clearance_hold_s` before disengaging interlocks.
- **Curbside Staging & Dwell Queue Manager (`src/nearfield360/curbside/manager.py`)**:
  - `CurbsideManager`: Coordinates arrival staging, drop-off handover lifecycle, passenger pick-up summon queue, bay assignment, and overstay penalty calculations.
- **BEV Curbside & Safety HUD Visualizer (`src/nearfield360/curbside/viz.py`)**:
  - Dual-panel BEV layout rendering curbside staging bays, vehicle footprints, highlighted pedestrian safety envelope circles (green=clear, red=interlocked), passenger ingress/egress markers, and right-panel curbside queue and safety HUD.
- **CLI Command Group (`nearfield360 curbside`) & Release Audit (`src/nearfield360/cli/curbside.py`, `src/nearfield360/cli/release.py`)**:
  - Subcommands: `info` (inspect curbside thresholds and bay capacity), `dropoff` (simulate vehicle arrival, passenger egress, and autonomous handover), `summon` (simulate summon request, pick-up bay dispatch, boarding, and departure), and `audit` (facility curbside performance audit).
  - Register `curbside` in `app.py` and update release audit expected count from 20 to 21 groups.
- **Pipeline Runner Integration (`src/nearfield360/cli/pipeline.py`)**:
  - Support `--curbside` flag on `nearfield360 pipeline run` to integrate curbside handover telemetry into the surround perception report.
- **Comprehensive Verification Suite**:
  - Unit and integration tests covering curbside config, models, safety interlock engine, curbside manager, visualizer, CLI, and pipeline runner.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `CurbsideConfig` defined with Pydantic validation and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Pydantic domain models for curbside bays, missions, pedestrian detections, and audit reports | `uv run pytest tests/unit/curbside/test_curbside_models.py` |
| AC-3 | `SafetyInterlockEngine` inhibits motion when doors/trunks open or pedestrians encroach, requiring clearance hold | `uv run pytest tests/unit/curbside/test_safety.py` |
| AC-4 | `CurbsideManager` allocates staging bays, handles drop-off/pick-up lifecycle, and calculates dwell overstay | `uv run pytest tests/unit/curbside/test_manager.py` |
| AC-5 | Dual-panel BEV visualizer renders curbside bays, safety circles, and queue HUD to PNG | `uv run pytest tests/unit/curbside/test_curbside_viz.py` |
| AC-6 | Dedicated CLI command group `nearfield360 curbside` executes `info`, `dropoff`, `summon`, and `audit` | `uv run pytest tests/unit/test_curbside_cli.py` |
| AC-7 | Root CLI registers `curbside` command group, passing release audit with 21 groups | `uv run nearfield360 release audit` |
| AC-8 | Surround pipeline runner integrates `--curbside` option and exports curbside telemetry in report | `uv run pytest tests/unit/test_pipeline_curbside.py` |
| AC-9 | Full test suite passes with zero failures, clean `mypy`, clean `ruff`, and successful build | `uv run pytest`, `uv run mypy`, `uv run ruff check .`, `uv build` |

### 4. Validation Plan

1. Unit tests covering config, models, safety interlock engine, curbside manager, viz, CLI, and pipeline.
2. CLI integration tests verifying `nearfield360 curbside dropoff`, `curbside summon`, `curbside audit` with JSON/PNG outputs.
3. Static analysis: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`.
4. Release audit: `uv run nearfield360 release audit`.
5. Full test suite: `uv run pytest -q`.

### 5. Exclusions

- High-voltage overhead robotic pantograph charging inside curbside passenger bays.
- Automated passenger luggage conveyor belt weighing integration.
- Public road municipal traffic ticketing integration.

### 6. Task List & Micro-Commit Plan

1. **Task 1: Roadmap & Curbside Config Foundation**
   - [x] 1.1 `docs: establish Phase 29 curbside staging and pedestrian safety interlocks roadmap`
   - [x] 1.2 `feat(config): add CurbsideConfig and update default yaml configuration`
   - [x] 1.3 `test(config): add unit tests for CurbsideConfig validation and environment overrides`
2. **Task 2: Curbside Domain Models & Handover Schemas**
   - [x] 2.1 `feat(curbside): implement curbside bays, missions, pedestrian, and interlock models`
   - [x] 2.2 `feat(curbside): implement curbside audit report models`
   - [x] 2.3 `test(curbside): verify curbside domain models, serialization, and validation`
3. **Task 3: Pedestrian Safety Interlock Engine**
   - [x] 3.1 `feat(curbside): implement pedestrian safety interlock engine with clearance debounce`
   - [x] 3.2 `test(curbside): verify interlock inhibition on door/trunk open and pedestrian proximity`
4. **Task 4: Curbside Staging & Dwell Queue Manager**
   - [x] 4.1 `feat(curbside): implement curbside staging manager with dwell tracking and overstay penalties`
   - [x] 4.2 `test(curbside): verify dropoff/pickup allocation, staging queue, and overstay calculation`
5. **Task 5: BEV Curbside Staging & Safety HUD Visualizer**
   - [x] 5.1 `feat(curbside): implement BEV curbside bay map, pedestrian safety circles, and queue HUD`
   - [x] 5.2 `test(curbside): verify curbside visualizer exports valid PNG artifacts`
6. **Task 6: Package Exports, CLI Command Group & Pipeline Integration**
   - [x] 6.1 `feat(curbside): export public curbside API from package init`
   - [x] 6.2 `feat(cli): implement nearfield360 curbside command group (info, dropoff, summon, audit)`
   - [x] 6.3 `feat(cli): register curbside CLI group and update release audit expected count to 21`
   - [x] 6.4 `feat(pipeline): integrate --curbside options into surround pipeline runner`
   - [x] 6.5 `test(cli): verify curbside CLI commands, JSON payloads, and visual outputs`
   - [x] 6.6 `test(pipeline): verify pipeline curbside integration workflow`
7. **Task 7: End-to-End Documentation, Self-Review & Delivery**
   - [x] 7.1 `docs: update README with Phase 29 curbside staging capabilities and CLI usage`
   - [x] 7.2 `docs(progress): document completed Phase 29 milestone, Decision Log, and verification gates`
   - [x] 7.3 `test: verify full suite, strict typing, linting, formatting, coverage, and release audit`

---

## Phase 30: Remote Teleoperation Assistance, Video Fallback Streaming & Emergency Minimum Risk Maneuver (MRM) Execution

### 1. Objective & Expected Outcome

Deliver an end-to-end Remote Teleoperation Assistance, Latency-Adaptive Video Fallback Streaming, and Emergency Minimum Risk Maneuver (MRM) Execution subsystem for NearField360. Conforming to ISO 23374 (AVP Type 2 / Type 3) and SAE J3016 operational safety concepts, Phase 30 provides the critical remote human fallback layer when autonomous vehicles encounter edge-case blockages, perception ambiguities, or communication degradation. The system coordinates remote operator assistance requests, modes of intervention (`TELE_ASSISTANCE`, `TELE_GUIDANCE`, `DIRECT_DRIVING`), adaptive video fallback encoding/frame-rate throttling based on real-time RTT jitter and packet loss, a fail-safe heartbeat watchdog, and deterministic autonomous execution of Minimum Risk Maneuvers (controlled deceleration, emergency safe stopping in lane or pulling to shoulder, hazard beacon actuation, and failsafe brake locking).

### 2. Scope

- **Configuration (`src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `TeleopConfig` specifying `heartbeat_timeout_s`, `max_rtt_ms`, `video_target_fps`, `video_fallback_fps`, `mrm_deceleration_mps2`, `safe_stop_standstill_speed_mps`, and `auto_mrm_on_heartbeat_loss`.
- **Domain Models & Teleoperation Protocol (`src/nearfield360/teleop/models.py`)**:
  - `TeleopMode`: Enum representing `IDLE_AUTONOMOUS`, `TELE_ASSISTANCE`, `TELE_GUIDANCE`, `DIRECT_DRIVING`, and `MRM_SAFE_STOP`.
  - `MRMStage`: Enum representing `INACTIVE`, `DECELERATING`, `PULLING_TO_SHOULDER`, `STANDSTILL_LOCKED`, and `EMERGENCY_BEACON`.
  - `NetworkQuality`: Enum representing `OPTIMAL`, `DEGRADED`, `CRITICAL`, and `SEVERED`.
  - `TeleopCommand`: Operator steering angle, speed, emergency stop override, waypoint suggestions, timestamp.
  - `TeleopHeartbeat`: Vehicle ID, timestamp, sequence number, round trip time (RTT), network quality.
  - `TeleopSession`: Session ID, vehicle ID, operator ID, active mode, start timestamp, commands received count, current MRM state.
  - `TeleopReport`: Facility-wide teleoperation events, interventions count, average RTT, and MRM executions summary.
- **Bandwidth-Adaptive Video Fallback & Network Monitor (`src/nearfield360/teleop/network.py`)**:
  - `NetworkMonitor`: Tracks packet sequence numbers, RTT exponential moving average (EMA), jitter, and packet loss ratio. Classifies network quality (`OPTIMAL` < 100ms, `DEGRADED` 100-250ms, `CRITICAL` 250-500ms, `SEVERED` > 500ms or timeout).
  - Provides dynamic video throttling recommendations (target FPS, compression scale factor).
- **Minimum Risk Maneuver (MRM) Safe Stop Engine (`src/nearfield360/teleop/mrm.py`)**:
  - `MRMEngine`: Finite state machine orchestrating safe transitions:
    - Detects trigger: heartbeat timeout, network severance, critical sensor failure, or explicit operator E-stop.
    - Computes safe deceleration profile to zero velocity.
    - Engages parking brake lock, disables traction motor, activates emergency hazard beacon, and emits distress event.
- **Remote Assistance Executive & Session Coordinator (`src/nearfield360/teleop/manager.py`)**:
  - `TeleopManager`: Manages active teleoperation sessions across facility vehicles, processes incoming commands, enforces safety checks (rejects direct steering if RTT > `max_rtt_ms`), routes guidance waypoints, and evaluates session termination.
- **BEV Teleoperation Cockpit & MRM Dashboard (`src/nearfield360/teleop/viz.py`)**:
  - `render_teleop_dashboard`: Dual-panel cockpit view:
    - Left panel: BEV map with vehicle footprint, suggested remote path overlay, MRM safe stop trajectory, hazard envelope warning icons.
    - Right panel: Operator telemetry cockpit HUD with real-time RTT gauge, network quality indicator, current teleoperation mode badge, and MRM status.
- **Package Exports & CLI Command Group (`src/nearfield360/teleop/__init__.py`, `src/nearfield360/cli/teleop.py`)**:
  - Dedicated CLI command group: `nearfield360 teleop` with `info`, `session`, `fallback`, and `audit` subcommands.
  - Root CLI registration (`app.py`).
  - Update release readiness audit for 22 CLI command groups (`release.py`).
  - Four-camera pipeline integration: `nearfield360 pipeline run --teleop`.
- **Comprehensive Verification Suite**:
  - Unit and integration tests covering config, models, network monitor, MRM engine, session manager, visualization, CLI, release audit, and pipeline runner.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `TeleopConfig` defined with Pydantic validation and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Pydantic domain models for teleoperation sessions, heartbeats, network quality, commands, and MRM states | `uv run pytest tests/unit/teleop/test_teleop_models.py` |
| AC-3 | `NetworkMonitor` evaluates RTT, jitter, packet loss, and throttles streaming frame rate | `uv run pytest tests/unit/teleop/test_network.py` |
| AC-4 | `MRMEngine` executes deterministic safe stop upon heartbeat timeout or emergency trigger | `uv run pytest tests/unit/teleop/test_mrm.py` |
| AC-5 | `TeleopManager` handles remote assistance lifecycle, guidance waypoint routing, and safety bounds | `uv run pytest tests/unit/teleop/test_teleop_manager.py` |
| AC-6 | Dual-panel BEV cockpit visualizer renders remote path, MRM stop point, and HUD gauges to PNG | `uv run pytest tests/unit/teleop/test_teleop_viz.py` |
| AC-7 | Dedicated CLI command group `nearfield360 teleop` executes `info`, `session`, `fallback`, and `audit` | `uv run pytest tests/unit/test_teleop_cli.py` |
| AC-8 | Root CLI registers `teleop` command group, passing release audit with 22 groups | `uv run nearfield360 release audit` |
| AC-9 | Surround pipeline runner integrates teleoperation options and exports fallback telemetry | `uv run pytest tests/unit/test_pipeline_teleop.py` |
| AC-10 | Full test suite passes with zero failures, clean `mypy`, clean `ruff`, and successful build | `uv run pytest`, `uv run mypy`, `uv run ruff check .`, `uv build` |

### 4. Validation Plan

1. Unit tests covering config, models, network monitor, MRM engine, manager, viz, CLI, and pipeline.
2. CLI integration tests verifying `nearfield360 teleop session`, `teleop fallback`, `teleop audit` with JSON/PNG outputs.
3. Static analysis: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`.
4. Release audit: `uv run nearfield360 release audit`.
5. Full test suite: `uv run pytest -q`.

### 5. Exclusions

- Real WebRTC / SIP media server infrastructure (discrete frame packet simulation is used).
- Physical CAN-bus steer-by-wire transceiver hardware protocols.
- Regulatory cellular spectrum licensing negotiations.

### 6. Task List & Micro-Commit Plan

1. **Task 1: Roadmap & Teleoperation Config Foundation**
   - [x] 1.1 `docs: establish Phase 30 teleoperation assistance and MRM roadmap`
   - [x] 1.2 `feat(config): add TeleopConfig and update default yaml configuration`
   - [x] 1.3 `test(config): add unit tests for TeleopConfig validation and environment overrides`
2. **Task 2: Teleoperation Domain Models & Protocol Schemas**
   - [x] 2.1 `feat(teleop): implement teleoperation mode, network quality, heartbeat, and command models`
   - [x] 2.2 `feat(teleop): implement teleoperation session and facility audit report models`
   - [x] 2.3 `test(teleop): verify teleoperation domain models, serialization, and validation`
3. **Task 3: Bandwidth-Adaptive Network Monitor & Fallback Throttling**
   - [x] 3.1 `feat(teleop): implement network quality monitoring, RTT tracking, and video throttling`
   - [x] 3.2 `test(teleop): verify network quality classification and bitrate/fps degradation`
4. **Task 4: Minimum Risk Maneuver (MRM) Safe Stop Engine**
   - [x] 4.1 `feat(teleop): implement MRM state machine, deceleration profile, and brake locking`
   - [x] 4.2 `test(teleop): verify MRM execution on heartbeat timeout, network loss, and emergency stop`
5. **Task 5: Teleoperation Manager & Session Coordinator**
   - [x] 5.1 `feat(teleop): implement teleoperation session manager and guidance waypoint dispatcher`
   - [x] 5.2 `test(teleop): verify session lifecycle, direct driving latency safety rejection, and audit reporting`
6. **Task 6: BEV Teleoperation Cockpit & Telemetry HUD Visualizer**
   - [x] 6.1 `feat(teleop): implement BEV cockpit view, remote guidance path, and MRM HUD rendering`
   - [x] 6.2 `test(teleop): verify teleop visualizer exports valid PNG artifacts`
7. **Task 7: Package Exports, CLI Command Group & Pipeline Integration**
   - [x] 7.1 `feat(teleop): export public teleop API from package init`
   - [x] 7.2 `feat(cli): implement nearfield360 teleop command group (info, session, fallback, audit)`
   - [x] 7.3 `feat(cli): register teleop CLI group and update release audit expected count to 22`
   - [x] 7.4 `feat(pipeline): integrate --teleop options into surround pipeline runner`
   - [x] 7.5 `test(cli): verify teleop CLI commands, JSON payloads, and visual outputs`
   - [x] 7.6 `test(pipeline): verify pipeline teleop integration workflow`
8. **Task 8: End-to-End Documentation, Self-Review & Delivery**
   - [x] 8.1 `docs: update README with Phase 30 teleoperation capabilities and CLI usage`
   - [x] 8.2 `docs(progress): document completed Phase 30 milestone, Decision Log, and verification gates`
   - [x] 8.3 `test: verify full suite, strict typing, linting, formatting, coverage, and release audit`

---

## Phase 31: Multi-Floor Facility Topology, Spiral Ramp Kinematics, Steep Incline Pitch Dynamics & Automated Vehicle Elevator Dispatch (ISO 23374 Vertical Transit)

### 1. Objective & Expected Outcome

Deliver an end-to-end Multi-Floor Facility Topology, Spiral & Straight Ramp Kinematics, Steep Incline Pitch Dynamics, and Automated Vehicle Elevator Dispatch subsystem for NearField360. Conforming to ISO 23374 (AVP Type 2 / Type 3) multi-level facility navigation standards, Phase 31 equips automated vehicles with the capability to transit vertically between multiple garage floors (subterranean basements, ground floors, multi-tier elevated decks, and rooftops). The system models 3D multi-floor topological connectivity (`FloorGraph`, `FloorLevel`, `VerticalPortal`), calculates longitudinal gravity resistance and reduced tire adhesion on steep inclines ($F_g = mg \sin\theta$), validates chassis approach/departure/ramp-breakover clearances, arbitrates bidirectional single-lane ramp traffic tokens to prevent mid-ramp deadlocks, orchestrates automated car elevator / vehicle hoist lift sequencing with leveling safety interlocks, renders multi-floor stacked BEV floorplans and isometric ramp elevation dashboards, and exposes dedicated CLI commands with full surround perception pipeline integration.

### 2. Scope

- **Configuration (`MultiFloorConfig` in `src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `default_floor_height_m`: Default vertical distance between facility floors (e.g. 3.5 m).
  - `max_ramp_grade_pct`: Maximum safe ramp grade allowed for autonomous driving (e.g. 15.0%).
  - `min_breakover_clearance_m`: Minimum underbody chassis breakover clearance buffer (e.g. 0.05 m).
  - `ramp_speed_limit_mps`: Speed limit enforced while traversing inclined/spiral ramps (e.g. 2.5 m/s).
  - `elevator_hoist_speed_mps`: Vertical elevator ascent/descent velocity (e.g. 1.2 m/s).
  - `elevator_door_dwell_s`: Elevator door opening and closing safety duration (e.g. 5.0 s).
  - `elevator_leveling_tolerance_m`: Platform vertical leveling tolerance threshold (e.g. 0.015 m).
  - `ramp_token_timeout_s`: Single-lane ramp reservation lease timeout (e.g. 30.0 s).
- **Domain Models & Schemas (`src/nearfield360/multilevel/models.py`)**:
  - `PortalType` Enum: `STRAIGHT_RAMP`, `SPIRAL_RAMP`, `VEHICLE_ELEVATOR`.
  - `ElevatorState` Enum: `IDLE`, `CALLED`, `TRANSITING`, `DOORS_OPENING`, `LOADING`, `LEVELING`, `HOISTING`, `UNLOADING`, `HOLD`.
  - `RampDirection` Enum: `ASCENDING`, `DESCENDING`, `BIDIRECTIONAL`.
  - `RampTokenPriority` Enum: `ASCENDING_FIRST`, `DESCENDING_FIRST`, `FIFO`.
  - `FloorLevel`: `floor_id`, `name`, `elevation_m`, `bays_count`, `available_bays`, `is_rooftop`, `is_basement`.
  - `VerticalPortal`: `portal_id`, `portal_type`, `from_floor_id`, `to_floor_id`, `length_m`, `grade_pct`, `curvature_radius_m`, `is_bidirectional`, `speed_limit_mps`.
  - `VehiclePitchState`: `vehicle_id`, `pitch_angle_deg`, `grade_pct`, `elevation_m`, `gravity_force_n`, `normal_force_n`, `traction_margin`, `breakover_clearance_m`, `is_clearance_safe`.
  - `ElevatorCabin`: `elevator_id`, `current_floor_id`, `target_floor_id`, `state`, `current_elevation_m`, `max_weight_kg`, `occupied_vehicle_id`, `leveling_offset_m`.
  - `MultiFloorRoute`: `route_id`, `vehicle_id`, `origin_floor_id`, `destination_floor_id`, `portals_sequence`, `waypoints_3d`, `total_distance_m`, `estimated_transit_time_s`.
  - `MultiFloorFacilityReport`: `facility_name`, `floors_count`, `active_vehicles_per_floor`, `ramp_token_events`, `elevator_cycles_count`, `average_vertical_transit_time_s`.
- **Multi-Floor Topological Router & Graph Builder (`src/nearfield360/multilevel/graph.py`)**:
  - Directed multi-layer topological graph connecting floor waypoints and vertical portal links.
  - Multi-floor routing engine calculating lowest-cost 3D vertical routes across ramps and elevators, factoring in transit times and grade penalties.
- **Ramp Kinematics, Pitch Dynamics & Chassis Breakover Checker (`src/nearfield360/multilevel/ramp.py`)**:
  - `RampDynamicsEngine`: Straight ramp slope dynamics, gravity forces, normal force reduction, and traction coefficients.
  - Spiral ramp helical kinematics: radius $R$, yaw rate $\omega = v / R$, centripetal acceleration, and vertical climb velocity.
  - Chassis breakover angle verification based on wheelbase ($L$), ground clearance ($h$), and ramp crest angle $\Delta \theta$ to prevent underbody grounding.
- **Single-Lane Bidirectional Ramp Token Arbiter (`src/nearfield360/multilevel/arbiter.py`)**:
  - `RampTokenArbiter`: Mutual exclusion locking for single-lane ramps.
  - Directional priority arbitration (`ASCENDING_FIRST` to prevent rollback/stall) and lease timeout auto-release.
- **Automated Vehicle Elevator Dispatcher & Leveling Interlocks (`src/nearfield360/multilevel/elevator.py`)**:
  - `VehicleElevatorDispatcher`: Manages call queues, floor scheduling, door cycles, weight limits, vertical hoisting velocity profiles, and platform leveling precision verification ($\le 15$ mm) before granting vehicle ingress/egress.
- **Multi-Floor BEV & Isometric Vertical Transit Visualizer (`src/nearfield360/multilevel/viz.py`)**:
  - `render_multilevel_dashboard`: Dual-panel / multi-floor visualizer:
    - Left panel: Multi-layer stacked BEV floorplans (e.g. Level 1 and Level 2) with floor transitions, ramp entries/exits, active vehicle positions with elevation tags ($z$), and elevator shafts.
    - Right panel: Isometric vertical elevation profile showing ramp slope cross-section, vehicle pitch angle, elevator hoist shaft with real-time cabin height badge, and token status HUD.
- **Package Exports & Dedicated CLI Command Group (`src/nearfield360/multilevel/__init__.py`, `src/nearfield360/cli/floor.py`)**:
  - Subcommands: `info`, `route`, `ramp`, `elevator`, `audit`.
  - Register `floor` CLI group in `src/nearfield360/cli/app.py`.
  - Update release audit in `src/nearfield360/cli/release.py` to expect 23 command groups.
- **Pipeline Runner Integration (`src/nearfield360/cli/pipeline.py`)**:
  - Support `--floor` flag on `nearfield360 pipeline run` to integrate vertical transit and multi-floor facility metrics into perception pipeline summary.
- **Comprehensive Verification Suite**:
  - Unit tests covering configuration, domain models, graph router, ramp dynamics, arbiter, elevator dispatcher, viz, CLI, and pipeline integration.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `MultiFloorConfig` defined with Pydantic validation and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Pydantic domain models for floors, vertical portals, pitch states, elevator cabins, routes, and facility reports | `uv run pytest tests/unit/multilevel/test_multilevel_models.py` |
| AC-3 | `MultiFloorGraph` models 3D layer topology and routes optimal vertical paths across ramps and elevators | `uv run pytest tests/unit/multilevel/test_graph.py` |
| AC-4 | `RampDynamicsEngine` calculates incline pitch dynamics, gravity forces, traction requirements, and breakover clearance | `uv run pytest tests/unit/multilevel/test_ramp.py` |
| AC-5 | `RampTokenArbiter` enforces single-lane mutual exclusion, priority arbitration (ascending first), and lease timeouts | `uv run pytest tests/unit/multilevel/test_arbiter.py` |
| AC-6 | `VehicleElevatorDispatcher` coordinates call queues, door cycles, weight limits, hoist profiles, and leveling safety interlocks | `uv run pytest tests/unit/multilevel/test_elevator.py` |
| AC-7 | Dual-panel BEV visualizer renders stacked floorplans, vertical elevation cross-sections, and elevator HUD to valid PNG | `uv run pytest tests/unit/multilevel/test_multilevel_viz.py` |
| AC-8 | Dedicated CLI command group `nearfield360 floor` executes `info`, `route`, `ramp`, `elevator`, and `audit` | `uv run pytest tests/unit/test_floor_cli.py` |
| AC-9 | Root CLI registers `floor` command group, passing release audit with 23 groups | `uv run nearfield360 release audit` |
| AC-10 | Surround pipeline runner integrates `--floor` option and exports multi-floor vertical transit telemetry in report | `uv run pytest tests/unit/test_pipeline_floor.py` |
| AC-11 | Full test suite passes with zero failures, clean `mypy`, clean `ruff`, and successful build | `uv run pytest`, `uv run mypy`, `uv run ruff check .`, `uv build` |

### 4. Validation Plan

1. Unit tests covering config, models, graph router, ramp dynamics, arbiter, elevator dispatcher, viz, CLI, and pipeline.
2. CLI integration tests verifying `nearfield360 floor route`, `floor ramp`, `floor elevator`, `floor audit` with JSON/PNG outputs.
3. Static analysis: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`.
4. Release audit: `uv run nearfield360 release audit`.
5. Full test suite: `uv run pytest -q`.

### 5. Exclusions

- Hydraulic fluid pressure sensor calibration and physical hoist winch motor microcode.
- Building structural seismic damper finite element analysis.
- Public utility municipal 480V substation transformer power supply redundancy.

### 6. Task List & Micro-Commit Plan

1. **Task 1: Roadmap & Multi-Floor Configuration Foundation**
   - [x] 1.1 `docs(roadmap): establish Phase 31 multi-floor topology, ramp kinematics and elevator roadmap`
   - [x] 1.2 `feat(config): add MultiFloorConfig and update default yaml configuration`
   - [x] 1.3 `test(config): add unit tests for MultiFloorConfig validation and environment overrides`
2. **Task 2: Multi-Floor Domain Models & Protocol Schemas**
   - [x] 2.1 `feat(multilevel): implement floor levels, vertical portals, and pitch state models`
   - [x] 2.2 `feat(multilevel): implement elevator cabins, routes, and facility report models`
   - [x] 2.3 `test(multilevel): verify multi-floor domain models, serialization, and validation`
3. **Task 3: Multi-Floor Topological Router & Graph Builder**
   - [x] 3.1 `feat(multilevel): implement multi-floor directed graph and 3D portal routing`
   - [x] 3.2 `test(multilevel): verify multi-floor graph construction, shortest path search, and transit times`
4. **Task 4: Ramp Kinematics, Pitch Dynamics & Chassis Breakover Checker**
   - [x] 4.1 `feat(multilevel): implement ramp grade dynamics, spiral kinematics, and breakover clearance`
   - [x] 4.2 `test(multilevel): verify steep incline pitch physics, traction limits, and chassis scraping checks`
5. **Task 5: Single-Lane Ramp Token Arbiter & Conflict Resolution**
   - [x] 5.1 `feat(multilevel): implement ramp token arbiter with ascending priority and deadlock prevention`
   - [x] 5.2 `test(multilevel): verify ramp mutual exclusion, priority token allocation, and timeout release`
6. **Task 6: Automated Vehicle Elevator Dispatcher & Leveling Interlocks**
   - [x] 6.1 `feat(multilevel): implement vehicle elevator state machine, dispatch queue, and leveling interlocks`
   - [x] 6.2 `test(multilevel): verify elevator scheduling, hoist velocity profiling, and safety interlock gates`
7. **Task 7: Multi-Floor BEV & Vertical Transit Dashboard Visualizer**
   - [x] 7.1 `feat(multilevel): implement multi-floor BEV floorplans, elevation profile, and telemetry HUD`
   - [x] 7.2 `test(multilevel): verify multi-floor visualizer exports valid PNG artifacts`
8. **Task 8: Package Exports, CLI Command Group & Pipeline Integration**
   - [x] 8.1 `feat(multilevel): export public multilevel API from package init`
   - [x] 8.2 `feat(cli): implement nearfield360 floor command group (info, route, ramp, elevator, audit)`
   - [x] 8.3 `feat(cli): register floor CLI group and update release audit expected count to 23`
   - [x] 8.4 `feat(pipeline): integrate --floor options into surround pipeline runner`
   - [x] 8.5 `test(cli): verify floor CLI commands, JSON payloads, and visual outputs`
   - [x] 8.6 `test(pipeline): verify pipeline floor integration workflow`
9. **Task 9: End-to-End Documentation, Self-Review & Delivery**
   - [x] 9.1 `docs: update README with Phase 31 multi-floor capabilities and CLI usage`
   - [x] 9.2 `docs(progress): document completed Phase 31 milestone, Decision Log, and verification gates`
   - [x] 9.3 `test: verify full suite, strict typing, linting, formatting, coverage, and release audit`

---

## Phase 32: Emergency Vehicle Preemption (EVP), Facility Fire Evacuation, Dynamic Hazard Containment & Life Safety Dispatch (ISO 23374 / NFPA 88A)

### 1. Objective & Expected Outcome

Deliver an end-to-end Emergency Vehicle Preemption (EVP), Facility Fire Evacuation, Dynamic Hazard Containment, and Life Safety Dispatch subsystem for NearField360. Conforming to ISO 23374 (AVP Type 2 / Type 3), NFPA 88A (Standard for Parking Structures), and UL 3300 operational safety standards, Phase 32 equips autonomous parking facilities with life-safety response capabilities during facility emergencies. The system manages emergency vehicle preemption (granting immediate right-of-way and clearing corridors for arriving fire engines, ambulances, and police), dynamically geofences hazard containment perimeters (e.g., EV lithium-ion battery thermal runaway fires, gas leaks, structural blockages), enforces fire door / smoke shutter interlock clearances to prevent vehicles from becoming trapped, coordinates prioritized multi-wave evacuation routing to unobstructed egress exits, renders tactical first-responder BEV situational dashboards, and exposes dedicated CLI commands with full surround perception pipeline integration.

### 2. Scope

- **Configuration (`EmergencyConfig` in `src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `preemption_radius_m`: Spatial radius around approaching emergency vehicles where automated valet parking vehicles must yield or pull into refuge bays (e.g. 35.0 m).
  - `hazard_buffer_radius_m`: Minimum clearance buffer distance maintained around active hazard perimeters (e.g. 12.0 m).
  - `evacuation_speed_limit_mps`: Speed limit enforced during emergency evacuation transit (e.g. 4.0 m/s).
  - `fire_door_clearance_timeout_s`: Maximum allowable transit duration before descending fire curtains / rolling shutters seal a compartment (e.g. 15.0 s).
  - `stagger_interval_s`: Temporal delay between departing evacuation waves to prevent egress bottleneck gridlock (e.g. 3.0 s).
  - `emergency_heartbeat_timeout_s`: Failsafe watchdog heartbeat timeout during emergency operations (e.g. 1.0 s).
  - `thermal_runaway_temp_c`: Battery pack temperature threshold triggering automatic EV thermal runaway containment (e.g. 70.0 °C).
- **Domain Models & Life Safety Protocols (`src/nearfield360/emergency/models.py`)**:
  - `EmergencyType` Enum: `FIRE_ALARM`, `EV_THERMAL_RUNAWAY`, `GAS_LEAK`, `STRUCTURAL_HAZARD`, `EMERGENCY_VEHICLE_APPROACH`.
  - `EmergencySeverity` Enum: `ADVISORY`, `EVP_PREEMPTION`, `PARTIAL_EVACUATION`, `FULL_FACILITY_EVACUATION`.
  - `VehicleEvacuationStatus` Enum: `STATIONARY_SAFE`, `HOLD_YIELDING`, `EVACUATING`, `EVACUATED`, `TRAPPED_IN_HAZARD`.
  - `HazardZone`: `hazard_id`, `emergency_type`, `severity`, `center_x`, `center_y`, `center_z`, `radius_m`, `floor_id`, `active`, `reported_at`.
  - `FireDoorInterlock`: `door_id`, `floor_id`, `location_x`, `location_y`, `status` (`OPEN`, `CLOSING`, `LOCKED_SHUT`), `time_to_close_s`.
  - `EmergencyVehicle`: `vehicle_id`, `responder_type` (`FIRE_ENGINE`, `AMBULANCE`, `POLICE`), `x`, `y`, `z`, `yaw_rad`, `velocity_mps`, `target_x`, `target_y`, `active_siren`.
  - `EvacuationWave`: `wave_index`, `vehicle_ids`, `dispatch_time_s`, `exit_portal_id`.
  - `EvacuationRoute`: `route_id`, `vehicle_id`, `waypoints`, `exit_portal_id`, `hazard_clearance_m`, `estimated_transit_time_s`.
  - `LifeSafetyReport`: `facility_name`, `emergency_active`, `active_hazards`, `total_vehicles`, `evacuated_count`, `evacuating_count`, `yielding_count`, `trapped_count`, `evp_active`.
- **Emergency Vehicle Preemption (EVP) Arbiter (`src/nearfield360/emergency/preemption.py`)**:
  - Tracks incoming emergency vehicles, projects clearance corridors toward destination incident points.
  - Detects spatial conflicts with standard automated valet parking vehicles.
  - Issues mandatory yield holds (`HOLD_YIELDING`) and routes standard vehicles into refuge pockets to clear right-of-way.
- **Dynamic Hazard Containment & Fire Door Interlocks (`src/nearfield360/emergency/containment.py`)**:
  - Dynamic geofenced exclusion zones around hazard sources with safety buffers.
  - Threat level classification for all facility vehicles based on distance to danger boundary.
  - Fire door / smoke shutter transit validation: blocks routing through closing doors if transit time exceeds `time_to_close_s`.
- **Multi-Wave Facility Evacuation Planner (`src/nearfield360/emergency/evacuation.py`)**:
  - Computes hazard-avoiding egress paths to primary and secondary emergency exits/ramps.
  - Prioritizes evacuation waves based on proximity to hazard zones while staggering departures to avoid gate bottlenecks.
- **Life Safety BEV Tactical Map & Situational Visualizer (`src/nearfield360/emergency/viz.py`)**:
  - `render_emergency_dashboard`:
    - Left panel: BEV facility tactical map with danger halos around hazard zones, closed fire door barriers, emergency responder corridor with siren waves, and vehicle markers color-coded by evacuation status.
    - Right panel: Tactical Life Safety HUD showing active incident severity, responder ETA, evacuation progress progress-bars, trapped vehicle alert indicators, and battery temperature monitors.
- **Package Exports & Dedicated CLI Command Group (`src/nearfield360/emergency/__init__.py`, `src/nearfield360/cli/emergency.py`)**:
  - Subcommands: `info`, `preempt`, `evacuate`, `hazard`, `audit`.
  - Register `emergency` CLI group in `src/nearfield360/cli/app.py`.
  - Update release audit in `src/nearfield360/cli/release.py` to expect 24 command groups.
- **Pipeline Runner Integration (`src/nearfield360/cli/pipeline.py`)**:
  - Support `--emergency` flag on `nearfield360 pipeline run` to integrate life safety telemetry into perception pipeline summary.
- **Comprehensive Verification Suite**:
  - Unit tests covering configuration, domain models, preemption arbiter, hazard containment, evacuation planner, visualizer, CLI, and pipeline integration.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `EmergencyConfig` defined with Pydantic validation and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Pydantic domain models for hazard zones, fire doors, emergency vehicles, evacuation routes, and life safety reports | `uv run pytest tests/unit/emergency/test_emergency_models.py` |
| AC-3 | `EmergencyPreemptionArbiter` detects emergency responder corridors and issues preemptive yield holds to standard vehicles | `uv run pytest tests/unit/emergency/test_preemption.py` |
| AC-4 | `HazardContainmentEngine` maintains dynamic exclusion perimeters and enforces fire door / shutter transit interlocks | `uv run pytest tests/unit/emergency/test_containment.py` |
| AC-5 | `FacilityEvacuationPlanner` computes hazard-free egress routes and schedules prioritized multi-wave departures | `uv run pytest tests/unit/emergency/test_evacuation.py` |
| AC-6 | Tactical BEV dashboard visualizer renders hazard halos, emergency responder paths, fire doors, and life safety HUD to valid PNG | `uv run pytest tests/unit/emergency/test_emergency_viz.py` |
| AC-7 | Dedicated CLI command group `nearfield360 emergency` executes `info`, `preempt`, `evacuate`, `hazard`, and `audit` | `uv run pytest tests/unit/test_emergency_cli.py` |
| AC-8 | Root CLI registers `emergency` command group, passing release audit with 24 groups | `uv run nearfield360 release audit` |
| AC-9 | Surround pipeline runner integrates `--emergency` option and exports life safety telemetry in report | `uv run pytest tests/unit/test_pipeline_emergency.py` |
| AC-10 | Full test suite passes with zero failures, clean `mypy`, clean `ruff`, and successful build | `uv run pytest`, `uv run mypy`, `uv run ruff check .`, `uv build` |

### 4. Validation Plan

1. Unit tests covering config, models, preemption arbiter, hazard containment, evacuation planner, viz, CLI, and pipeline.
2. CLI integration tests verifying `nearfield360 emergency preempt`, `emergency evacuate`, `emergency hazard`, `emergency audit` with JSON/PNG outputs.
3. Static analysis: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`.
4. Release audit: `uv run nearfield360 release audit`.
5. Full test suite: `uv run pytest -q`.

### 5. Exclusions

- Direct municipal 911 Computer Aided Dispatch (CAD) radio frequency telematics integration.
- Hardware actuator relay switching for building deluge sprinkler pumps.
- Structural seismic earthquake collapse modeling.

### 6. Task List & Micro-Commit Plan

1. **Task 1: Roadmap & Emergency Configuration Foundation**
   - [x] 1.1 `docs(roadmap): establish Phase 32 emergency preemption, evacuation and life safety roadmap`
   - [x] 1.2 `feat(config): add EmergencyConfig and update default yaml configuration`
   - [x] 1.3 `test(config): add unit tests for EmergencyConfig validation and environment overrides`
2. **Task 2: Life Safety Domain Models & Protocol Schemas**
   - [x] 2.1 `feat(emergency): implement emergency type, severity, status, and hazard zone models`
   - [x] 2.2 `feat(emergency): implement fire doors, emergency vehicles, evacuation routes, and life safety report models`
   - [x] 2.3 `test(emergency): verify life safety domain models, serialization, and validation`
3. **Task 3: Emergency Vehicle Preemption (EVP) Arbiter**
   - [x] 3.1 `feat(emergency): implement emergency responder tracking and preemptive corridor clearance`
   - [x] 3.2 `test(emergency): verify preemption corridor detection, yield holds, and right-of-way clearance`
4. **Task 4: Dynamic Hazard Containment & Fire Door Interlocks**
   - [x] 4.1 `feat(emergency): implement hazard perimeter geofencing, threat classification, and fire door clearance interlocks`
   - [x] 4.2 `test(emergency): verify hazard exclusion buffer enforcement, EV thermal runaway handling, and fire door gate timeout`
5. **Task 5: Multi-Wave Facility Evacuation Planner**
   - [x] 5.1 `feat(emergency): implement hazard-avoiding evacuation routing and prioritized wave scheduling`
   - [x] 5.2 `test(emergency): verify evacuation route clearance, egress wave staggering, and bottleneck avoidance`
6. **Task 6: Life Safety BEV Tactical Map & Situational Visualizer**
   - [x] 6.1 `feat(emergency): implement BEV hazard zones, responder trajectory, fire doors, and life safety HUD rendering`
   - [x] 6.2 `test(emergency): verify emergency visualizer exports valid PNG artifacts`
7. **Task 7: Package Exports, CLI Command Group & Pipeline Integration**
   - [x] 7.1 `feat(emergency): export public emergency API from package init`
   - [x] 7.2 `feat(cli): implement nearfield360 emergency command group (info, preempt, evacuate, hazard, audit)`
   - [x] 7.3 `feat(cli): register emergency CLI group and update release audit expected count to 24`
   - [x] 7.4 `feat(pipeline): integrate --emergency options into surround pipeline runner`
   - [x] 7.5 `test(cli): verify emergency CLI commands, JSON payloads, and visual outputs`
   - [x] 7.6 `test(pipeline): verify pipeline emergency integration workflow`
8. **Task 8: End-to-End Documentation, Self-Review & Delivery**
   - [x] 8.1 `docs: update README with Phase 32 emergency preemption capabilities and CLI usage`
   - [x] 8.2 `docs(progress): document completed Phase 32 milestone, Decision Log, and verification gates`
   - [x] 8.3 `test: verify full suite, strict typing, linting, formatting, coverage, and release audit`

---

## Phase 33: Facility Access Control, Barrier Gate Interlocks, License Plate Recognition (ALPR) & Vehicle Clearance Enveloping (ISO 23374 Gateway Operations)

### 1. Objective & Expected Outcome

Deliver an end-to-end Automated Facility Access Control, Barrier Gate Interlock, Automated License Plate Recognition (ALPR), and Vehicle Clearance Enveloping subsystem for NearField360, conforming to ISO 23374 (AVP Type 1 / Type 2 / Type 3 Gateway Interface and Physical Access Architecture). Phase 33 equips autonomous parking facilities with automated perimeter security and gateway transit management. The system authenticates approaching vehicles via optical ALPR plate recognition and encrypted digital keys (UWB/RFID tokens), evaluates 3D vehicle clearance envelopes (height, width, ground clearance, and approach angles) against structural portal limits to prevent structural collisions, orchestrates barrier arm kinematics ($0^\circ \to 90^\circ$ trapezoidal angular trajectory) with inductive safety loops (approach, presence, safety reversal, and departure), enforces anti-tailgating interlocks to halt unauthorized ingress, provides tactical BEV access gateway dashboards with real-time HUD telemetry, exposes a dedicated `nearfield360 gate` CLI command group, and integrates access control telemetry directly into the surround camera perception pipeline.

### 2. Scope

- **Configuration (`GateConfig` in `src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `portal_clearance_height_m`: Maximum vertical gateway portal clearance (e.g. 2.10 m).
  - `portal_clearance_width_m`: Maximum horizontal gateway portal clearance (e.g. 2.60 m).
  - `ground_clearance_min_m`: Minimum underbody clearance required to clear speed humps and ramps (e.g. 0.12 m).
  - `barrier_arm_length_m`: Physical length of the barrier gate boom arm (e.g. 3.0 m).
  - `barrier_opening_time_s`: Duration for barrier arm to actuate from $0^\circ$ to $90^\circ$ (e.g. 1.8 s).
  - `barrier_holding_time_s`: Duration barrier arm remains raised before starting closure (e.g. 5.0 s).
  - `barrier_closing_time_s`: Duration for barrier arm to lower from $90^\circ$ to $0^\circ$ (e.g. 2.2 s).
  - `alpr_confidence_threshold`: Minimum optical character recognition confidence score for automated plate granting (e.g. 0.85).
  - `anti_tailgating_timeout_s`: Window after departure loop clearance before secondary vehicle can claim passage (e.g. 2.0 s).
  - `safety_loop_debounce_ms`: Inductive loop sensor debounce filter duration (e.g. 50.0 ms).
  - `uwb_rssi_threshold_dbm`: Minimum signal strength for UWB digital key ranging validation (e.g. -75.0 dBm).
- **Domain Models & Access Protocols (`src/nearfield360/gate/models.py`)**:
  - `GateDirection` Enum: `ENTRY`, `EXIT`, `BIDIRECTIONAL`.
  - `BarrierArmState` Enum: `LOWERED_CLOSED`, `OPENING`, `RAISED_OPEN`, `CLOSING`, `SAFETY_REVERSING`, `FAULT_LOCKED`.
  - `CredentialType` Enum: `ALPR_PLATE`, `UWB_DIGITAL_KEY`, `RFID_BADGE`, `QR_BARCODE`, `V2X_DIRECT_AUTH`.
  - `AccessDecisionStatus` Enum: `GRANTED`, `REJECTED_UNKNOWN_CREDENTIAL`, `REJECTED_OVER_HEIGHT`, `REJECTED_OVER_WIDTH`, `REJECTED_LOW_GROUND_CLEARANCE`, `REJECTED_EXPIRED_RESERVATION`, `TAILGATING_LOCKOUT`.
  - `InductiveLoopId` Enum: `LOOP_A_APPROACH`, `LOOP_B_PRESENCE`, `LOOP_C_SAFETY`, `LOOP_D_DEPARTURE`.
  - `VehicleDimensionEnvelope`: `length_m`, `width_m`, `height_m`, `ground_clearance_m`, `front_overhang_m`, `rear_overhang_m`.
  - `VehicleCredential`: `credential_id`, `credential_type`, `plate_number`, `token_hash`, `valid_from`, `valid_until`, `tenant_id`, `vip_status`.
  - `GateAccessRequest`: `request_id`, `gate_id`, `timestamp`, `vehicle_id`, `detected_plate`, `plate_confidence`, `credential`, `envelope`, `approach_speed_mps`.
  - `GateAccessDecision`: `decision_id`, `request_id`, `status`, `granted`, `message`, `authorized_at`, `headroom_margin_m`, `width_margin_m`, `issued_pass_id`.
  - `BarrierKinematicsState`: `barrier_angle_deg`, `angular_velocity_deg_s`, `state`, `safety_interlock_active`, `obstruction_detected`.
  - `GateTransitEvent`: `event_id`, `gate_id`, `vehicle_id`, `decision`, `duration_s`, `tailgating_detected`, `timestamp`.
  - `GateAuditReport`: `gate_id`, `total_transits`, `granted_count`, `rejected_count`, `tailgating_incidents`, `clearance_violations`, `average_transit_duration_s`.
- **Access Credential Validator & ALPR Optical Matcher (`src/nearfield360/gate/validator.py`)**:
  - Validates optical ALPR plate character strings against reservation registry with normalized distance scoring and confidence cutoff.
  - Verifies digital cryptographic tokens (UWB / RFID), checking validity windows and tenant permissions.
- **Dimensional Clearance & Envelope Profiler (`src/nearfield360/gate/envelope.py`)**:
  - Evaluates vehicle 3D bounding envelope against physical portal limits.
  - Computes exact safety margins (`headroom_margin_m`, `width_margin_m`) and rejects out-of-spec vehicles (e.g. over-height roof boxes or low ground clearance).
- **Inductive Loop & Anti-Tailgating Barrier Interlock Controller (`src/nearfield360/gate/controller.py`)**:
  - Sequentially manages four-loop sensor state transitions: Approach (Loop A), Presence/Scan (Loop B), Safety Reversal (Loop C), Departure (Loop D).
  - Trapping and safety reversal: If Loop C is obstructed during barrier descent, immediately interrupts and executes `SAFETY_REVERSING` to $90^\circ$.
  - Enforces anti-tailgating interlocks if a trailing vehicle enters Loop B/C without prior authorization, triggering alarm lockout.
  - Aggregates operational transit events and exports `GateAuditReport`.
- **Gateway BEV Tactical Map & Visualizer (`src/nearfield360/gate/viz.py`)**:
  - Dual-panel layout:
    - Left panel: BEV gateway map showing portal structural posts, lane boundaries, inductive loop pads color-coded by activation state, barrier boom arm rendered at instantaneous angle $\theta$, ALPR scanner cone, and vehicle bounding box with clearance callouts.
    - Right panel: Access Gateway HUD showing gate ID, barrier state (`RAISED_OPEN`, etc.), angle gauge, access authorization badge, dimensional headroom and width margin indicators, safety loop sensors, and anti-tailgating status.
- **Package Exports & Dedicated CLI Command Group (`src/nearfield360/gate/__init__.py`, `src/nearfield360/cli/gate.py`)**:
  - Subcommands: `info`, `verify`, `transit`, `render`, `audit`.
  - Register `gate` CLI group in `src/nearfield360/cli/app.py`.
  - Update release audit in `src/nearfield360/cli/release.py` to expect 25 command groups.
- **Pipeline Runner Integration (`src/nearfield360/cli/pipeline.py`)**:
  - Support `--gate` option on `nearfield360 pipeline run` to integrate access control and barrier transit telemetry into perception pipeline summary.
- **Comprehensive Verification Suite**:
  - Unit tests covering configuration, domain models, credential validator, envelope profiler, controller, visualizer, CLI, and pipeline integration.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `GateConfig` defined with Pydantic validation and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Pydantic domain models for barrier states, credentials, vehicle envelopes, loop states, access requests/decisions, and audit reports | `uv run pytest tests/unit/gate/test_gate_models.py` |
| AC-3 | `AccessCredentialValidator` matches ALPR plates, verifies tokens, and enforces reservation time windows | `uv run pytest tests/unit/gate/test_validator.py` |
| AC-4 | `VehicleEnvelopeProfiler` evaluates 3D dimensions against portal limits, computing safety margins and rejecting out-of-spec vehicles | `uv run pytest tests/unit/gate/test_envelope.py` |
| AC-5 | `BarrierInterlockController` manages inductive loop sequencing, barrier arm kinematics ($0^\circ \to 90^\circ$), safety reversals, and anti-tailgating interlocks | `uv run pytest tests/unit/gate/test_controller.py` |
| AC-6 | Tactical BEV gateway visualizer renders portal structure, loop sensor pads, barrier arm angle, clearance profiles, and status HUD to valid PNG | `uv run pytest tests/unit/gate/test_gate_viz.py` |
| AC-7 | Dedicated CLI command group `nearfield360 gate` executes `info`, `verify`, `transit`, `render`, and `audit` | `uv run pytest tests/unit/test_gate_cli.py` |
| AC-8 | Root CLI registers `gate` command group, passing release audit with 25 groups | `uv run nearfield360 release audit` |
| AC-9 | Surround pipeline runner integrates `--gate` option and exports access control telemetry in report | `uv run pytest tests/unit/test_pipeline_gate.py` |
| AC-10 | All local CI-parity checks and remote CI workflow runs pass 100% | `uv run pytest`, `uv run mypy`, `uv run ruff check .`, `uv build` |

### 4. Validation Plan

1. Unit tests covering config, models, validator, envelope profiler, controller, viz, CLI, and pipeline.
2. CLI integration tests verifying `nearfield360 gate verify`, `gate transit`, `gate render`, `gate audit` with JSON/PNG outputs.
3. Static analysis: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`.
4. Release audit: `uv run nearfield360 release audit`.
5. Full test suite: `uv run pytest -q`.

### 5. Exclusions

- Direct physical relay RS-485/Wiegand wire protocol hardware interfacing.
- High-voltage barrier motor inverter thermal runaway and phase-angle PWM drive control.
- Toll tag microwave DSRC transponder RF frequency synthesis.

### 6. Task List & Micro-Commit Plan

1. **Task 1: Roadmap & Gateway Configuration Foundation**
   - [x] 1.1 `docs(roadmap): establish Phase 33 facility access control and barrier gate roadmap`
   - [x] 1.2 `feat(config): add GateConfig and update default yaml configuration`
   - [x] 1.3 `test(config): add unit tests for GateConfig validation and environment overrides`
   - [x] 1.4 `docs(progress): mark Task 1 configuration foundation completed`
2. **Task 2: Access Control Domain Models & Gateway Schemas**
   - [x] 2.1 `feat(gate): implement gate directions, barrier states, credential types, and envelope models`
   - [x] 2.2 `feat(gate): implement inductive loop state, access request, decision, and transit event models`
   - [x] 2.3 `test(gate): verify gateway domain models, serialization, and validation constraints`
   - [x] 2.4 `docs(progress): mark Task 2 domain models completed`
3. **Task 3: Access Credential Validator & ALPR Optical Matcher**
   - [x] 3.1 `feat(gate): implement license plate string matching and credential token validation`
   - [x] 3.2 `test(gate): verify ALPR confidence filtering, reservation matching, and credential expiry`
   - [x] 3.3 `docs(progress): mark Task 3 credential validator completed`
4. **Task 4: Dimensional Clearance & Envelope Profiler**
   - [x] 4.1 `feat(gate): implement vehicle clearance envelope profiling and physical margin computation`
   - [x] 4.2 `test(gate): verify over-height, over-width, and ground clearance violation detection`
   - [x] 4.3 `docs(progress): mark Task 4 envelope profiler completed`
5. **Task 5: Inductive Loop & Anti-Tailgating Barrier Interlock Controller**
   - [x] 5.1 `feat(gate): implement inductive loop state sequencing and barrier arm kinematics`
   - [x] 5.2 `feat(gate): implement anti-tailgating interlocks, safety reversal, and transit audit aggregation`
   - [x] 5.3 `test(gate): verify loop transitions, barrier timing, anti-tailgating lockout, and safety reversals`
   - [x] 5.4 `docs(progress): mark Task 5 barrier controller completed`
6. **Task 6: Gateway Tactical BEV Map & Visualizer**
   - [x] 6.1 `feat(gate): implement BEV access portal, inductive loop pads, barrier arm angle, and HUD rendering`
   - [x] 6.2 `test(gate): verify gateway visualizer exports valid PNG artifacts`
   - [x] 6.3 `docs(progress): mark Task 6 gateway visualizer completed`
7. **Task 7: Package Exports, CLI Command Group & Pipeline Integration**
   - [x] 7.1 `feat(gate): export public gate API from package init`
   - [x] 7.2 `feat(cli): implement nearfield360 gate command group (info, verify, transit, render, audit)`
   - [x] 7.3 `feat(cli): register gate CLI group and update release audit expected count to 25`
   - [x] 7.4 `feat(pipeline): integrate --gate options into surround pipeline runner`
   - [x] 7.5 `test(cli): verify gate CLI commands, JSON payloads, and visual outputs`
   - [x] 7.6 `test(pipeline): verify pipeline gate integration workflow`
   - [x] 7.7 `docs(progress): mark Task 7 package exports and CLI integration completed`
8. **Task 8: End-to-End Documentation, Self-Review & Delivery**
   - [x] 8.1 `docs: update README with Phase 33 facility access and barrier gate usage examples`
   - [x] 8.2 `docs(progress): document completed Phase 33 milestone, Decision Log, and verification gates`
   - [x] 8.3 `test: verify full suite, strict typing, linting, formatting, coverage, and release audit`
   - [x] 8.4 `docs(roadmap): mark Phase 33 fully completed and all acceptance criteria met`

---

## Phase 34: Infrastructure Cooperative Perception, ETSI Collective Perception Service (CPM) & Blind-Spot Occlusion Fusion (ISO 23374 Type 2/3)

### 1. Objective & Expected Outcome

Deliver an end-to-end Infrastructure Cooperative Perception and Blind-Spot Occlusion Fusion subsystem for NearField360, conforming to ISO 23374 (AVP Type 2 / Type 3 Infrastructure-to-Vehicle / I2V Cooperative Perception) and ETSI TR 103 562 / SAE J3224 Collective Perception Message (CPM) standards. The system enables stationary roadside perception units (RPUs) — including ceiling-mounted LiDAR, overhead wide-angle cameras, and corner radar beacons — to continuously monitor facility blind spots (e.g. 90-degree aisle junctions, ramp crests, structural pillars) and broadcast standardized CPM telemetry. The vehicle fuses incoming infrastructure detections with its onboard 4-camera nearfield surround-view tracks via spatiotemporal coordinate transformation, latency compensation, and track-to-track covariance intersection. The engine calculates an occlusion horizon and generates preemptive blind-spot collision warnings and yield holds for concealed hazards before they emerge into direct onboard line-of-sight.

### 2. Scope

- **Configuration (`CoopConfig` in `src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `max_latency_compensation_s`: Maximum wireless age of CPM object eligible for kinematic extrapolation (e.g. 0.5 s).
  - `association_gate_mahalanobis`: Mahalanobis distance gating threshold for track-to-track association (e.g. 3.0).
  - `min_cpm_confidence`: Minimum infrastructure detection confidence score required for fusion (e.g. 0.60).
  - `blind_spot_warning_ttc_s`: Time-to-collision warning horizon threshold for blind-spot hazards (e.g. 2.5 s).
  - `occlusion_grid_resolution_m`: Spatial grid resolution for line-of-sight raycasting (e.g. 0.25 m).
  - `rpu_broadcast_frequency_hz`: Roadside perception unit transmission frequency (e.g. 10.0 Hz).
  - `track_covariance_inflation_factor`: Inflation factor applied during covariance intersection to account for unmodeled cross-correlation (e.g. 1.25).
- **Domain Models & CPM Protocols (`src/nearfield360/coop/models.py`)**:
  - `RPUSensorType` Enum: `LIDAR`, `FISHEYE_CAMERA`, `RADAR`, `FUSED_STATION`.
  - `CPMStationType` Enum: `INFRASTRUCTURE_RPU`, `VEHICLE_ONBOARD`, `SPECIAL_EQUIPMENT`.
  - `CoopTrackSource` Enum: `ONBOARD_ONLY`, `INFRASTRUCTURE_ONLY`, `FUSED_COOPERATIVE`.
  - `BlindSpotRiskLevel` Enum: `SAFE`, `ADVISORY`, `WARNING`, `CRITICAL_BRAKE`.
  - `RPUSensorState`: `station_id`, `sensor_type`, `position_m` $(x, y, z)$, `orientation_deg` $(\text{yaw}, \text{pitch}, \text{roll})$, `range_max_m`, `fov_azimuth_deg`, `is_operational`.
  - `CPMPerceivedObject`: `object_id`, `station_id`, `timestamp`, `category`, `position` $(x, y, z)$, `velocity` $(\dot{x}, \dot{y})$, `dimensions` $(l, w, h)$, `position_covariance`, `confidence`, `occluded`.
  - `CollectivePerceptionMessage`: `station_id`, `station_type`, `sequence_number`, `timestamp`, `reference_position`, `perceived_objects`.
  - `CooperativeTrack`: `track_id`, `source`, `position` $(x, y)$, `velocity` $(\dot{x}, \dot{y})$, `covariance_2x2`, `category`, `confidence`, `age_s`, `onboard_track_id`, `rpu_station_id`, `rpu_object_id`.
  - `BlindSpotWarning`: `target_vehicle_id`, `hazard_object_id`, `conflict_point` $(x, y)$, `ttc_s`, `risk_level`, `recommended_action`, `occlusion_source`.
  - `CoopTelemetryReport`: `active_rpus`, `cpm_message_count`, `onboard_track_count`, `fused_track_count`, `blind_spot_hazard_count`, `warnings`, `mean_fusion_latency_ms`.
- **Roadside Perception Unit (RPU) & CPM Dispatcher (`src/nearfield360/coop/rpu.py`)**:
  - Manages roadside perception stations with geometric FOV cones, visibility filtering, and compliant CPM payload encoding.
- **Spatiotemporal Alignment & Wireless Latency Extrapolation (`src/nearfield360/coop/alignment.py`)**:
  - Transforms RPU local coordinates into facility global coordinates and vehicle body frame using SE(2)/SE(3) rigid transformations.
  - Applies constant-velocity kinematic extrapolation to compensate for wireless transmission delays.
- **Track-to-Track Cooperative Fusion Engine (`src/nearfield360/coop/fusion.py`)**:
  - Gated Mahalanobis distance metric and Hungarian/greedy association between onboard fisheye tracks and received CPM objects.
  - Covariance Intersection (CI) state update fusing independent onboard and infrastructure estimates with provable bounds.
  - Maintains track lifecycle (initiation, confirmation, prediction, deletion).
- **Blind-Spot Occlusion Profiler & Preemptive Conflict Assessor (`src/nearfield360/coop/blind_spot.py`)**:
  - Raycasts onboard sensor FOV against structural pillars to construct line-of-sight visibility polygons and identify occluded shadow regions.
  - Assesses whether infrastructure-detected hazards reside in blind zones and computes TTC along projected vehicle trajectory.
- **Tactical Cooperative BEV Visualizer (`src/nearfield360/coop/viz.py`)**:
  - Dual-panel layout:
    - Left panel: Facility BEV map showing aisles, structural pillars, vehicle position, onboard 360-degree fisheye coverage polygon, RPU stations with sensor FOV cones, occluded blind shadow zones highlighted in translucent amber, onboard tracks (blue), infrastructure CPM detections (magenta), and fused cooperative tracks (bright green) with velocity vectors and uncertainty ellipses.
    - Right panel: Cooperative Perception HUD showing active RPU stations, CPM throughput and latency, track association matrix, blind-spot hazard alerts with TTC countdown gauges, and cooperative risk status badge.
- **Package Exports, CLI Command Group & Surround Pipeline Integration (`src/nearfield360/coop/__init__.py`, `src/nearfield360/cli/coop.py`, `src/nearfield360/cli/pipeline.py`)**:
  - Public symbols exported from `src/nearfield360/coop/__init__.py`.
  - Dedicated CLI group: `nearfield360 coop` with subcommands: `info`, `rpu`, `fuse`, `render`, `audit`.
  - Register `coop` CLI command group in `src/nearfield360/cli/app.py`.
  - Update release audit in `src/nearfield360/cli/release.py` to expect 26 command groups.
  - Pipeline runner integration: `nearfield360 pipeline run --coop` / `--no-coop`.
- **Comprehensive Verification Suite**:
  - Unit tests covering configuration, domain models, RPU dispatcher, alignment/extrapolation, cooperative fusion, blind-spot warning, visualizer, CLI commands, and pipeline integration.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `CoopConfig` defined with Pydantic validation and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Pydantic domain models for RPU states, CPM perceived objects, CPM messages, cooperative tracks, and blind spot warnings | `uv run pytest tests/unit/coop/test_coop_models.py` |
| AC-3 | `RPUSensorManager` manages roadside perception stations, visibility geometry, and generates compliant CPM messages | `uv run pytest tests/unit/coop/test_rpu.py` |
| AC-4 | `SpatiotemporalAligner` executes coordinate transforms and latency compensation extrapolation | `uv run pytest tests/unit/coop/test_alignment.py` |
| AC-5 | `CooperativeTrackFusion` performs Mahalanobis gated association and Covariance Intersection track fusion | `uv run pytest tests/unit/coop/test_fusion.py` |
| AC-6 | `BlindSpotAssessor` computes line-of-sight occlusion polygons, detects hidden hazards, and generates preemptive collision warnings | `uv run pytest tests/unit/coop/test_blind_spot.py` |
| AC-7 | Tactical BEV cooperative visualizer renders facility layout, onboard FOV, RPU cones, blind zones, fused tracks, and HUD to valid PNG | `uv run pytest tests/unit/coop/test_coop_viz.py` |
| AC-8 | Dedicated CLI command group `nearfield360 coop` executes `info`, `rpu`, `fuse`, `render`, and `audit` | `uv run pytest tests/unit/test_coop_cli.py` |
| AC-9 | Root CLI registers `coop` command group, passing release audit with 26 groups | `uv run nearfield360 release audit` |
| AC-10 | Surround pipeline runner integrates `--coop` option and exports cooperative perception telemetry in report | `uv run pytest tests/unit/test_pipeline_coop.py` |
| AC-11 | All local CI-parity checks and remote CI workflow runs pass 100% | `uv run pytest`, `uv run mypy`, `uv run ruff check .`, `uv build` |

### 4. Validation Plan

1. Unit tests covering config, models, RPU manager, alignment/extrapolation, fusion, blind-spot assessor, viz, CLI, and pipeline.
2. CLI integration tests verifying `nearfield360 coop info`, `coop rpu`, `coop fuse`, `coop render`, `coop audit` with JSON/PNG outputs.
3. Static analysis: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`.
4. Release audit: `uv run nearfield360 release audit`.
5. Full test suite: `uv run pytest -q`.

### 5. Exclusions

- Direct physical IEEE 802.11p / C-V2X PC5 direct sidelink baseband radio physical layer decoding.
- Multi-building fiber optic distribution network PTP IEEE 1588 nanosecond clock synchronization.
- Overhead LiDAR point cloud raw voxel segmentation deep learning training loops.

### 6. Task List & Micro-Commit Plan

1. **Task 1: Roadmap & Cooperative Perception Configuration Foundation**
   - [x] 1.1 `docs(roadmap): establish Phase 34 cooperative perception and infrastructure CPM roadmap`
   - [x] 1.2 `feat(config): add CoopConfig and update default yaml configuration`
   - [x] 1.3 `test(config): add unit tests for CoopConfig validation and environment overrides`
   - [x] 1.4 `docs(progress): mark Task 1 configuration foundation completed`
2. **Task 2: Cooperative Perception Domain Models & CPM Protocols**
   - [x] 2.1 `feat(coop): implement RPU sensor types, station types, and risk level enums`
   - [x] 2.2 `feat(coop): implement RPU state, CPM object, CPM message, and cooperative track models`
   - [x] 2.3 `feat(coop): implement blind spot warning and cooperative telemetry report models`
   - [x] 2.4 `test(coop): verify cooperative domain models, validation, and JSON serialization`
   - [x] 2.5 `docs(progress): mark Task 2 domain models completed`
3. **Task 3: Roadside Perception Unit (RPU) Manager & CPM Dispatcher**
   - [x] 3.1 `feat(coop): implement RPU sensor station management and FOV coverage geometry`
   - [x] 3.2 `feat(coop): implement CPM message generation and station payload dispatch`
   - [x] 3.3 `test(coop): verify RPU registration, FOV filtering, and CPM dispatch`
   - [x] 3.4 `docs(progress): mark Task 3 RPU manager completed`
4. **Task 4: Spatiotemporal Alignment & Wireless Latency Extrapolation**
   - [x] 4.1 `feat(coop): implement coordinate frame transformations between RPU, facility, and vehicle`
   - [x] 4.2 `feat(coop): implement kinematic extrapolation and latency compensation for CPM objects`
   - [x] 4.3 `test(coop): verify coordinate transformation accuracy and kinematic time-extrapolation`
   - [x] 4.4 `docs(progress): mark Task 4 alignment and extrapolation completed`
5. **Task 5: Track-to-Track Cooperative Fusion Engine**
   - [x] 5.1 `feat(coop): implement Mahalanobis distance association and gated track matching`
   - [x] 5.2 `feat(coop): implement Covariance Intersection (CI) track state and covariance update`
   - [x] 5.3 `feat(coop): implement cooperative track manager with track lifecycle management`
   - [x] 5.4 `test(coop): verify track association, Covariance Intersection fusion, and lifecycle`
   - [x] 5.5 `docs(progress): mark Task 5 cooperative fusion completed`
6. **Task 6: Blind-Spot Occlusion Profiler & Preemptive Conflict Assessor**
   - [x] 6.1 `feat(coop): implement line-of-sight raycasting and pillar occlusion shadow computation`
   - [x] 6.2 `feat(coop): implement blind-spot hazard detection and TTC warning generation`
   - [x] 6.3 `test(coop): verify occlusion polygon calculation, blind-spot hazard detection, and TTC warnings`
   - [x] 6.4 `docs(progress): mark Task 6 blind-spot assessor completed`
7. **Task 7: Tactical BEV Cooperative Map & Visualizer**
   - [x] 7.1 `feat(coop): implement dual-panel BEV layout with onboard FOV, RPU cones, and blind shadows`
   - [x] 7.2 `feat(coop): implement cooperative perception HUD with latency, tracks, and TTC risk gauges`
   - [x] 7.3 `test(coop): verify cooperative perception visualizer exports valid PNG artifacts`
   - [x] 7.4 `docs(progress): mark Task 7 cooperative visualizer completed`
8. **Task 8: Package Exports, CLI Command Group & Pipeline Integration**
   - [x] 8.1 `feat(coop): export public cooperative perception API from package init`
   - [x] 8.2 `feat(cli): implement nearfield360 coop command group (info, rpu, fuse, render, audit)`
   - [x] 8.3 `feat(cli): register coop CLI group and update release audit expected count to 26`
   - [x] 8.4 `feat(pipeline): integrate --coop options into surround pipeline runner`
   - [x] 8.5 `test(cli): verify coop CLI commands, JSON payloads, and visual outputs`
   - [x] 8.6 `test(pipeline): verify pipeline coop integration workflow`
   - [x] 8.7 `docs(progress): mark Task 8 package exports and CLI integration completed`
9. **Task 9: End-to-End Documentation, Self-Review & Delivery**
   - [x] 9.1 `docs: update README with Phase 34 cooperative perception usage examples`
   - [x] 9.2 `docs(progress): document completed Phase 34 milestone, Decision Log, and verification gates`
   - [x] 9.3 `test: verify full suite, strict typing, linting, formatting, coverage, and release audit`
   - [x] 9.4 `docs(roadmap): mark Phase 34 fully completed and all acceptance criteria met`

---

## Phase 35: Vehicle-to-Grid (V2G) Bi-Directional Power Flow, Peak-Shaving Arbitrage & Automated Inverter Telemetry (ISO 15118-20 / OCPP 2.0.1)

### 1. Objective & Expected Outcome

Deliver an end-to-end Vehicle-to-Grid (V2G) Bi-Directional Energy Transfer, Dynamic Peak-Shaving Arbitrage, and Smart Inverter Microgrid Telemetry subsystem for NearField360, conforming to ISO 15118-20 (Bi-directional Power Transfer / BPT) and OCPP 2.0.1 (SmartCharging Profiles). In automated valet parking facilities hosting large fleets of plugged-in electric vehicles, this system aggregates vehicle battery capacities into a virtual energy storage system (VESS/BESS). The engine models dynamic time-of-use (ToU) electricity tariffs, grid stress events, facility transformer peak thresholds, battery degradation cycle costs, and strict driver departure state-of-charge (SoC) reserves. During peak grid tariff hours or facility demand spikes, vehicles discharge power back into the facility microgrid (peak shaving) or earn export feed-in credits. During surplus generation or off-peak periods, vehicles charge rapidly. In an emergency grid outage, the facility operates in an islanded microgrid mode powered by fleet batteries.

### 2. Scope

- **Configuration (`V2GConfig` in `src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `facility_transformer_limit_kw`: Maximum facility transformer import power (e.g. 500.0 kW).
  - `peak_shaving_target_kw`: Peak demand threshold above which discharging is triggered (e.g. 350.0 kW).
  - `min_departure_reserve_soc`: Minimum battery state of charge guaranteed to customer at pickup (e.g. 0.60).
  - `max_discharge_power_kw`: Maximum bi-directional discharge rate per AC/DC vehicle port (e.g. 22.0 kW).
  - `max_charge_power_kw`: Maximum charge rate per port (e.g. 50.0 kW).
  - `battery_degradation_penalty_per_kwh`: Cost per discharged kWh to account for Li-ion battery cycle aging (e.g. 0.04 $/kWh).
  - `grid_frequency_nominal_hz`: Nominal AC grid frequency (e.g. 50.0 Hz).
  - `frequency_droop_gain_kw_per_hz`: Droop response sensitivity for primary frequency support (e.g. 25.0 kW/Hz).
  - `arbitrage_interval_minutes`: Temporal resolution for energy dispatch scheduling (e.g. 15 min).
- **Domain Models & V2G Protocol Schemas (`src/nearfield360/v2g/models.py`)**:
  - `V2GPowerMode` Enum: `STANDBY`, `CHARGE`, `DISCHARGE_PEAK_SHAVE`, `DISCHARGE_FREQUENCY_SUPPORT`, `ISLANDED_BACKUP`.
  - `InverterPhase` Enum: `SINGLE_PHASE`, `THREE_PHASE`.
  - `GridTariffWindow`: `start_hour`, `end_hour`, `import_price_per_kwh`, `export_price_per_kwh`, `carbon_intensity_g_per_kwh`.
  - `VehicleBPTProfile`: `vehicle_id`, `battery_capacity_kwh`, `current_soc`, `min_departure_soc`, `max_discharge_kw`, `max_charge_kw`, `arrival_hour`, `departure_hour`, `degradation_cost_factor`.
  - `InverterTelemetry`: `inverter_id`, `phase`, `active_power_kw`, `reactive_power_kvar`, `grid_frequency_hz`, `voltage_rms`, `dc_bus_voltage_v`, `efficiency_percent`, `timestamp`.
  - `V2GTimeSlotDispatch`: `slot_index`, `hour`, `power_mode`, `active_power_kw`, `soc_end`, `import_tariff`, `export_tariff`, `cost_or_revenue_delta`.
  - `V2GArbitrageSchedule`: `vehicle_id`, `dispatches`, `total_energy_charged_kwh`, `total_energy_discharged_kwh`, `net_cost_dollars`, `net_revenue_dollars`, `net_profit_dollars`, `final_soc`, `min_departure_soc_met`.
  - `MicrogridFacilityReport`: `total_bays_connected`, `total_battery_capacity_kwh`, `available_flexible_energy_kwh`, `baseline_facility_peak_kw`, `peak_shaved_demand_kw`, `transformer_utilization_percent`, `net_arbitrage_profit_dollars`, `carbon_offset_kg`, `schedules`, `is_islanded`.
- **Smart Inverter Controller & Droop Response (`src/nearfield360/v2g/inverter.py`)**:
  - Bidirectional AC/DC power conversion efficiency curve with thermal losses.
  - Frequency-Watt ($P(f)$) droop curve modulating active power during grid frequency excursions.
  - Voltage-VAR ($Q(V)$) reactive power compensation maintaining facility power factor.
- **Dynamic Arbitrage & Degradation-Constrained Scheduler (`src/nearfield360/v2g/arbitrage.py`)**:
  - Multi-interval economic optimization over the vehicle dwell horizon.
  - Strict enforcement of driver departure reserve SoC and cycle degradation economic break-even.
- **Facility Microgrid Energy Aggregator & Peak Shaver (`src/nearfield360/v2g/microgrid.py`)**:
  - Aggregates multi-vehicle fleet batteries into a unified Virtual Power Plant (VPP).
  - Peak-shaving dispatch preventing facility transformer overload.
  - Islanded emergency backup mode during grid outages.
- **Tactical V2G Energy Dashboard & SLD Visualizer (`src/nearfield360/v2g/viz.py`)**:
  - Dual-panel layout:
    - Left panel: Facility electrical single-line diagram (SLD) showing transformer, AC bus, solar PV, and parking bays with directional power vectors (blue charging, amber discharging).
    - Right panel: Microgrid energy HUD with transformer load curve, ToU tariff schedule, fleet SoC distribution, cumulative arbitrage revenue, and grid stability gauges.
- **Package Exports, CLI Command Group & Surround Pipeline Integration (`src/nearfield360/v2g/__init__.py`, `src/nearfield360/cli/v2g.py`, `src/nearfield360/cli/pipeline.py`)**:
  - Public symbols exported in `src/nearfield360/v2g/__init__.py`.
  - Dedicated CLI group: `nearfield360 v2g` with subcommands: `info`, `schedule`, `arbitrage`, `render`, `audit`.
  - Register `v2g` CLI command group in `src/nearfield360/cli/app.py`.
  - Update release audit in `src/nearfield360/cli/release.py` to expect 27 command groups.
  - Pipeline runner integration: `nearfield360 pipeline run --v2g` / `--no-v2g`.
- **Comprehensive Verification Suite**:
  - Unit tests covering configuration, domain models, inverter controller, arbitrage scheduler, microgrid aggregator, visualizer, CLI commands, and pipeline integration.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `V2GConfig` defined with Pydantic validation and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Pydantic domain models for V2G power modes, tariff windows, vehicle BPT profiles, inverter telemetry, and arbitrage schedules | `uv run pytest tests/unit/v2g/test_v2g_models.py` |
| AC-3 | `SmartInverter` computes bidirectional conversion, frequency-watt droop response, and reactive power compensation | `uv run pytest tests/unit/v2g/test_inverter.py` |
| AC-4 | `ArbitrageScheduler` optimizes charging/discharging intervals, prevents unprofitable degradation, and guarantees departure reserve SoC | `uv run pytest tests/unit/v2g/test_arbitrage.py` |
| AC-5 | `FacilityMicrogridManager` aggregates fleet capacity, caps transformer peak load, and supports islanded emergency operation | `uv run pytest tests/unit/v2g/test_microgrid.py` |
| AC-6 | Tactical V2G energy visualizer renders facility electrical SLD, active bay power flows, and telemetry HUD to valid PNG | `uv run pytest tests/unit/v2g/test_v2g_viz.py` |
| AC-7 | Dedicated CLI command group `nearfield360 v2g` executes `info`, `schedule`, `arbitrage`, `render`, and `audit` | `uv run pytest tests/unit/test_v2g_cli.py` |
| AC-8 | Root CLI registers `v2g` command group, passing release audit with 27 groups | `uv run nearfield360 release audit` |
| AC-9 | Surround pipeline runner integrates `--v2g` option and exports bidirectional power flow telemetry in report | `uv run pytest tests/unit/test_pipeline_v2g.py` |
| AC-10 | All local CI-parity checks and remote CI workflow runs pass 100% | `uv run pytest`, `uv run mypy`, `uv run ruff check .`, `uv build` |

### 4. Validation Plan

1. Unit tests covering config, models, inverter, arbitrage, microgrid, viz, CLI, and pipeline.
2. CLI integration tests verifying `nearfield360 v2g info`, `v2g schedule`, `v2g arbitrage`, `v2g render`, `v2g audit` with JSON/PNG outputs.
3. Static analysis: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`.
4. Release audit: `uv run nearfield360 release audit`.
5. Full test suite: `uv run pytest -q`.

### 5. Exclusions

- High-voltage DC contactor physical arc flash plasma simulation.
- Real-time CAN bus ISO 15118-20 binary EXI packet deserialization on microcontroller hardware.
- Wholesale electricity market automated bidding financial exchange API integrations.

### 6. Task List & Micro-Commit Plan

1. **Task 1: Roadmap & V2G Configuration Foundation**
   - [x] 1.1 `docs(roadmap): establish Phase 35 vehicle-to-grid bidirectional power flow roadmap`
   - [x] 1.2 `feat(config): add V2GConfig and update default yaml configuration`
   - [x] 1.3 `test(config): add unit tests for V2GConfig validation and environment overrides`
   - [x] 1.4 `docs(progress): mark Task 1 configuration foundation completed`
2. **Task 2: V2G Domain Models & Telemetry Schemas**
   - [x] 2.1 `feat(v2g): implement V2G power mode, inverter phase, and tariff window models`
   - [x] 2.2 `feat(v2g): implement vehicle BPT profile and smart inverter telemetry models`
   - [x] 2.3 `feat(v2g): implement arbitrage schedule and microgrid facility report models`
   - [x] 2.4 `test(v2g): verify V2G domain models, constraints, and JSON serialization`
   - [x] 2.5 `docs(progress): mark Task 2 domain models completed`
3. **Task 3: Smart Inverter Controller & Droop Response**
   - [x] 3.1 `feat(v2g): implement smart inverter AC/DC conversion and bidirectional power transfer`
   - [x] 3.2 `feat(v2g): implement frequency-watt droop response and voltage-VAR reactive compensation`
   - [x] 3.3 `test(v2g): verify inverter conversion efficiency, frequency droop, and reactive power`
   - [x] 3.4 `docs(progress): mark Task 3 smart inverter controller completed`
4. **Task 4: Dynamic Arbitrage & Degradation-Constrained Scheduler**
   - [x] 4.1 `feat(v2g): implement time-of-use economic evaluation and battery degradation penalty`
   - [x] 4.2 `feat(v2g): implement multi-interval arbitrage scheduler with departure SoC guarantee`
   - [x] 4.3 `test(v2g): verify arbitrage schedule optimization, degradation avoidance, and departure SoC`
   - [x] 4.4 `docs(progress): mark Task 4 arbitrage scheduler completed`
5. **Task 5: Facility Microgrid Energy Aggregator & Peak Shaver**
   - [x] 5.1 `feat(v2g): implement fleet battery capacity aggregation and facility base load modeling`
   - [x] 5.2 `feat(v2g): implement transformer peak-shaving dispatch and islanded emergency backup`
   - [x] 5.3 `test(v2g): verify microgrid peak shaving, transformer overload prevention, and islanding`
   - [x] 5.4 `docs(progress): mark Task 5 microgrid aggregator completed`
6. **Task 6: Tactical V2G Energy Dashboard & SLD Visualizer**
   - [x] 6.1 `feat(v2g): implement facility electrical single-line diagram and bay power flow rendering`
   - [x] 6.2 `feat(v2g): implement microgrid telemetry HUD with load curves, tariffs, and revenue gauges`
   - [x] 6.3 `test(v2g): verify V2G visualizer exports valid PNG artifacts`
   - [x] 6.4 `docs(progress): mark Task 6 V2G visualizer completed`
7. **Task 7: Package Exports, CLI Command Group & Pipeline Integration**
   - [x] 7.1 `feat(v2g): export public V2G API from package init`
   - [x] 7.2 `feat(cli): implement nearfield360 v2g command group (info, schedule, arbitrage, render, audit)`
   - [x] 7.3 `feat(cli): register v2g CLI group and update release audit expected count to 27`
   - [x] 7.4 `feat(pipeline): integrate --v2g options into surround pipeline runner`
   - [x] 7.5 `test(cli): verify v2g CLI commands, JSON payloads, and visual outputs`
   - [x] 7.6 `test(pipeline): verify pipeline v2g integration workflow`
   - [x] 7.7 `docs(progress): mark Task 7 package exports and CLI integration completed`
8. **Task 8: End-to-End Documentation, Self-Review & Delivery**
   - [x] 8.1 `docs: update README with Phase 35 vehicle-to-grid power flow usage examples`
   - [x] 8.2 `docs(progress): document completed Phase 35 milestone, Decision Log, and verification gates`
   - [x] 8.3 `test: verify full suite, strict typing, linting, formatting, coverage, and release audit`
   - [x] 8.4 `docs(roadmap): mark Phase 35 fully completed and all acceptance criteria met`


## Phase 36: Facility Operations Control Tower, Coordinated Day-Run Simulation & Cross-Subsystem KPI Aggregation

### 1. Objective & Expected Outcome

Deliver a facility operations control tower that runs a seeded, deterministic day-level simulation of an automated valet parking facility and aggregates cross-subsystem KPIs. A stochastic demand generator (double-peaked arrival profile) feeds a coordinated simulator that moves each vehicle through gate arrival, slot dispatch, parking, optional charging window with V2G export, unparking, and settlement billing. The simulator emits hourly facility snapshots and a daily KPI report (throughput, peak occupancy, energy balance, revenue streams, service-level compliance). A unified dashboard PNG and the `nearfield360 ops` CLI group expose the result. The release audit then expects 28 CLI groups.

### 2. Scope

- **Configuration**: `OperationsConfig` in `src/nearfield360/config.py` and `configs/default.yaml` (done).
- **Domain models (`src/nearfield360/operations/models.py`)**: `ServiceLevel`, `JourneyStage`, `VehicleArrival`, `VehicleJourneyRecord`, `HourlySnapshot`, `DailyKPIReport`, `OperationsDayReport`.
- **Demand generator (`demand.py`)**: seeded, non-homogeneous Poisson arrivals with morning/evening Gaussian peaks over a base rate.
- **Day-run simulator (`simulator.py`)**: capacity-constrained slot dispatch with queueing, blocked/degraded service levels, charging windows, V2G export energy, tariff-based energy fees and grace-period parking fees.
- **KPI aggregation (`kpi.py`)**: hourly snapshots and the daily KPI report.
- **Dashboard (`viz.py`)**: occupancy/arrival timeline, revenue and energy panels, service-level breakdown PNG.
- **Package exports, CLI group `nearfield360 ops` (`info`, `simulate`, `render`, `audit`)**, registration in `app.py`, release audit expecting 28 groups.
- **Verification suite**: unit tests for every module plus CLI tests.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `OperationsConfig` validated and present in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Domain models validate inputs and round-trip JSON | `uv run pytest tests/unit/operations/test_operations_models.py` |
| AC-3 | Demand generator is deterministic per seed and shows two arrival peaks | `uv run pytest tests/unit/operations/test_demand.py` |
| AC-4 | Simulator conserves vehicles, respects capacity, and is deterministic per seed | `uv run pytest tests/unit/operations/test_simulator.py` |
| AC-5 | KPI aggregation is consistent with journey records (revenue, energy, service levels) | `uv run pytest tests/unit/operations/test_kpi.py` |
| AC-6 | Dashboard renders a valid PNG | `uv run pytest tests/unit/operations/test_operations_viz.py` |
| AC-7 | `nearfield360 ops` executes `info`, `simulate`, `render`, `audit` | `uv run pytest tests/unit/test_ops_cli.py` |
| AC-8 | Release audit passes with 28 groups | `uv run nearfield360 release audit` |
| AC-9 | All local CI-parity checks and remote CI workflow runs pass 100% | pre-commit, `uv run pytest`, `uv build` |

### 4. Validation & CI Plan

Local (mirrors `.github/workflows/ci.yml`): `uv lock --check`, `uv sync --locked --group dev`, `uv run pre-commit run --all-files --show-diff-on-failure`, `uv run pytest -q --cov=nearfield360 --cov-report=term-missing --cov-report=xml`, `uv build`, `uv run twine check dist/*`. End-to-end: `nearfield360 ops simulate --seed 7 -o day.json --png day.png`.

### 5. Exclusions

- Surround pipeline integration (`pipeline run --ops`): deferred; the day-run is a facility-level simulation, not a per-frame perception concern.
- Deep re-use of the fleet/charging/V2G engines inside the simulator: the simulator uses a compact analytic model of each subsystem (documented in the Decision Log) to stay deterministic and fast; engine-level co-simulation is a follow-up.

### 6. Micro-Task Breakdown

1. [x] `docs(roadmap): plan Phase 36 facility operations control tower (item 27)` (README)
2. [x] `feat(config): add OperationsConfig for day-level facility operations`
3. [x] Roadmap Phase 36 section, domain models completion and tests
4. [x] Demand generator and tests
5. [x] Simulator and tests
6. [x] KPI aggregation and tests
7. [x] Dashboard visualizer and tests
8. [x] Package exports, CLI group, registration, audit 28, tests
9. [x] README/PROGRESS docs, full CI-parity verification, push, draft PR

---

## Phase 37: Hardware-in-the-Loop (HIL) Automated Test Harness & Vehicle CAN Bus Gateway (ISO 11898)

### 1. Objective & Expected Outcome

Deliver an end-to-end Hardware-in-the-Loop (HIL) automated test harness and vehicle CAN bus gateway for NearField360 conforming to ISO 11898 (CAN 2.0B / CAN FD physical and data link layers) and SAE J1939 / AUTOSAR protocol standards. In automated valet parking deployments, vehicle guidance commands computed by trajectory planners (`SteeringCommand`, `AccelerationCommand`, `GearCommand`) and low-level sensor feedback (wheel ticks, IMU rates, ultrasound distances) are bridged across real or simulated vehicle CAN buses. The gateway provides deterministic frame serialization, cyclic timer scheduling, checksum/CRC validation, bus load tracking, and an automated fault injection engine (bit flipping, frame drops, jitter delay, corrupted CRCs). A dual-panel HIL tactical oscilloscope visualizer renders CAN frame timing jitter, bus load curves, and ECU fault alerts. The CLI group `nearfield360 can` exposes frame inspection, transmission simulations, fault injection, and bus auditing, expanding the verified release audit CLI surface to 29 command groups.

### 2. Scope

- **Configuration (`CANConfig` in `src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `bus_bitrate_kbps`: Nominal CAN bus bitrate (default: 500 kbps).
  - `data_bitrate_kbps`: CAN FD fast data phase bitrate (default: 2000 kbps).
  - `sample_point_percent`: Nominal bit timing sample point (default: 80.0%).
  - `cycle_time_ms`: Periodic broadcast cycle interval (default: 20.0 ms).
  - `fault_injection_rate`: Stochastic fault injection probability (default: 0.0).
  - `max_bus_load_percent`: Overload warning threshold (default: 85.0%).
  - `clock_jitter_max_us`: Maximum simulated hardware clock timing jitter (default: 500.0 us).
- **Domain Models & Protocol Schemas (`src/nearfield360/can/models.py`)**:
  - `CANFrameType` Enum: `STANDARD` (11-bit ID), `EXTENDED` (29-bit ID), `CAN_FD_STANDARD`, `CAN_FD_EXTENDED`.
  - `CANFaultType` Enum: `NONE`, `CORRUPTED_CRC`, `FRAME_DROP`, `TIMING_JITTER`, `BIT_FLIP`, `DLC_MISMATCH`.
  - `CANFrame`: `arbitration_id`, `is_extended_id`, `is_fd`, `payload`, `dlc`, `timestamp_us`, `crc`, `fault_type`.
  - `VehicleControlSignal`: `steering_angle_rad`, `throttle_pct`, `brake_pct`, `gear`, `speed_mps`, `heartbeat_counter`.
  - `VehicleFeedbackSignal`: `wheel_speed_fl_mps`, `wheel_speed_fr_mps`, `wheel_speed_rl_mps`, `wheel_speed_rr_mps`, `yaw_rate_rads`, `longitudinal_accel_mps2`, `ultrasound_distances_m`.
  - `CANBusTelemetry`: `frames_sent`, `frames_received`, `dropped_frames`, `corrupted_frames`, `bus_load_percent`, `mean_jitter_us`, `peak_jitter_us`, `is_overloaded`.
  - `HILSimulationReport`: `duration_s`, `target_ecus`, `telemetry`, `fault_injection_log`, `ecu_health_status`.
- **CAN Frame Serialization & CRC Engine (`src/nearfield360/can/codec.py`)**:
  - Encodes `VehicleControlSignal` into standard CAN / CAN FD byte buffers (packing steering, throttle, brake, gear, rolling counter, and CRC-8/CRC-16).
  - Decodes byte buffers into `VehicleFeedbackSignal` with range and checksum verification.
- **Fault Injection & Clock Jitter Engine (`src/nearfield360/can/faults.py`)**:
  - Injects deterministic synthetic faults into frame streams: CRC corruption, payload bit-flipping, delayed transmission timing, or frame drops.
- **HIL Gateway & Real-Time Scheduler (`src/nearfield360/can/gateway.py`)**:
  - Deterministic discrete-event CAN bus scheduler managing cyclic broadcasts (e.g. 50 Hz control, 100 Hz IMU feedback, 20 Hz sonar).
  - Tracks bus bandwidth utilization and detects timing deadline violations.
- **Tactical HIL Oscilloscope & CAN Telemetry Visualizer (`src/nearfield360/can/viz.py`)**:
  - 1280x720 dual-panel display: left panel shows CAN bus timing oscilloscope and frame arrival jitter scatter; right panel displays bus load history, frame error counters, and ECU node health statuses.
- **CLI Command Group `nearfield360 can` & Release Audit (`src/nearfield360/cli/can.py`, `src/nearfield360/cli/release.py`)**:
  - Commands: `info`, `encode`, `simulate`, `render`, `audit`.
  - Register `can` command group in root app, updating release audit expected count to 29 groups.
- **Comprehensive Verification Suite**:
  - Unit tests covering configuration, domain models, codec packing/unpacking, fault injection, gateway scheduling, visualizer, CLI commands, and release audit.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `CANConfig` validated with strict Pydantic bounds and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Domain models for CAN frames, control/feedback signals, and HIL telemetry validate and round-trip JSON | `uv run pytest tests/unit/can/test_can_models.py` |
| AC-3 | `CANCodec` bit-packs and unpacks vehicle control and feedback signals with correct CRC verification | `uv run pytest tests/unit/can/test_codec.py` |
| AC-4 | `FaultInjector` reliably applies bit flips, CRC corruption, and timing jitter per configuration | `uv run pytest tests/unit/can/test_faults.py` |
| AC-5 | `CANGateway` schedules multi-ECU cyclic broadcasts and accurately computes bus load and jitter metrics | `uv run pytest tests/unit/can/test_gateway.py` |
| AC-6 | Tactical HIL visualizer renders timing oscilloscope, load curves, and node health to a valid PNG | `uv run pytest tests/unit/can/test_can_viz.py` |
| AC-7 | Dedicated CLI group `nearfield360 can` executes `info`, `encode`, `simulate`, `render`, and `audit` | `uv run pytest tests/unit/test_can_cli.py` |
| AC-8 | Root CLI registers `can` command group, passing release audit with 29 groups | `uv run nearfield360 release audit` |
| AC-9 | All local CI-parity checks and remote CI workflow runs pass 100% | `pre-commit`, `pytest`, `build` |

### 4. Validation & CI Plan

1. Local checks: `uv lock --check`, `uv run pre-commit run --all-files`, `uv run pytest -q --cov=nearfield360 --cov-report=term-missing --cov-report=xml`, `uv build`, `uv run twine check dist/*`.
2. End-to-end CLI execution: `nearfield360 can simulate --duration-s 1.0 --fault-rate 0.05 --output outputs/hil_report.json --png outputs/hil_oscilloscope.png`.

### 5. Exclusions

- Native Linux SocketCAN kernel C bindings (`can0` vcan kernel modules) requiring root privilege or specific Linux kernels.
- Proprietary Vector CANoe / PEAK-System USB hardware vendor drivers.

### 6. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 37 HIL test harness and vehicle CAN bus gateway scope`
2. [x] `feat(config): add CANConfig schema and default configuration parameters`
3. [x] `test(config): verify CANConfig defaults, bounds, and environment overrides`
4. [x] `feat(can): implement CAN frame, fault type, and signal domain models`
5. [x] `test(can): verify CAN domain models validation, constraints, and JSON serialization`
6. [x] `feat(can): implement CAN bit-packing, serialization, and CRC validation codec`
7. [x] `test(can): verify CAN codec signal packing, unpacking, and CRC verification`
8. [x] `feat(can): implement synthetic fault injection and timing jitter engine`
9. [x] `test(can): verify bit flips, CRC corruption, and jitter fault injection`
10. [x] `feat(can): implement discrete-event HIL CAN gateway and bus load scheduler`
11. [x] `test(can): verify gateway periodic scheduling, bus load tracking, and drops`
12. [x] `feat(can): implement tactical HIL oscilloscope and CAN telemetry dashboard visualizer`
13. [x] `test(can): verify tactical HIL visualizer renders valid PNG artifacts`
14. [x] `feat(can): export public CAN API from package init`
15. [x] `feat(cli): implement nearfield360 can command group (info, encode, simulate, render, audit)`
16. [x] `feat(cli): register can CLI group and update release audit expected count to 29`
17. [x] `test(cli): verify can CLI command group execution and JSON outputs`
18. [x] `docs(readme): add CAN gateway capability, roadmap status, and usage commands`
19. [x] `docs(progress): record Phase 37 implementation, Decision Log, and quality gates`
20. [x] `docs(roadmap): mark Phase 37 micro-tasks and acceptance criteria completed`

---

## Phase 38: Synthetic Radar & Raw Ultrasonic Sensor Simulation with Range-Doppler Map Generation

### 1. Objective & Expected Outcome

Deliver an end-to-end synthetic sensor simulation subsystem modeling 77 GHz automotive Frequency-Modulated Continuous-Wave (FMCW) radar transceivers and high-frequency (40–50 kHz) ultrasonic acoustic transducer arrays for automated valet parking and low-speed maneuvering in NearField360. The subsystem models physical RF wave propagation (beat frequency synthesis, Doppler frequency shifts, Radar Cross Section (RCS), thermal receiver noise, and multipath ground clutter) and generates raw 2D Range-Doppler spectrum matrices via fast-time and slow-time 2D Fast Fourier Transforms. A 2D Cell-Averaging Constant False Alarm Rate (CA-CFAR) detector filters spectral noise and extracts 4D radar point clouds (range, azimuth, radial velocity, RCS). In parallel, an acoustic time-of-flight (ToF) simulation models directivity beam cones, ambient temperature sound velocity, and distance attenuation across a multi-transducer bumper array. A cross-modal fusion engine associates radar Doppler returns and ultrasonic range echoes with camera-derived BEV obstacles. A dual-panel 1280x720 tactical visualizer renders the Range-Doppler power spectrum and vehicle BEV acoustic beam footprint, while the CLI group `nearfield360 sensor` expands the verified release audit CLI surface to 30 command groups.

### 2. Scope

- **Configuration (`SensorConfig` in `src/nearfield360/config.py`, `configs/default.yaml`)**:
  - Radar parameters: `carrier_frequency_ghz` (77.0 GHz), `sweep_bandwidth_mhz` (1500.0 MHz), `chirp_duration_us` (50.0 us), `num_chirps` (128), `samples_per_chirp` (256), `cfar_guard_cells` (2), `cfar_train_cells` (4), `cfar_threshold_factor` (1.25), `max_range_m` (50.0 m).
  - Ultrasonic parameters: `ultrasonic_frequency_khz` (48.0 kHz), `beam_angle_deg` (60.0 deg), `min_range_m` (0.15 m), `max_range_m` (4.5 m), `speed_of_sound_mps` (343.0 m/s), `num_sensors` (12).
- **Domain Models & Sensor Schemas (`src/nearfield360/sensor/models.py`)**:
  - `RadarTarget`: `range_m`, `radial_velocity_mps`, `azimuth_rad`, `rcs_dbm2`.
  - `RadarPointCloud`: `points` (list of `RadarTarget`), `timestamp_s`, `sensor_id`, `noise_floor_db`.
  - `RangeDopplerMap`: `matrix_db` (2D float matrix [chirps, samples]), `range_bins_m`, `doppler_bins_mps`, `min_power_db`, `max_power_db`.
  - `UltrasonicEcho`: `sensor_id`, `sensor_pose_vehicle` (x, y, yaw), `range_m`, `echo_amplitude`, `in_detection_cone: bool`.
  - `UltrasonicArrayFrame`: `echoes` (list of `UltrasonicEcho`), `ambient_temp_c`, `timestamp_s`.
  - `FusedSensorObstacle`: `obstacle_id`, `x_m`, `y_m`, `radial_velocity_mps`, `min_range_m`, `source_modalities` (e.g. radar, ultrasonic, camera), `confidence`.
  - `SensorSimulationReport`: `radar_point_cloud`, `range_doppler_summary`, `ultrasonic_summary`, `fused_obstacles_count`.
- **FMCW Radar Signal & Range-Doppler Matrix Engine (`src/nearfield360/sensor/radar.py`)**:
  - Computes linear frequency ramp slope $S = B / T_c$.
  - Generates complex beat signals: $s_b(t) = A \exp(j 2 \pi (f_b t + f_d n T_c + \phi_0))$.
  - Implements 2D FFT (Fast-time windowed FFT for Range + Slow-time windowed FFT for Doppler velocity).
  - Adds synthetic Gaussian noise and ground clutter backscatter.
- **2D CA-CFAR Peak Detector & Point Cloud Extractor (`src/nearfield360/sensor/cfar.py`)**:
  - 2D sliding cell-averaging CFAR over Range-Doppler power matrix.
  - Separates cell under test (CUT), guard cells, and training cells.
  - Dynamically extracts point cloud with sub-bin parabolic interpolation for precision.
- **Ultrasonic Acoustic Wave Propagation & Array Simulator (`src/nearfield360/sensor/ultrasonic.py`)**:
  - 12-sensor layout around vehicle perimeter (4 front, 4 rear, 2 front flank, 2 rear flank).
  - Cone directivity function: $\cos^n(\theta)$.
  - Time-of-flight range calculation with temperature correction: $c = 331.3 \sqrt{1 + T / 273.15}$.
  - Multi-path echo detection and threshold gating.
- **Cross-Modal Sensor Fusion Engine (`src/nearfield360/sensor/fusion.py`)**:
  - Spatial Euclidean & kinematic association between radar point clouds, ultrasonic distance arcs, and obstacle boundaries.
  - Produces fused obstacle detections with enriched radial velocity and near-field boundary distance.
- **Tactical Sensor Dashboard Visualizer (`src/nearfield360/sensor/viz.py`)**:
  - 1280x720 dual-panel PNG renderer:
    - Left panel: Range-Doppler 2D power spectrum heatmap with velocity axis, range axis, and detected CFAR point overlays.
    - Right panel: Vehicle BEV showing ultrasonic sensor beam lobes (colored by detection proximity), radar point cloud scatter with velocity vectors, and obstacles.
- **CLI Command Group `nearfield360 sensor` & Release Audit (`src/nearfield360/cli/sensor.py`, `src/nearfield360/cli/release.py`)**:
  - Commands: `info`, `radar`, `ultrasonic`, `fuse`, `render`, `audit`.
  - Register `sensor` command group in root app, updating release audit expected count to 30 groups.
- **Comprehensive Verification Suite**:
  - Unit tests covering configuration, domain models, FMCW physics & FFT, CA-CFAR detection, ultrasonic acoustic propagation, cross-modal fusion, visualizer, CLI commands, and release audit.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `SensorConfig` defined with strict Pydantic bounds and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Domain models for radar targets, Range-Doppler maps, ultrasonic echoes, and fused obstacles validate and round-trip JSON | `uv run pytest tests/unit/sensor/test_sensor_models.py` |
| AC-3 | `FMCWRadarSimulator` generates beat signals and produces correct 2D Range-Doppler FFT spectrum with expected range/velocity peaks | `uv run pytest tests/unit/sensor/test_radar.py` |
| AC-4 | `CACFARDetector` reliably detects simulated targets above noise floor while filtering clutter | `uv run pytest tests/unit/sensor/test_cfar.py` |
| AC-5 | `UltrasonicArraySimulator` models 12-sensor layout, acoustic cone directivity, temperature scaling, and multi-sensor ToF echoes | `uv run pytest tests/unit/sensor/test_ultrasonic.py` |
| AC-6 | `CrossModalSensorFusion` associates radar velocities and ultrasonic distances into unified obstacle representations | `uv run pytest tests/unit/sensor/test_sensor_fusion.py` |
| AC-7 | Tactical sensor visualizer renders dual-panel Range-Doppler heatmap and ultrasonic BEV to a valid PNG | `uv run pytest tests/unit/sensor/test_sensor_viz.py` |
| AC-8 | Dedicated CLI group `nearfield360 sensor` executes `info`, `radar`, `ultrasonic`, `fuse`, `render`, and `audit` | `uv run pytest tests/unit/test_sensor_cli.py` |
| AC-9 | Root CLI registers `sensor` command group, passing release audit with 30 groups | `uv run nearfield360 release audit` |
| AC-10 | All local CI-parity checks and remote CI workflow runs pass 100% | `pre-commit`, `pytest`, `build` |

### 4. Validation & CI Plan

1. Local checks: `uv lock --check`, `uv run pre-commit run --all-files`, `uv run pytest -q --cov=nearfield360 --cov-report=term-missing --cov-report=xml`, `uv build`, `uv run twine check dist/*`.
2. End-to-end CLI execution: `nearfield360 sensor render --output outputs/sensor_dashboard.png`.

### 5. Exclusions

- Full Maxwell 3D electromagnetic finite-difference time-domain (FDTD) wave propagation solvers.
- Commercial automotive radar raw raw I/Q streaming hardware drivers over PCIe.

### 6. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 38 synthetic radar and ultrasonic sensor simulation scope`
2. [x] `feat(config): add SensorConfig schema and default radar/ultrasonic configuration parameters`
3. [x] `test(config): verify SensorConfig defaults, bounds, and environment overrides`
4. [x] `feat(sensor): implement FMCW radar and ultrasonic sensor domain models`
5. [x] `test(sensor): verify sensor domain models validation, constraints, and JSON serialization`
6. [x] `feat(sensor): implement FMCW radar signal generator and 2D range-Doppler matrix engine`
7. [x] `test(sensor): verify FMCW chirp synthesis, beat frequency, and range-Doppler FFT`
8. [x] `feat(sensor): implement 2D CA-CFAR detector and 4D radar point cloud extractor`
9. [x] `test(sensor): verify CA-CFAR target detection, thresholding, and point cloud output`
10. [x] `feat(sensor): implement ultrasonic acoustic beam propagation and time-of-flight echo engine`
11. [x] `test(sensor): verify ultrasonic directivity cone, distance attenuation, and echo returns`
12. [x] `feat(sensor): implement cross-modal radar-ultrasonic-vision sensor fusion engine`
13. [x] `test(sensor): verify cross-modal association, obstacle bounds, and metric spatial updates`
14. [x] `feat(sensor): implement tactical radar range-Doppler and ultrasonic BEV dashboard visualizer`
15. [x] `test(sensor): verify tactical sensor visualizer renders valid PNG artifacts`
16. [x] `feat(sensor): export public sensor API from package init`
17. [x] `feat(cli): implement nearfield360 sensor command group (info, radar, ultrasonic, fuse, render, audit)`
18. [x] `feat(cli): register sensor CLI group and update release audit expected count to 30`
19. [x] `test(cli): verify sensor CLI command group execution and JSON outputs`
20. [x] `docs(readme): add sensor simulation capability, roadmap status, and usage commands`
21. [x] `docs(progress): record Phase 38 implementation, Decision Log, and quality gates`
22. [x] `docs(roadmap): mark Phase 38 micro-tasks and acceptance criteria completed`

---

## Phase 39: ISO 26262 ASIL-D Functional Safety Supervisor, Cyclic Heartbeat Watchdog & Plausibility Monitor

### 1. Objective & Expected Outcome

Deliver an end-to-end ISO 26262 ASIL-D functional safety supervisor, cyclic hardware heartbeat watchdog, and sensor plausibility monitoring subsystem for NearField360. In safety-critical automated valet parking deployments (ISO 23374 / ISO 26262 Part 4/6), autonomous motion requires continuous runtime verification of ECU computational health, communication deadlines, kinematic plausibility, and actuator safety invariants. The subsystem establishes a deterministic 5-state safety state machine (`BOOT_SELF_TEST`, `NORMAL_OPERATION`, `DEGRADED_PERCEPTION`, `EMERGENCY_SAFE_STOP`, `FAIL_SILENT_LATCH`), monitors cyclic heartbeats across ECUs (cameras, radar, ultrasonic, planning, CAN gateway, actuation), validates sensor data plausibility (detecting frozen telemetry, wheel speed vs. radar Doppler discrepancies, acceleration overshoots, and steering rate runaway), and executes emergency minimum-risk stop overrides ($a \le -2.5 \text{ m/s}^2$). A dual-panel 1280x720 tactical safety HUD displays real-time watchdog timelines, state machine transitions, and plausibility gauges. The dedicated CLI group `nearfield360 safety` expands the verified release audit CLI surface to 31 command groups.

### 2. Scope

- **Configuration (`SafetyConfig` in `src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `heartbeat_timeout_ms`: Maximum allowed latency before declaring an ECU heartbeat lost (default: 150.0 ms).
  - `max_consecutive_misses`: Number of consecutive missed heartbeats before emergency fallback (default: 3).
  - `max_steering_rate_rads`: Maximum physically plausible steering slew rate (default: 0.60 rad/s).
  - `max_acceleration_mps2`: Dynamic longitudinal acceleration plausibility bound (default: 3.50 m/s^2).
  - `speed_discrepancy_tolerance_mps`: Max allowable error between CAN wheel speeds and radar velocity (default: 1.20 m/s).
  - `safe_stop_deceleration_mps2`: Safe emergency braking deceleration (default: 2.50 m/s^2).
  - `degraded_speed_limit_mps`: Velocity ceiling during degraded perception (default: 2.0 m/s).
- **Domain Models & Schemas (`src/nearfield360/safety/models.py`)**:
  - `SafetyState` Enum: `BOOT_SELF_TEST`, `NORMAL_OPERATION`, `DEGRADED_PERCEPTION`, `EMERGENCY_SAFE_STOP`, `FAIL_SILENT_LATCH`.
  - `ECUNodeId` Enum: `PERCEPTION_SURROUND`, `RADAR_TRANSCEIVER`, `ULTRASONIC_ARRAY`, `TRAJECTORY_PLANNER`, `CAN_GATEWAY`, `VEHICLE_CONTROLLER`, `TELEOP_SUPERVISOR`.
  - `HeartbeatStatus` Enum: `HEALTHY`, `WARN_JITTER`, `MISSED`, `EXPIRED`.
  - `HeartbeatRecord`: `node_id`, `sequence_num`, `timestamp_s`, `latency_ms`, `status`.
  - `PlausibilityViolation`: `violation_type`, `description`, `measured_value`, `limit_value`, `severity`.
  - `SafetyTransitionRecord`: `from_state`, `to_state`, `reason`, `timestamp_s`.
  - `SafetySupervisorReport`: `active_state`, `heartbeat_statuses`, `active_violations`, `transition_history`, `actuator_override_engaged`.
- **Cyclic Heartbeat Watchdog Engine (`src/nearfield360/safety/watchdog.py`)**:
  - Tracks registration and periodic heartbeat pings from all registered ECUs.
  - Computes microsecond-accurate latency, inter-arrival jitter, and detects missed deadlines.
  - Triggers warning or timeout failure when consecutive misses exceed thresholds.
- **Sensor Plausibility Cross-Checker (`src/nearfield360/safety/plausibility.py`)**:
  - Evaluates vehicle telemetry against kinematic physical invariants.
  - Detects frozen telemetry (identical values during vehicle displacement).
  - Checks wheel speed vs. radar Doppler velocity agreement.
  - Validates steering slew rate ($|\Delta \delta / \Delta t| \le \dot{\delta}_{\max}$) and acceleration limits.
- **ASIL-D Safety Supervisor State Machine (`src/nearfield360/safety/supervisor.py`)**:
  - Deterministic state machine governing transitions between operating modes.
  - Triggers safe degradation when non-critical sensors fail.
  - Enforces fail-safe emergency stopping overrides when critical watchdog or plausibility limits are violated.
  - Enforces fail-silent latching requiring clean self-test reset.
- **Tactical Safety HUD & Watchdog Timeline Visualizer (`src/nearfield360/safety/viz.py`)**:
  - 1280x720 dual-panel PNG renderer:
    - Left panel: ECU node heartbeat timeline, deadline latency curves, jitter bars, and status badges.
    - Right panel: ASIL-D state transition graph with active state highlighted, violation audit log, and plausibility gauge cluster.
- **CLI Command Group `nearfield360 safety` & Release Audit (`src/nearfield360/cli/safety.py`, `src/nearfield360/cli/release.py`)**:
  - Commands: `info`, `watchdog`, `plausibility`, `simulate`, `render`, `audit`.
  - Register `safety` command group in root app, updating release audit expected count to 31 groups.
- **Comprehensive Verification Suite**:
  - Unit tests covering configuration, domain models, watchdog deadline tracking, plausibility checks, state machine transitions, visualizer, CLI commands, and release audit.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `SafetyConfig` defined with strict Pydantic bounds and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Domain models for safety states, ECU heartbeats, plausibility violations, and supervisor reports validate and round-trip JSON | `uv run pytest tests/unit/safety/test_safety_models.py` |
| AC-3 | `HeartbeatWatchdog` tracks cyclic node arrivals, measures jitter, and triggers expiration after consecutive misses | `uv run pytest tests/unit/safety/test_watchdog.py` |
| AC-4 | `PlausibilityChecker` catches frozen telemetry, steering rate violations, and velocity discrepancies | `uv run pytest tests/unit/safety/test_plausibility.py` |
| AC-5 | `SafetySupervisor` transitions across ASIL-D states and generates emergency brake overrides on critical faults | `uv run pytest tests/unit/safety/test_supervisor.py` |
| AC-6 | Tactical safety HUD visualizer renders watchdog timeline, state machine graph, and gauges to a valid PNG | `uv run pytest tests/unit/safety/test_safety_viz.py` |
| AC-7 | Dedicated CLI group `nearfield360 safety` executes `info`, `watchdog`, `plausibility`, `simulate`, `render`, and `audit` | `uv run pytest tests/unit/test_safety_cli.py` |
| AC-8 | Root CLI registers `safety` command group, passing release audit with 31 groups | `uv run nearfield360 release audit` |
| AC-9 | All local CI-parity checks and remote CI workflow runs pass 100% | `pre-commit`, `pytest`, `build` |

### 4. Validation & CI Plan

1. Local checks: `uv lock --check`, `uv run pre-commit run --all-files`, `uv run pytest -q --cov=nearfield360 --cov-report=term-missing --cov-report=xml`, `uv build`, `uv run twine check dist/*`.
2. End-to-end CLI execution: `nearfield360 safety simulate --scenario watchdog_timeout --png outputs/safety_dashboard.png --output outputs/safety_report.json`.

### 5. Exclusions

- Direct physical hardware watchdog reset line (WDT pin) toggle over GPIO.
- Vendor-specific AUTOSAR Classic OS task preemption hooks.

### 6. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 39 ISO 26262 ASIL-D safety supervisor and watchdog scope`
2. [x] `feat(config): add SafetyConfig schema and default configuration parameters`
3. [x] `test(config): verify SafetyConfig defaults, bounds, and environment overrides`
4. [x] `feat(safety): implement safety state machine, watchdog, and plausibility domain models`
5. [x] `test(safety): verify safety domain models validation, state transitions, and JSON serialization`
6. [x] `feat(safety): implement cyclic hardware heartbeat watchdog with deadline monitoring`
7. [x] `test(safety): verify watchdog deadline tracking, jitter measurement, and timeout expiration`
8. [x] `feat(safety): implement sensor plausibility cross-checker and kinematic invariant validator`
9. [x] `test(safety): verify plausibility checks on frozen telemetry, steering rate, and velocity mismatch`
10. [x] `feat(safety): implement ASIL-D safety supervisor state machine and emergency control override`
11. [x] `test(safety): verify safety state transitions, degraded perception, and safe stop overrides`
12. [x] `feat(safety): implement tactical ASIL-D safety HUD and watchdog timeline dashboard visualizer`
13. [x] `test(safety): verify tactical safety visualizer renders valid PNG artifacts`
14. [x] `feat(safety): export public safety API from package init`
15. [x] `feat(cli): implement nearfield360 safety command group (info, watchdog, plausibility, simulate, render, audit)`
16. [x] `feat(cli): register safety CLI group and update release audit expected count to 31`
17. [x] `test(cli): verify safety CLI command group execution and JSON outputs`
18. [x] `docs(readme): add functional safety capability, roadmap status, and usage commands`
19. [x] `docs(progress): record Phase 39 implementation, Decision Log, and quality gates`
20. [x] `docs(roadmap): mark Phase 39 micro-tasks and acceptance criteria completed`

---

## Phase 40: UN R156 Software Update Management System (SUMS), Cryptographic ECU Firmware Verification & Dual-Layer Rollback Guard (Roadmap Item 31)

### 1. Objective & Scope

Establish an automotive-grade, regulation-compliant Software Update Management System (SUMS) conforming to **UN Regulation No. 156 (UN R156)** and **ISO 24089 (Road vehicles — Software update engineering)**:

- **Regulation X Software Identification Number (RXSWIN)**: Manage vehicle software identification numbers and ensure traceability between ECU firmware components and UNECE vehicle type approvals.
- **Cryptographic Firmware Integrity & Authentication**: SHA-256 payload digest calculation, asymmetric cryptographic manifest signing and verification, and anti-tamper verification.
- **Monotonic Anti-Rollback Counter**: Enforce strictly increasing revision indices preventing downgrade attacks.
- **A/B Dual-Slot Flash Partition Architecture**: Non-destructive update staging on inactive standby partition (`SLOT_A` vs `SLOT_B`), atomic boot slot pointer switching, and automated fail-safe rollback to previous slot upon self-test timeout.
- **Safety Preflight Interlocks**: Enforce vehicle operational prerequisites before firmware flash activation (standstill $v = 0$, gear `PARK`, battery state-of-charge $\ge 30\%$, safety supervisor nominal).
- **OTA Campaign Orchestrator**: Multi-step stateful update lifecycle manager (`IDLE` -> `DOWNLOADING` -> `VERIFYING` -> `STAGED` -> `PREFLIGHT` -> `APPLYING` -> `TESTING` -> `COMMITTED` / `ROLLED_BACK`).
- **Tactical OTA HUD Visualizer (`viz.py`)**: 1280x720 dual-panel diagnostic dashboard displaying partition slot status, RXSWIN mapping, campaign progress, and cryptographic audit log.
- **CLI Command Group `nearfield360 ota`**: Typer subcommands (`info`, `manifest`, `verify`, `preflight`, `apply`, `render`, `audit`).
- **Root CLI Integration & Release Audit**: Update release audit verification from 31 to 32 command groups.

### 2. Architectural Blueprint

- **Configuration (`src/nearfield360/config.py`)**: `OTAConfig` schema with min SoC, timeout limits, max package size, public key hex, and monotonic enforcement.
- **Domain Models (`src/nearfield360/ota/models.py`)**: `PartitionSlot`, `UpdateState`, `FirmwareManifest`, `PreflightCheck`, `ECUPartitionState`, `CampaignReport`.
- **Verifier Engine (`src/nearfield360/ota/verifier.py`)**: `FirmwareVerifier` validating SHA-256 digests, signatures, monotonic revisions, and RXSWIN validity.
- **Partition Manager (`src/nearfield360/ota/partition.py`)**: `PartitionManager` maintaining slot states, staging binaries, flipping boot slots, and executing rollback.
- **OTA Executive (`src/nearfield360/ota/executive.py`)**: `OTAExecutive` coordinating preflight interlocks, end-to-end update lifecycle, and post-update health verification.
- **Tactical Visualizer (`src/nearfield360/ota/viz.py`)**: `render_ota_dashboard` rendering 1280x720 PNG HUD.
- **CLI Group (`src/nearfield360/cli/ota.py`)**: Typer command group with 7 subcommands.
- **Root App & Release Audit (`src/nearfield360/cli/app.py`, `src/nearfield360/cli/release.py`)**: 32 registered groups.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `OTAConfig` defined with strict Pydantic bounds and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Domain models for firmware manifests, partition slots, preflight checks, and campaign reports validate and serialize JSON | `uv run pytest tests/unit/ota/test_ota_models.py` |
| AC-3 | `FirmwareVerifier` validates SHA-256 digests, signatures, monotonic revisions, and flags corrupt/downgrade payloads | `uv run pytest tests/unit/ota/test_verifier.py` |
| AC-4 | `PartitionManager` handles dual-slot A/B switching, staging, and automatic rollback on failure | `uv run pytest tests/unit/ota/test_partition.py` |
| AC-5 | `OTAExecutive` validates preflight safety interlocks (parked, stationary, battery SoC) and executes end-to-end campaign lifecycle | `uv run pytest tests/unit/ota/test_executive.py` |
| AC-6 | Tactical OTA dashboard visualizer renders A/B slots, RXSWIN table, and gauges to valid 1280x720 PNG | `uv run pytest tests/unit/ota/test_ota_viz.py` |
| AC-7 | Dedicated CLI group `nearfield360 ota` executes `info`, `manifest`, `verify`, `preflight`, `apply`, `render`, and `audit` | `uv run pytest tests/unit/test_ota_cli.py` |
| AC-8 | Root CLI registers `ota` command group, passing release audit with 32 groups | `uv run nearfield360 release audit` |
| AC-9 | All local CI-parity checks and remote CI workflow runs pass 100% | `pre-commit`, `pytest`, `build` |

### 4. Validation & CI Plan

1. Local checks: `uv lock --check`, `uv run pre-commit run --all-files`, `uv run pytest -q --cov=nearfield360 --cov-report=term-missing`, `uv build`, `uv run twine check dist/*`.
2. End-to-end CLI execution: `nearfield360 ota apply --scenario nominal --png outputs/ota_dashboard.png --output outputs/ota_report.json`.

### 5. Exclusions

- Direct physical flashing over SPI/JTAG microcontrollers.
- Proprietary telematics control unit (TCU) cellular modems.

### 6. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 40 UN R156 SUMS and firmware verification scope`
2. [x] `feat(config): add OTAConfig schema and default configuration parameters`
3. [x] `test(config): verify OTAConfig defaults, bounds, and environment overrides`
4. [x] `feat(ota): implement UN R156 firmware manifest, partition, and campaign domain models`
5. [x] `test(ota): verify OTA domain models validation, serialization, and RXSWIN schemas`
6. [x] `feat(ota): implement cryptographic firmware verification engine and monotonic anti-rollback check`
7. [x] `test(ota): verify SHA-256 payload integrity, signature verification, and anti-rollback guard`
8. [x] `feat(ota): implement dual-slot A/B partition manager and fail-safe rollback logic`
9. [x] `test(ota): verify A/B slot staging, active pointer switching, and automated rollback`
10. [x] `feat(ota): implement safety preflight interlocks and OTA update lifecycle executive`
11. [x] `test(ota): verify preflight interlocks, lifecycle execution, and post-update health check`
12. [x] `feat(ota): implement tactical UN R156 OTA HUD dashboard visualizer`
13. [x] `test(ota): verify tactical OTA visualizer renders valid 1280x720 PNG artifacts`
14. [x] `feat(ota): export public OTA API from package init`
15. [x] `feat(cli): implement nearfield360 ota command group (info, manifest, verify, preflight, apply, render, audit)`
16. [x] `feat(cli): register ota CLI group and update release audit expected count to 32`
17. [x] `test(cli): verify ota CLI command group execution and JSON outputs`
18. [x] `docs(readme): add UN R156 OTA capability, roadmap status, and usage commands`
19. [x] `docs(progress): record Phase 40 implementation, Decision Log, and quality gates`
20. [x] `docs(roadmap): mark Phase 40 micro-tasks and acceptance criteria completed`


## Phase 41: UN R155 / ISO/SAE 21434 Vehicle Cybersecurity Management System (CSMS), In-Vehicle Intrusion Detection System (IDS) & vSOC Telemetry (Roadmap Item 32)

### 1. Objective & Scope

Establish an automotive-grade, regulation-compliant Cybersecurity Management System (CSMS) conforming to **UN Regulation No. 155 (UN R155)** and **ISO/SAE 21434 (Road vehicles — Cybersecurity engineering)**:

- **In-Vehicle Intrusion Detection System (IDS)**: Real-time detection of CAN message injection (DoS floods, fuzzy payloads, spoofed arbitration IDs), replay attacks, unauthorized UDS diagnostic routines, and clock skew anomalies.
- **Shannon Entropy & Frame Timing Analysis**: Statistical payload entropy evaluation ($H(X) = -\sum p(x) \log_2 p(x)$) and inter-arrival timing jitter monitoring.
- **Defensive Containment & Quarantine Filter**: Automatic arbitration ID / ECU node blacklisting, selective frame dropping, and fail-safe safety supervisor escalation.
- **Vehicle Security Operations Center (vSOC) Telemetry**: RFC 5424 / IEEE 1609.2 incident event formatting, rate-limited aggregation, and forensic audit trail export.
- **Tactical CSMS / IDS HUD Visualizer (`viz.py`)**: 1280x720 dual-panel diagnostic dashboard displaying threat radar, active quarantines, entropy timeline, and security event logs.
- **CLI Command Group `nearfield360 csms`**: Typer subcommands (`info`, `analyze`, `quarantine`, `simulate`, `render`, `audit`).
- **Root CLI Integration & Release Audit**: Update release audit verification from 32 to 33 command groups.

### 2. Architectural Blueprint

- **Configuration (`src/nearfield360/config.py`)**: `CSMSConfig` schema with frame rate limits, replay tolerance, entropy bounds, quarantine duration, and alert thresholds.
- **Domain Models (`src/nearfield360/csms/models.py`)**: `CyberThreatCategory`, `IncidentSeverity`, `DefenseAction`, `SecurityEvent`, `NodeQuarantineRecord`, `ThreatAssessment`, `VSOCReport`.
- **Intrusion Detection Engine (`src/nearfield360/csms/ids.py`)**: `IntrusionDetectionSystem` performing rate-anomaly, replay, entropy, and UDS diagnostic inspection.
- **Quarantine Manager (`src/nearfield360/csms/quarantine.py`)**: `QuarantineFilter` managing blacklists, frame filtering, and safety supervisor escalation.
- **vSOC Telemetry Manager (`src/nearfield360/csms/vsoc.py`)**: `VSOCManager` packaging forensic telemetry and compliance reports.
- **Tactical Visualizer (`src/nearfield360/csms/viz.py`)**: `render_csms_dashboard` rendering 1280x720 PNG HUD.
- **CLI Group (`src/nearfield360/cli/csms.py`)**: Typer command group with 6 subcommands.
- **Root App & Release Audit (`src/nearfield360/cli/app.py`, `src/nearfield360/cli/release.py`)**: 33 registered groups.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `CSMSConfig` defined with strict Pydantic bounds and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Domain models for cyber threats, security events, quarantines, and vSOC reports validate and serialize JSON | `uv run pytest tests/unit/csms/test_csms_models.py` |
| AC-3 | `IntrusionDetectionSystem` detects CAN DoS floods, replay attacks, payload fuzzing, and unauthorized diagnostics | `uv run pytest tests/unit/csms/test_ids.py` |
| AC-4 | `QuarantineFilter` enforces blacklisting, drops anomalous frames, auto-expires records, and escalates to safety supervisor | `uv run pytest tests/unit/csms/test_quarantine.py` |
| AC-5 | `VSOCManager` aggregates security incidents into RFC 5424 batches and generates regulatory audit reports | `uv run pytest tests/unit/csms/test_vsoc.py` |
| AC-6 | Tactical CSMS / IDS HUD visualizer renders threat radar, quarantine status, and event timeline to valid 1280x720 PNG | `uv run pytest tests/unit/csms/test_csms_viz.py` |
| AC-7 | Dedicated CLI group `nearfield360 csms` executes `info`, `analyze`, `quarantine`, `simulate`, `render`, and `audit` | `uv run pytest tests/unit/test_csms_cli.py` |
| AC-8 | Root CLI registers `csms` command group, passing release audit with 33 groups | `uv run nearfield360 release audit` |
| AC-9 | All local CI-parity checks and remote CI workflow runs pass 100% | `pre-commit`, `pytest`, `build` |

### 4. Validation & CI Plan

1. Local checks: `uv lock --check`, `uv run pre-commit run --all-files`, `uv run pytest -q --cov=nearfield360 --cov-report=term-missing`, `uv build`, `uv run twine check dist/*`.
2. End-to-end CLI execution: `nearfield360 csms simulate --scenario dos_flood --png outputs/csms_dashboard.png --output outputs/csms_report.json`.

### 5. Exclusions

- Direct physical hardware Secure Hardware Extension (SHE) / Hardware Security Module (HSM) microcode flashing.
- Cellular baseband modem firmware reverse engineering.

### 6. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 41 UN R155 CSMS, in-vehicle IDS, and vSOC telemetry scope`
2. [x] `feat(config): add CSMSConfig schema and default cybersecurity parameters`
3. [x] `test(config): verify CSMSConfig defaults, bounds, and environment overrides`
4. [x] `feat(csms): implement UN R155 threat categories, security event, and quarantine domain models`
5. [x] `test(csms): verify CSMS domain models validation, severity levels, and serialization`
6. [x] `feat(csms): implement In-Vehicle Intrusion Detection System with rate, replay, and entropy analyzers`
7. [x] `test(csms): verify IDS detection of CAN DoS floods, replay attacks, and payload fuzzing`
8. [x] `feat(csms): implement defensive quarantine filter and ASIL-D emergency stop interlock`
9. [x] `test(csms): verify quarantine blacklist enforcement, auto-expiration, and safety escalation`
10. [x] `feat(csms): implement vSOC telemetry manager and RFC 5424 incident logger`
11. [x] `test(csms): verify vSOC batching, forensic timeline query, and regulatory audit report`
12. [x] `feat(csms): implement tactical UN R155 CSMS / IDS HUD dashboard visualizer`
13. [x] `test(csms): verify tactical CSMS visualizer renders valid 1280x720 PNG artifacts`
14. [x] `feat(csms): export public CSMS API from package init`
15. [x] `feat(cli): implement nearfield360 csms command group (info, analyze, quarantine, simulate, render, audit)`
16. [x] `feat(cli): register csms CLI group and update release audit expected count to 33`
17. [x] `test(cli): verify csms CLI command group execution and JSON outputs`
18. [x] `docs(readme): add UN R155 CSMS capability, roadmap status, and usage commands`
19. [x] `docs(progress): record Phase 41 implementation, Decision Log, and quality gates`
20. [x] `docs(roadmap): mark Phase 41 micro-tasks and acceptance criteria completed`


## Phase 42: Automotive Acoustic Siren Detection, Multi-Microphone Array Direction-of-Arrival (DoA) Triangulation & Audio-Visual Fusion (Roadmap Item 33)

### 1. Objective & Scope

Establish an automotive-grade Nearfield Acoustic Sensing and Emergency Siren Localization subsystem for automated valet parking and autonomous driving:

- **Multi-Microphone Perimeter Array**: Planar microphone array geometry (4 to 8 transducers around vehicle roof/perimeter) with configurable speed of sound $c(T) = 331.3 \sqrt{1 + T/273.15}$ and sampling rate ($16\text{ kHz}$ to $48\text{ kHz}$).
- **Acoustic Siren Detection Engine**: Short-Time Fourier Transform (STFT) spectral analyzer, band energy ratio in siren band ($400\text{--}1800\text{ Hz}$), harmonic peak tracker, and siren modulation classifier:
  - `WAIL`: Slow periodic pitch modulation ($0.1\text{--}0.3\text{ Hz}$ cycle, swept between $600\text{--}1500\text{ Hz}$).
  - `YELP`: Rapid pitch modulation ($2\text{--}4\text{ Hz}$ cycle, swept between $600\text{--}1500\text{ Hz}$).
  - `HI_LO`: European two-tone alternating pitch ($400\text{ Hz}$ and $600\text{ Hz}$).
  - `HORN`: Broad spectrum acoustic alert.
- **Direction-of-Arrival (DoA) Triangulation**: Generalized Cross-Correlation with Phase Transform (**GCC-PHAT**) over all microphone pairs $(i, j)$ with parabolic sub-sample interpolation, spatial steering grid search, and estimated source azimuth $\theta \in [-180^\circ, +180^\circ]$.
- **Doppler Shift Velocity Estimator**: Inter-frame fundamental frequency tracking $\Delta f = f_{\text{obs}} - f_0$ computing relative radial speed $v_{\text{rel}} \approx c \frac{\Delta f}{f_0}$ to determine whether the emergency vehicle is approaching, receding, or stationary.
- **Audio-Visual Camera Sector Correlation & Yield Interlock**: Correlates acoustic bearing $\theta$ with surround camera sectors ($FV, RV, MVL, MVR$). Commands `EMERGENCY_YIELD_STOP` safe pull-over maneuver and alerts central dispatch when an emergency vehicle is approaching.
- **Tactical 1280x720 Acoustic HUD Visualizer (`viz.py`)**: 4-panel diagnostic visualizer displaying circular polar acoustic radar, siren spectrogram waterfall, surround camera correlation compass, and emergency vehicle status cards.
- **CLI Command Group `nearfield360 acoustic`**: Subcommands `info`, `detect`, `doa`, `simulate`, `render`, `audit`.
- **Root CLI Integration & Release Audit**: Update release audit verification from 33 to 34 command groups.

### 2. Architectural Blueprint

- **Configuration (`src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `AcousticConfig`: Schema with microphone array coordinates, sampling rate ($f_s$), sound speed, STFT window/hop size, siren detection SNR threshold, GCC-PHAT peak threshold, and yield interlock parameters.
- **Domain Models (`src/nearfield360/acoustic/models.py`)**:
  - `SirenType` (`NONE`, `WAIL`, `YELP`, `HI_LO`, `HORN`).
  - `DopplerState` (`UNKNOWN`, `STATIONARY`, `APPROACHING`, `RECEDING`).
  - `EmergencyYieldState` (`CLEAR`, `MONITORING`, `YIELD_PREPARED`, `EMERGENCY_STOP_ACTIVE`).
  - `MicrophoneSpec`, `SirenDetectionResult`, `AcousticDoAResult`, `AudioVisualSectorMatch`, `AcousticReport`.
- **Siren Detection Engine (`src/nearfield360/acoustic/detector.py`)**:
  - `SirenDetector`: STFT spectral analysis, spectral centroid/flux, harmonic energy ratio, and frequency modulation pattern matching.
- **DoA Triangulation Engine (`src/nearfield360/acoustic/doa.py`)**:
  - `AcousticDoAEstimator`: Pairwise GCC-PHAT cross-correlation, TDoA vector calculation, spatial azimuth angle estimation, and confidence scoring.
- **Acoustic Executive & Audio-Visual Fusion Interlock (`src/nearfield360/acoustic/executive.py`)**:
  - `AcousticExecutive`: Orchestrates multichannel stream processing, Doppler velocity estimation, camera sector mapping ($FV, RV, MVL, MVR$), and safe yield state machine.
- **Tactical Visualizer (`src/nearfield360/acoustic/viz.py`)**:
  - `render_acoustic_dashboard`: High-resolution 1280x720 dark-mode dashboard rendering polar acoustic radar, spectrogram waterfall, camera sector compass, and telemetry cards.
- **CLI Command Group (`src/nearfield360/cli/acoustic.py`)**:
  - `info`, `detect`, `doa`, `simulate`, `render`, `audit`.
- **Root App & Release Audit (`src/nearfield360/cli/app.py`, `src/nearfield360/cli/release.py`)**:
  - Registered `acoustic` group, release audit passing with 34 groups.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `AcousticConfig` defined with strict Pydantic bounds and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Domain models for siren types, DoA results, Doppler state, and audio-visual correlation validate and serialize JSON | `uv run pytest tests/unit/acoustic/test_acoustic_models.py` |
| AC-3 | `SirenDetector` identifies wail, yelp, hi-lo sirens and rejects ambient vehicular noise | `uv run pytest tests/unit/acoustic/test_detector.py` |
| AC-4 | `AcousticDoAEstimator` calculates GCC-PHAT TDoA and triangulates acoustic source azimuth within $\pm 5^\circ$ error | `uv run pytest tests/unit/acoustic/test_doa.py` |
| AC-5 | `AcousticExecutive` estimates Doppler approach velocity, maps bearing to camera sectors, and commands yield interlock | `uv run pytest tests/unit/acoustic/test_executive.py` |
| AC-6 | Tactical 1280x720 Acoustic HUD visualizer renders polar radar, spectrogram, and compass to valid PNG artifact | `uv run pytest tests/unit/acoustic/test_acoustic_viz.py` |
| AC-7 | Dedicated CLI group `nearfield360 acoustic` executes `info`, `detect`, `doa`, `simulate`, `render`, and `audit` | `uv run pytest tests/unit/test_acoustic_cli.py` |
| AC-8 | Root CLI registers `acoustic` command group, passing release audit with 34 groups | `uv run nearfield360 release audit` |
| AC-9 | All local CI-parity checks and remote CI workflow runs pass 100% | `pre-commit`, `pytest`, `build` |

### 4. Validation & CI Plan

1. Local checks: `uv lock --check`, `uv run pre-commit run --all-files`, `uv run pytest -q --cov=nearfield360 --cov-report=term-missing`, `uv build`, `uv run twine check dist/*`.
2. End-to-end CLI execution: `nearfield360 acoustic simulate --siren-type wail --azimuth-deg 45.0 --png artifacts/acoustic_hud.png --output artifacts/acoustic_report.json`.

### 5. Exclusions

- Proprietary hardware DSP microcode / real-time I2S hardware DMA driver flashing.
- Radio frequency radar Doppler (audible acoustic frequency domain only).

### 6. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 42 acoustic siren detection, DoA triangulation, and audio-visual fusion scope`
2. [x] `feat(config): add AcousticConfig schema and default microphone array parameters`
3. [x] `test(config): verify AcousticConfig defaults, bounds, and environment overrides`
4. [x] `feat(acoustic): implement acoustic domain models, siren classifications, and telemetry schemas`
5. [x] `test(acoustic): verify acoustic domain models validation, serialization, and sector mapping`
6. [x] `feat(acoustic): implement STFT spectral siren detector and harmonic modulation classifier`
7. [x] `test(acoustic): verify siren detection of wail, yelp, hi-lo, and ambient noise rejection`
8. [x] `feat(acoustic): implement GCC-PHAT direction-of-arrival (DoA) triangulation engine`
9. [x] `test(acoustic): verify DoA azimuth accuracy across quad-microphone array geometry`
10. [x] `feat(acoustic): implement acoustic executive, Doppler velocity estimator, and yield interlock`
11. [x] `test(acoustic): verify Doppler approach velocity estimation and camera sector yield triggering`
12. [x] `feat(acoustic): implement tactical 1280x720 acoustic HUD dashboard visualizer`
13. [x] `test(acoustic): verify tactical acoustic visualizer renders valid 1280x720 PNG artifacts`
14. [x] `feat(acoustic): export public acoustic API from package init`
15. [x] `feat(cli): implement nearfield360 acoustic command group (info, detect, doa, simulate, render, audit)`
16. [x] `feat(cli): register acoustic CLI group and update release audit expected count to 34`
17. [x] `test(cli): verify acoustic CLI command group execution and JSON outputs`
18. [x] `docs(readme): add acoustic sensing capability, roadmap status, and usage commands`
19. [x] `docs(progress): record Phase 42 implementation, Decision Log, and quality gates`
20. [x] `docs(roadmap): mark Phase 42 micro-tasks and acceptance criteria completed`


## Phase 43: ISO 21448 SOTIF / ISO 23374 Dynamic Operational Design Domain (ODD) Monitor, Environmental Degradation & Safe Fallback Supervisor (Roadmap Item 34)

### 1. Objective & Scope

Establish an automotive-grade Dynamic Operational Design Domain (ODD) Supervisory Monitor and Fallback Adaptation subsystem adhering to ISO 21448 (SOTIF - Safety of the Functionality) and ISO 23374 (Automated Valet Parking Systems):

- **Multi-Factor Environmental & Sensor ODD Monitoring**:
  - **Illumination & Glare Analysis**: Dynamic range, lux estimation ($[0.01, 120000]\text{ lux}$), sun dazzle / specular glare index from 360 surround fisheye camera frame histograms.
  - **Atmospheric Weather & Visibility**: Precipitation rate estimation (clear, light rain, heavy rain, fog/haze, snow) and optical transmission extinction coefficient.
  - **Surface Condition & Friction ($\mu$)**: Roadway friction coefficient $\mu \in [0.1, 1.0]$ estimation (dry asphalt $\mu \approx 0.85$, wet $\mu \approx 0.55$, standing water/aquaplaning $\mu \approx 0.35$, ice $\mu \le 0.15$) and required braking distance scaling factor.
  - **Infrastructure & V2X Latency Envelope**: End-to-end communication latency ($\le 100\text{ ms}$ nominal, $> 300\text{ ms}$ breach) and packet loss rate monitoring.
  - **Multi-Camera Lens Cleanliness & Occlusion**: Per-camera lens contamination, mud spatter, water droplet obstruction ratio ($[0.0, 1.0]$), and sensor SNR.
- **Hierarchical 4-Tier ODD State Machine**:
  - `NOMINAL`: Full automated valet parking operations at standard facility speed ($15\text{--}25\text{ km/h}$).
  - `ADVISORY_DEGRADED`: Minor degradation (wet surface, twilight, minor soiling); speed automatically restricted ($8\text{--}12\text{ km/h}$), safety headway scaled $1.5\times$.
  - `CRITICAL_RESTRICTED`: Severe degradation (heavy precipitation, severe glare, icy patch, high latency); speed limited to crawling pace ($3\text{--}5\text{ km/h}$), routing rerouted from steep ramps or open outdoor decks.
  - `ODD_BREACH_MRM`: Boundary violated (total sensor failure, unrecoverable localization loss, structural flooding/ice); commands ASIL-D Minimum Risk Maneuver (MRM) safe controlled stop and dispatches emergency telematics.
- **Hysteresis-Gated State Filtering & Debouncing**:
  - Multi-frame confirmation windows (e.g. 5 consecutive frames to degrade, 15 consecutive clean frames to restore) preventing rapid oscillatory mode chattering.
- **Integration with Safety Supervisor & Control Tower**:
  - Direct interlock coupling with `SafetySupervisor` (Phase 39 emergency stop), `OpsControlTower` (Phase 36 facility alerts), and `AcousticExecutive` (Phase 42 emergency yield).
- **Tactical 1280x720 ODD HUD Visualizer (`render_odd_dashboard`)**:
  - Dark-mode diagnostic HUD rendering 5-axis ODD radar polar chart, state transition timeline gauge, multi-camera lens cleanliness matrix, and operational limiters card.
- **CLI Command Group `nearfield360 odd`**:
  - Subcommands: `info`, `evaluate`, `status`, `simulate`, `render`, `audit`.
- **Root CLI Integration & Release Audit**:
  - Register `odd` CLI command group and update release audit expected count from 34 to 35 groups.

### 2. Architectural Blueprint

- **Configuration (`src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `ODDConfig`: Pydantic schema with thresholds for min/max lux, glare saturation ratio, friction coefficient boundaries, max V2X latency, max camera lens occlusion, speed limits per state, hysteresis window sizes, and MRM deceleration.
- **Domain Models (`src/nearfield360/odd/models.py`)**:
  - `ODDState`: `NOMINAL`, `ADVISORY_DEGRADED`, `CRITICAL_RESTRICTED`, `ODD_BREACH_MRM`.
  - `IlluminationCondition`: `DAYLIGHT`, `TWILIGHT`, `NIGHT`, `GLARE_DAZZLE`.
  - `PrecipitationCondition`: `CLEAR`, `LIGHT_RAIN`, `HEAVY_RAIN`, `FOG_HAZE`, `SNOW`.
  - `SurfaceCondition`: `DRY`, `WET`, `PUDDLE_AQUAPLANING`, `ICY_SNOW`.
  - `SensorHealthStatus`: Per-sensor status with occlusion ratio, SNR, contamination level, and healthy flag.
  - `ODDMetrics`: Aggregated environmental metrics (lux, glare index, friction $\mu$, rain rate, latency, packet drop, worst occlusion).
  - `ODDEvaluationResult`: Current state, prior state, active limiting factors, governor speed limit, safety margin multiplier, MRM required flag, and recommendations.
  - `ODDReport`: Comprehensive evaluation summary with temporal history, sensor states, and audit trails.
- **Multi-Factor ODD Evaluator (`src/nearfield360/odd/evaluator.py`)**:
  - `ODDEvaluator`: Computes environmental metrics, evaluates individual factor bounds against ODD limits, and computes composite severity.
  - Debouncing & hysteresis state machine for transitions.
- **ODD Supervisor & Fallback Safety Interlock (`src/nearfield360/odd/supervisor.py`)**:
  - `ODDSupervisor`: Real-time supervisor enforcing speed governor, headway multipliers, and triggering ASIL-D MRM via `SafetySupervisor` upon breach.
- **Tactical 1280x720 ODD HUD Dashboard Visualizer (`src/nearfield360/odd/viz.py`)**:
  - `render_odd_dashboard`: High-resolution dark-mode dashboard displaying 5-axis ODD radar chart, state gauge, camera health matrix, and telemetry cards.
- **CLI Command Group (`src/nearfield360/cli/odd.py`)**:
  - `info`, `evaluate`, `status`, `simulate`, `render`, `audit`.
- **Root App & Release Audit (`src/nearfield360/cli/app.py`, `src/nearfield360/cli/release.py`)**:
  - Registered `odd` command group; release audit updated to 35 groups.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `ODDConfig` defined with strict Pydantic bounds and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Domain models for ODD states, conditions, sensor health, and evaluation reports validate and serialize JSON | `uv run pytest tests/unit/odd/test_odd_models.py` |
| AC-3 | `ODDEvaluator` classifies illumination, precipitation, surface friction, and sensor occlusion with correct composite severity | `uv run pytest tests/unit/odd/test_odd_evaluator.py` |
| AC-4 | `ODDEvaluator` hysteresis state machine transitions cleanly and suppresses rapid jitter / transient spikes | `uv run pytest tests/unit/odd/test_odd_evaluator.py` |
| AC-5 | `ODDSupervisor` adapts vehicle speed limit, scales safety distance headway, and triggers ASIL-D MRM upon ODD boundary breach | `uv run pytest tests/unit/odd/test_odd_supervisor.py` |
| AC-6 | Tactical 1280x720 ODD HUD dashboard visualizer renders 5-axis radar chart, state gauge, and camera matrix to valid PNG artifact | `uv run pytest tests/unit/odd/test_odd_viz.py` |
| AC-7 | Dedicated CLI group `nearfield360 odd` executes `info`, `evaluate`, `status`, `simulate`, `render`, and `audit` | `uv run pytest tests/unit/test_odd_cli.py` |
| AC-8 | Root CLI registers `odd` command group, passing release audit with 35 groups | `uv run nearfield360 release audit` |
| AC-9 | All local CI-parity checks and remote CI workflow runs pass 100% | `pre-commit`, `pytest`, `build` |

### 4. Validation & CI Plan

1. Local checks: `uv lock --check`, `uv run pre-commit run --all-files`, `uv run pytest -q --cov=nearfield360 --cov-report=term-missing`, `uv build`, `uv run twine check dist/*`.
2. End-to-end CLI execution: `nearfield360 odd simulate --scenario heavy_rain_glare --png artifacts/odd_dashboard.png --output artifacts/odd_report.json`.

### 5. Exclusions

- Physical real-time optical spectrometer hardware sensor bus decoding.
- Automotive radar transceiver MMIC firmware reprogramming.

### 6. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 43 dynamic ODD monitor and safe fallback supervisor scope`
2. [x] `feat(config): add ODDConfig schema and default environmental parameters`
3. [x] `test(config): verify ODDConfig defaults, bounds, and environment overrides`
4. [x] `feat(odd): implement ODD domain models, classification enums, and evaluation schemas`
5. [x] `test(odd): verify ODD domain models validation, severity ranking, and serialization`
6. [x] `feat(odd): implement multi-factor environmental and sensor health metrics evaluator`
7. [x] `test(odd): verify ODD metric evaluations across illumination, weather, friction, and occlusion`
8. [x] `feat(odd): implement debounced hysteresis state machine for ODD tier transitions`
9. [x] `test(odd): verify hysteresis state transitions, debouncing, and restoration damping`
10. [x] `feat(odd): implement ODD supervisor with speed governor and ASIL-D MRM fallback interlock`
11. [x] `test(odd): verify supervisor speed governor, headway scaling, and emergency stop triggering`
12. [x] `feat(odd): implement tactical 1280x720 ODD HUD dashboard visualizer`
13. [x] `test(odd): verify tactical ODD visualizer renders valid 1280x720 PNG artifacts`
14. [x] `feat(odd): export public ODD API from package init`
15. [x] `feat(cli): implement nearfield360 odd command group (info, evaluate, status, simulate, render, audit)`
16. [x] `feat(cli): register odd CLI group and update release audit expected count to 35`
17. [x] `test(cli): verify odd CLI command group execution and JSON outputs`
18. [x] `docs(readme): add dynamic ODD supervisory monitor capability and usage commands`
19. [x] `docs(progress): record Phase 43 implementation, Decision Log, and quality gates`
20. [x] `docs(roadmap): mark Phase 43 micro-tasks and acceptance criteria completed`


## Phase 44: UN R157 / UN R160 Data Storage System for Automated Driving (DSSAD) & Event Data Recorder (EDR) for AVP Incident Forensics (Roadmap Item 35)

### 1. Objective & Scope

Establish an automotive-grade Data Storage System for Automated Driving (DSSAD) complying with UN Regulation No. 157 and Event Data Recorder (EDR) adhering to UN Regulation No. 160 / 49 CFR Part 563 for NearField360 automated valet parking operations:

- **Continuous High-Frequency EDR Telemetry Sampling & FIFO Circular Ring Buffer**:
  - High-frequency ($\ge 50\text{ Hz}$) kinematic and chassis state streaming: longitudinal velocity, lateral acceleration, yaw rate, steering angle, accelerator/brake pedal actuation, wheel speeds, gear selection, and 3D vehicle pose $(x, y, z, \text{yaw})$.
  - Pre-trigger buffer ($5.0\text{ s}$ pre-crash) and post-trigger buffer ($2.0\text{ s}$ post-crash) circular FIFO memory management.
  - SOTIF ODD state, safety supervisor status, AEB command, and active hazard list synchronization.
- **UN R157 DSSAD Event Taxonomy & State Transition Logging**:
  - Discrete event types: `SYSTEM_ACTIVATION`, `SYSTEM_DEACTIVATION`, `DRIVER_TAKEOVER_REQUEST`, `MINIMUM_RISK_MANEUVER_INITIATED`, `EMERGENCY_BRAKING_TRIGGERED`, `ODD_BOUNDARY_BREACH`, `SENSOR_FAILURE_OCCLUSION`, `COLLISION_IMPACT_DETECTED`, `SECURITY_INTRUSION_ALERT`, `ACOUSTIC_SIREN_YIELD`.
  - Non-volatile event record metadata: monotonic sequence index, ISO 8601 UTC timestamp, nanosecond timestamp, event severity, triggering subsystem, active fault codes (DTCs), and vehicle coordinate pose.
- **Cryptographic Hash Chaining & Tamper-Proof Audit Trail**:
  - Each recorded DSSAD / EDR block contains a cryptographically chained SHA-256 hash incorporating the previous block's hash, current payload, and an optional HMAC key (`prev_hash || timestamp || payload || signature`).
  - Chain verification engine detecting record deletion, reordering, timestamp alteration, or bit corruption.
- **Crash Freeze & Non-Volatile Memory Emulation**:
  - Automated freeze trigger upon severe impact (accel threshold $> 2.5\text{ g}$ or direct collision flag or safety supervisor emergency stop), locking the pre/post window into an immutable forensic incident record.
  - Multi-incident archival storage with overflow protection and regulatory data retention compliance.
- **Forensic Query, Regulatory Export & ISO 14229 / UDS Diagnostics**:
  - Filter and query stored incident logs by timestamp range, event type, severity, and incident ID.
  - Export formats: standardized JSON regulatory report, CSV time-series telemetry table, and hex-encoded UDS DID (Data Identifier) readout frames (e.g., ISO 14229 Service 0x19 / 0x22).
- **Tactical 1280x720 Forensic HUD Visualizer (`render_dssad_dashboard`)**:
  - Dark-mode multi-panel diagnostic dashboard displaying:
    1. Pre/post crash time-series waveform plots (Speed, Steering Angle, Longitudinal & Lateral Accel, Brake Pressure).
    2. Event sequence timeline with severity-coded badges.
    3. Cryptographic chain integrity status & hash block verification badge.
    4. Vehicle state at impact / trigger summary card (pose, ODD state, AEB status, fault codes).
- **CLI Command Group `nearfield360 dssad`**:
  - Subcommands: `info`, `record`, `trigger`, `query`, `verify`, `export`, `render`, `audit`.
- **Root CLI Integration & Release Readiness Audit**:
  - Register `dssad` command group in `src/nearfield360/cli/app.py`.
  - Update release audit in `src/nearfield360/cli/release.py` from 35 to 36 verified command groups.

### 2. Architectural Blueprint

- **Configuration (`src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `DSSADConfig`: Pydantic schema with sampling frequency, pre/post trigger durations, max retained incidents, impact acceleration threshold, tamper-proof hashing flag, and signing key salt.
- **Domain Models (`src/nearfield360/dssad/models.py`)**:
  - `DSSADEventType`: Event classifications (activation, MRM, collision, ODD breach, intrusion, siren yield, etc.).
  - `EventSeverity`: `INFO`, `WARNING`, `CRITICAL`, `FATAL`.
  - `TelemetrySnapshot`: High-frequency vehicle state (velocity, accel, yaw rate, steering, brake/throttle, pose, ODD state, AEB).
  - `DSSADEventRecord`: Individual event record with monotonic sequence index, UTC timestamp, trigger source, DTCs, and hash pointer.
  - `EDRIncidentRecord`: Complete frozen crash record with pre/post telemetry time series, trigger event, and hash chain manifest.
  - `TamperProofBlock`: Chained cryptographic block with SHA-256 digest and HMAC signature.
  - `ChainVerificationResult`: Result of chain integrity validation (valid flag, checked count, corrupted index, error message).
  - `DSSADReport`: Comprehensive forensic archive report.
- **Circular Ring Buffer & Telemetry Sampler (`src/nearfield360/dssad/buffer.py`)**:
  - `TelemetryRingBuffer`: High-performance fixed-capacity circular FIFO buffer supporting sub-millisecond telemetry ingestion and pre/post window slicing.
- **Cryptographic Hash Chainer & Audit Trail (`src/nearfield360/dssad/crypto.py`)**:
  - `HashChainer`: Computes SHA-256 cumulative block digests with HMAC signatures; verifies unbroken cryptographic sequence.
- **Crash Freeze Manager & Incident Recorder (`src/nearfield360/dssad/recorder.py`)**:
  - `DSSADRecorder`: Coordinates telemetry streaming, continuous event evaluation, impact threshold detection, automatic crash freezing, and non-volatile incident persistence.
- **UDS Diagnostic Exporter & Regulatory Reporter (`src/nearfield360/dssad/exporter.py`)**:
  - `DSSADExporter`: Exports incident records to ISO 14229 UDS DID frames, CSV time-series tables, and UN R157/R160 compliant JSON packages.
- **Tactical 1280x720 Forensic HUD Dashboard Visualizer (`src/nearfield360/dssad/viz.py`)**:
  - `render_dssad_dashboard`: High-resolution dark-mode diagnostic dashboard with telemetry waveforms, event timeline, and chain integrity certification.
- **CLI Command Group (`src/nearfield360/cli/dssad.py`)**:
  - `info`, `record`, `trigger`, `query`, `verify`, `export`, `render`, `audit`.
- **Root App & Release Audit (`src/nearfield360/cli/app.py`, `src/nearfield360/cli/release.py`)**:
  - Registered `dssad` command group; release audit updated to 36 groups.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `DSSADConfig` defined with strict Pydantic bounds and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Domain models for DSSAD events, EDR records, telemetry snapshots, and forensic reports validate and serialize JSON | `uv run pytest tests/unit/dssad/test_dssad_models.py` |
| AC-3 | High-frequency FIFO circular ring buffer maintains continuous telemetry and slices pre-trigger (-5.0s) and post-trigger (+2.0s) windows accurately | `uv run pytest tests/unit/dssad/test_buffer.py` |
| AC-4 | Cryptographic SHA-256 hash chaining validates record sequence continuity and detects tampering or bit-flip corruption | `uv run pytest tests/unit/dssad/test_crypto.py` |
| AC-5 | Crash freeze manager locks incident records upon impact acceleration, ASIL-D MRM, SOTIF ODD breach, or CSMS alerts | `uv run pytest tests/unit/dssad/test_recorder.py` |
| AC-6 | UDS ISO 14229 diagnostic exporter generates standardized DID readout frames, CSV time-series, and regulatory JSON archives | `uv run pytest tests/unit/dssad/test_exporter.py` |
| AC-7 | Tactical 1280x720 forensic HUD visualizer renders synchronized pre/post crash telemetry waveforms, event timeline, and chain integrity badge to valid PNG | `uv run pytest tests/unit/dssad/test_dssad_viz.py` |
| AC-8 | Dedicated CLI group `nearfield360 dssad` executes `info`, `record`, `trigger`, `query`, `verify`, `export`, `render`, and `audit` | `uv run pytest tests/unit/test_dssad_cli.py` |
| AC-9 | Root CLI registers `dssad` command group, passing release audit with 36 groups | `uv run nearfield360 release audit` |
| AC-10 | All local CI-parity checks and remote CI workflow runs pass 100% | `pre-commit`, `pytest`, `build` |

### 4. Validation & CI Plan

1. Local checks: `uv lock --check`, `uv run pre-commit run --all-files`, `uv run pytest -q --cov=nearfield360 --cov-report=term-missing`, `uv build`, `uv run twine check dist/*`.
2. End-to-end CLI execution: `nearfield360 dssad trigger --event COLLISION_IMPACT_DETECTED --png artifacts/dssad_dashboard.png --output artifacts/dssad_incident.json`.

### 5. Exclusions

- High-G physical pyro-switch fuse actuation for lithium battery physical pyrotechnic disconnect.
- Mil-spec radiation-hardened EEPROM physical silicon controller drivers.

### 6. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 44 UN R157 DSSAD and UN R160 EDR incident forensics scope`
2. [x] `feat(config): add DSSADConfig schema and default recording parameters`
3. [x] `test(config): verify DSSADConfig defaults, validation bounds, and environment overrides`
4. [x] `feat(dssad): implement DSSAD and EDR domain models, event taxonomy, and telemetry schemas`
5. [x] `test(dssad): verify DSSAD domain models serialization, validation, and JSON schema integrity`
6. [x] `feat(dssad): implement continuous circular ring buffer with pre/post trigger window slicing`
7. [x] `test(dssad): verify circular ring buffer capacity, FIFO rollover, and pre/post trigger window extraction`
8. [x] `feat(dssad): implement cryptographic SHA-256 hash chaining and tamper-evident audit trail engine`
9. [x] `test(dssad): verify cryptographic chain integrity, tamper detection, and hash validation`
10. [x] `feat(dssad): implement crash freeze manager and incident recorder with multi-source trigger interlocks`
11. [x] `test(dssad): verify crash freeze manager, trigger dispatch, and non-volatile incident persistence`
12. [x] `feat(dssad): implement UDS ISO 14229 diagnostic service exporter and regulatory report generator`
13. [x] `test(dssad): verify UDS diagnostic readouts, CSV telemetry, and regulatory JSON exports`
14. [x] `feat(dssad): implement tactical 1280x720 forensic HUD visualizer (render_dssad_dashboard)`
15. [x] `test(dssad): verify forensic visualizer renders valid 1280x720 PNG artifacts with telemetry waveforms`
16. [x] `feat(dssad): export public DSSAD API from package init`
17. [x] `feat(cli): implement nearfield360 dssad command group (info, record, trigger, query, verify, export, render, audit)`
18. [x] `feat(cli): register dssad command group and update release audit expected count to 36`
19. [x] `test(cli): verify dssad CLI command group execution, subcommands, and exit codes`
20. [x] `docs(readme): add DSSAD & EDR regulatory forensics capability and usage commands`
21. [x] `docs(progress): record Phase 44 implementation, Decision Log, and quality gates`
22. [x] `docs(roadmap): mark Phase 44 micro-tasks and acceptance criteria completed`


## Phase 45: CCC Digital Key 3.0, UWB & BLE Distance-Bounding Secure Handover & Proximity Access Interlock (Roadmap Item 36)

### 1. Objective & Scope

Establish an automotive-grade Car Connectivity Consortium (CCC) Digital Key Release 3.0, Ultra-Wideband (UWB) IEEE 802.15.4z Scrambled Timestamp Sequence (STS) distance-bounding, Bluetooth Low Energy (BLE) channel sounding/RSSI proximity zoning, and ISO 23374 Type 1/2/3 automated valet parking (AVP) secure drop-off/pick-up handover safety interlock subsystem for NearField360:

- **CCC Digital Key 3.0 Cryptographic Token & Delegation Protocol**:
  - Secure Element (SE) device-to-vehicle mutual authentication using ECDSA P-256 / Ed25519 signatures, ephemeral session keys, and transaction MAC verification.
  - Granular delegation tokens for autonomous valet parking (`AVP_OPERATE`, `CABIN_LOCK`, `TRUNK_ACCESS`, `IMMOBILIZER_OVERRIDE`) with cryptographic expiration, rolling sequence nonces, and geographic bounding constraints.
- **IEEE 802.15.4z UWB STS Distance Bounding & Anti-Relay Defense**:
  - Cryptographic Scrambled Timestamp Sequence (STS) two-way ranging (TWR) preventing relay attacks (distance-reduction / packet delay manipulation).
  - Time-of-Flight (ToF) physical layer consistency validation: bounds checks, signal quality indices (RSSI, First Path Power, channel impulse response metrics), and tamper detection flags.
- **Multi-Anchor 3D UWB Multilateration & Angle-of-Arrival (AoA) Solver**:
  - Spatial positioning engine solving 3D vehicle coordinates $(x, y, z)$ from $\ge 4$ distributed transceivers (Front-Left, Front-Right, Rear-Left, Rear-Right, B-Pillar anchors).
  - Dual-antenna phase difference / AoA calculation for azimuth and elevation tracking of approaching smart devices.
- **BLE Channel Sounding & Proximity Zoning**:
  - RSSI / channel sounding distance estimator with Kalman/exponential filtering.
  - Coarse proximity zone classification: `OUT_OF_RANGE` ($> 20\text{ m}$), `FAR` ($8\text{--}20\text{ m}$), `NEAR` ($3\text{--}8\text{ m}$), `IMMEDIATE` ($1.5\text{--}3\text{ m}$), `TOUCH` ($< 1.5\text{ m}$), and `INTERIOR` (inside cabin polygon).
- **Proximity Safety Interlock & AVP Handover State Machine**:
  - Proximity safety supervisor commanding immediate vehicle standstill/halt if an unauthorized or approaching pedestrian/device is detected within the critical danger zone ($< 1.5\text{ m}$) during autonomous maneuvering.
  - Drop-off delegation protocol: transitions vehicle from manual driving to AVP autonomous mode upon verified driver exit, cabin locking, and cryptographic key handover.
  - Pick-up takeover protocol: transitions vehicle from AVP standstill hold to manual control once authenticated owner is confirmed seated inside the vehicle cabin.
- **Tactical 1280x720 Digital Key HUD Visualizer (`render_digitalkey_dashboard`)**:
  - Dark-mode multi-panel diagnostic dashboard displaying:
    1. Top-down vehicle footprint with UWB anchor nodes, concentric proximity zones, and tracked key fob / phone position with uncertainty ellipses.
    2. Real-time distance, AoA azimuth/elevation waveforms, and STS verification status.
    3. CCC Digital Key cryptographic token status, delegation permissions, and certificate chain.
    4. Proximity safety interlock status, vehicle handover state machine, and cabin interior occupancy interlock.
- **CLI Command Group `nearfield360 digitalkey`**:
  - Subcommands: `info`, `pair`, `authenticate`, `range`, `interlock`, `handover`, `render`, `audit`.
- **Root CLI Integration & Release Readiness Audit**:
  - Register `digitalkey` command group in `src/nearfield360/cli/app.py`.
  - Update release audit in `src/nearfield360/cli/release.py` from 36 to 37 verified command groups.

### 2. Architectural Blueprint

- **Configuration (`src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `DigitalKeyConfig`: Pydantic schema with anchor positions, STS key salts, range thresholds (interior, touch, immediate, near, far), relay detection thresholds, and session timeouts.
- **Domain Models (`src/nearfield360/digitalkey/models.py`)**:
  - `ProximityZone`: `OUT_OF_RANGE`, `FAR`, `NEAR`, `IMMEDIATE`, `TOUCH`, `INTERIOR`.
  - `HandoverState`: `DISCONNECTED`, `PAIRED`, `AUTHENTICATED`, `APPROACHING`, `AVP_DELEGATED`, `PICKUP_READY`, `TAKEOVER_IN_PROGRESS`, `MANUAL_CONTROL`.
  - `UWBAnchor`: Transceiver ID, 3D coordinate $(x, y, z)$, channel, antenna configuration.
  - `UWBRangeMeasurement`: Distance, timestamp, STS valid flag, signal-to-noise ratio, first path power, AoA azimuth/elevation.
  - `CCCDelegationToken`: Token ID, vehicle VIN, user ID, granted scopes, validity window, digital signature, nonce.
  - `ProximityInterlockDecision`: Active interlock flag, standstill command, detected distance, target zone, risk severity.
  - `DigitalKeyReport`: Full telemetry and diagnostic audit report.
- **UWB STS Distance Bounding & Anti-Relay Engine (`src/nearfield360/digitalkey/uwb.py`)**:
  - `UWBEngine`: Verifies IEEE 802.15.4z STS cryptographic integrity, validates ToF physics, and detects distance reduction attacks.
- **3D Spatial Multilateration & AoA Solver (`src/nearfield360/digitalkey/solver.py`)**:
  - `MultilaterationSolver`: Least-squares / spherical intersection solver resolving 3D device coordinates and AoA orientation from anchor measurements.
- **BLE RSSI Distance Estimator & Zoning (`src/nearfield360/digitalkey/ble.py`)**:
  - `BLEProximityEstimator`: Filters RSSI, estimates path loss distance, and manages zone hysteresis.
- **CCC Token Manager & Cryptographic Verifier (`src/nearfield360/digitalkey/crypto.py`)**:
  - `DigitalKeyCrypto`: Validates CCC Digital Key signatures, delegation scopes, session HMACs, and replay attack prevention nonces.
- **Proximity Safety Interlock & Handover Manager (`src/nearfield360/digitalkey/interlock.py`)**:
  - `HandoverSupervisor`: Coordinates vehicle-driver delegation at drop-off, proximity safety standstill interlocks during AVP transit, and manual takeover at pick-up.
- **Tactical 1280x720 Visualizer (`src/nearfield360/digitalkey/viz.py`)**:
  - `render_digitalkey_dashboard`: High-resolution diagnostic HUD displaying spatial anchor layout, device tracks, cryptographic health, and handover state machine.
- **CLI Command Group (`src/nearfield360/cli/digitalkey.py`)**:
  - CLI subcommands: `info`, `pair`, `authenticate`, `range`, `interlock`, `handover`, `render`, `audit`.
- **Root App & Release Audit (`src/nearfield360/cli/app.py`, `src/nearfield360/cli/release.py`)**:
  - Register `digitalkey` command group; release audit updated to 37 groups.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `DigitalKeyConfig` defined with strict Pydantic bounds and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Domain models for CCC Digital Key, UWB ranging, delegation tokens, and interlock decisions validate and serialize JSON | `uv run pytest tests/unit/digitalkey/test_digitalkey_models.py` |
| AC-3 | UWB STS distance-bounding engine computes two-way ranging and detects relay distance-reduction / delay attacks | `uv run pytest tests/unit/digitalkey/test_uwb.py` |
| AC-4 | 3D multilateration solver computes mobile device coordinates and AoA azimuth/elevation from $\ge 4$ vehicle anchors | `uv run pytest tests/unit/digitalkey/test_solver.py` |
| AC-5 | BLE proximity estimator categorizes spatial zones with debounced hysteresis and filters noisy RSSI signals | `uv run pytest tests/unit/digitalkey/test_ble.py` |
| AC-6 | CCC Digital Key cryptographic engine validates ECDSA/HMAC signatures, delegation scopes, and replay nonces | `uv run pytest tests/unit/digitalkey/test_digitalkey_crypto.py` |
| AC-7 | Handover supervisor enforces drop-off delegation, standstill safety interlocks for near pedestrians, and pick-up takeover sequencing | `uv run pytest tests/unit/digitalkey/test_interlock.py` |
| AC-8 | Tactical 1280x720 visualizer renders spatial anchor layout, device track, concentric zones, and handover state machine to valid PNG | `uv run pytest tests/unit/digitalkey/test_digitalkey_viz.py` |
| AC-9 | Dedicated CLI command group `nearfield360 digitalkey` executes `info`, `pair`, `authenticate`, `range`, `interlock`, `handover`, `render`, and `audit` | `uv run pytest tests/unit/test_digitalkey_cli.py` |
| AC-10 | Root CLI registers `digitalkey` command group, passing release audit with 37 groups | `uv run nearfield360 release audit` |
| AC-11 | All local CI-parity checks and remote CI workflow runs pass 100% | `pre-commit`, `pytest`, `build` |

### 4. Validation & CI Plan

1. Local checks: `uv lock --check`, `uv run pre-commit run --all-files`, `uv run pytest -q --cov=nearfield360 --cov-report=term-missing`, `uv build`, `uv run twine check dist/*`.
2. End-to-end CLI execution: `nearfield360 digitalkey range --png artifacts/digitalkey_dashboard.png --output artifacts/digitalkey_report.json`.

### 5. Exclusions

- Proprietary Apple/Google NFC Wallet SE secure enclave proprietary private keys.
- Direct microwave 6.5 GHz / 8.0 GHz RF silicon physical layer transceiver firmware flashing.

### 6. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 45 CCC Digital Key 3.0 UWB and proximity interlock scope`
2. [x] `feat(config): add DigitalKeyConfig schema and default ranging parameters`
3. [x] `test(config): verify DigitalKeyConfig defaults, validation bounds, and environment overrides`
4. [x] `feat(digitalkey): implement CCC Digital Key domain models, ranging enums, and delegation schemas`
5. [x] `test(digitalkey): verify DigitalKey domain models validation, serialization, and JSON schema integrity`
6. [x] `feat(digitalkey): implement UWB IEEE 802.15.4z STS distance bounding and anti-relay verification engine`
7. [x] `test(digitalkey): verify UWB distance bounding, ToF consistency, and anti-relay attack detection`
8. [x] `feat(digitalkey): implement 3D UWB multilateration anchor solver and AoA spatial tracking`
9. [x] `test(digitalkey): verify anchor multilateration solver, AoA azimuth/elevation, and positioning accuracy`
10. [x] `feat(digitalkey): implement BLE proximity zone classifier and RSSI distance estimator`
11. [x] `test(digitalkey): verify BLE proximity zoning, RSSI filtering, and zone transitions`
12. [x] `feat(digitalkey): implement CCC Digital Key cryptographic token manager and delegation validator`
13. [x] `test(digitalkey): verify digital key signature verification, delegation expiration, and scope checks`
14. [x] `feat(digitalkey): implement proximity safety interlock state machine and AVP handover supervisor`
15. [x] `test(digitalkey): verify proximity interlock emergency halt, takeover request, and safe handover sequencing`
16. [x] `feat(digitalkey): implement tactical 1280x720 Digital Key HUD visualizer (render_digitalkey_dashboard)`
17. [x] `test(digitalkey): verify tactical digital key visualizer renders valid 1280x720 PNG artifacts`
18. [x] `feat(digitalkey): export public Digital Key API from package init`
19. [x] `feat(cli): implement nearfield360 digitalkey command group (info, pair, authenticate, range, interlock, handover, render, audit)`
20. [x] `feat(cli): register digitalkey command group and update release audit expected count to 37`
21. [x] `test(cli): verify digitalkey CLI command group execution, subcommands, and exit codes`
22. [x] `docs(readme): add CCC Digital Key 3.0 & UWB proximity interlock capability and usage commands`
23. [x] `docs(progress): record Phase 45 implementation, Decision Log, and quality gates`
24. [x] `docs(roadmap): mark Phase 45 micro-tasks and acceptance criteria completed`


## Phase 46: SAE J2954 Wireless Power Transfer (WPT), High-Precision Magnetic Resonance Alignment, Foreign Object Detection (FOD) & Autonomous Inductive Docking (Roadmap Item 37)

### 1. Objective & Scope

Establish an automotive-grade SAE J2954 Wireless Power Transfer (WPT) subsystem for NearField360 automated valet parking operations, supporting magnetic resonance coil alignment, Foreign Object Debris (FOD) detection, Living Object Detection (LOD), electrical transfer efficiency modeling, and closed-loop autonomous micro-docking inching control:

- **SAE J2954 Standard Power & Z-Classes**:
  - Power Classes: WPT1 ($3.7\text{ kW}$), WPT2 ($7.7\text{ kW}$), WPT3 ($11.0\text{ kW}$), WPT4 ($22.0\text{ kW}$).
  - Z-Classes (Ground-to-vehicle air gap): $Z_1$ ($100-150\text{ mm}$), $Z_2$ ($140-210\text{ mm}$), $Z_3$ ($170-250\text{ mm}$).
  - Operational frequency: nominal $85\text{ kHz}$ resonant band ($81.38-90.00\text{ kHz}$).
  - Alignment tolerance box: Lateral $\Delta y \le \pm 75\text{ mm}$, Longitudinal $\Delta x \le \pm 100\text{ mm}$, Heading $|\Delta \theta| \le 3.0^\circ$.
- **Magnetic Beacon Low-Frequency Positioning (LFP) Differential Sensing**:
  - Primary Ground Assembly (GA) pad emits low-frequency positioning pulse pings.
  - Secondary Vehicle Assembly (VA) coil differential sensing array computes millimeter-precision relative spatial offset $(\Delta x, \Delta y, \Delta z, \Delta \theta)$.
- **Foreign Object Debris (FOD) & Living Object Detection (LOD) Safety Interlocks**:
  - Resonant frequency detuning ($\Delta f_0 > 1.5\text{ kHz}$) and quality factor degradation ($\Delta Q > 15\%$) tracking detecting metallic foreign objects (coins, cans, foil) heating up via eddy currents.
  - Living Object Detection (LOD / LOP): Underbody perimeter obstacle detection detecting living entities under the chassis.
  - Fail-safe safety interlock disabling magnetic field energization immediately upon FOD/LOD trip.
- **Coil Coupling ($k$-factor) & Electrical Transfer Efficiency Model**:
  - Mutual inductance $M$ and coupling factor $k = \frac{M}{\sqrt{L_1 L_2}} \in [0.08, 0.35]$.
  - DC-to-DC coil transfer efficiency model $\eta(k, Q_1, Q_2, \Delta r, \Delta z)$ achieving $> 85\%$ target efficiency.
  - Dynamic power ramp governor scaling charging power up to nominal WPT3 ($11\text{ kW}$) when centered ($\Delta r \le 30\text{ mm}$) and throttling down when misaligned.
- **Autonomous Micro-Docking Inching Controller**:
  - Closed-loop creeping / inching controller ($v \le 0.10\text{ m/s}$) with Ackermann steering corrections ($\Delta \delta$) to bring vehicle pad from initial approach into target center ($\Delta r \le 30\text{ mm}, |\Delta \theta| \le 1.0^\circ$).
- **Tactical 1280x720 WPT HUD Dashboard Visualizer (`render_wpt_dashboard`)**:
  - 4-panel dark-mode diagnostic canvas:
    1. Magnetic flux heatmap and SAE J2954 alignment bullseye (GA/VA coil outlines, live alignment crosshairs).
    2. Resonant frequency ($85\text{ kHz}$) and Q-factor resonance curves (nominal vs FOD detuned).
    3. Electrical power transfer efficiency gauge (coupling $k$, power kW, efficiency $\eta\%$, Z-gap mm).
    4. FOD/LOD perimeter safety status and interlock command card.
- **CLI Command Group `nearfield360 wpt`**:
  - Subcommands: `info`, `ping`, `align`, `fod`, `dock`, `efficiency`, `render`, `audit`.
- **Root CLI Integration & Release Audit**:
  - Register `wpt` command group in `src/nearfield360/cli/app.py`.
  - Update release audit in `src/nearfield360/cli/release.py` from 37 to 38 verified command groups.

### 2. Architectural Blueprint

- **Configuration (`src/nearfield360/config.py`, `configs/default.yaml`)**:
  - `WPTConfig`: Pydantic schema with nominal frequency, max power, alignment bounds, FOD Q-factor threshold, inching speed, and Z-class limits.
- **Domain Models (`src/nearfield360/wpt/models.py`)**:
  - `WPTPowerClass`: `WPT1`, `WPT2`, `WPT3`, `WPT4`.
  - `WPTZClass`: `Z1`, `Z2`, `Z3`.
  - `WPTAlignmentStatus`: `OUT_OF_RANGE`, `APPROACHING`, `ALIGNED`, `MISALIGNED`, `DOCKED`.
  - `WPTInterlockState`: `NORMAL`, `FOD_FAULT`, `LOD_FAULT`, `EMERGENCY_SHUTDOWN`.
  - `CoilGeometry`: Length, width, turns, self-inductance ($L$).
  - `CoilOffset3D`: $\Delta x\text{ (mm)}, \Delta y\text{ (mm)}, \Delta z\text{ (mm)}, \Delta \theta\text{ (deg)}$, radial offset $\Delta r\text{ (mm)}$, alignment status.
  - `FODStatus`: Metallic debris detected flag, frequency shift $\Delta f_0$, Q-factor drop $\Delta Q$, living object detected flag.
  - `WPTEfficiencyReport`: Coupling factor $k$, efficiency $\eta$, transfer power kW, loss kW.
  - `WPTDockingStep`: Step index, vehicle pose $(x, y, \theta)$, steering angle $\delta$, inching velocity $v$, coil offset, docked flag.
  - `WPTReport`: Full diagnostic audit report.
- **Magnetic Beacon Differential Sensing Engine (`src/nearfield360/wpt/beacon.py`)**:
  - `MagneticBeaconEstimator`: Converts differential coil array induced voltages into estimated spatial offsets $(\Delta x, \Delta y, \Delta z, \Delta \theta)$.
- **FOD & LOD Safety Interlock Engine (`src/nearfield360/wpt/fod.py`)**:
  - `FODDetector`: Evaluates circuit resonance metrics ($f_0, Q$) against nominal baselines, assesses underbody living entity sensors, and enforces hard power shutoff.
- **Coupling & Electrical Efficiency Model (`src/nearfield360/wpt/efficiency.py`)**:
  - `WPTEfficiencyModel`: Computes mutual inductance, coupling coefficient $k$, DC transfer efficiency $\eta$, and power throttling curves.
- **Autonomous Inching Controller (`src/nearfield360/wpt/controller.py`)**:
  - `WPTInchingController`: Closed-loop micro-docking controller commanding low-speed creeping and steering trim to achieve SAE J2954 docking.
- **Tactical 1280x720 HUD Dashboard Visualizer (`src/nearfield360/wpt/viz.py`)**:
  - `render_wpt_dashboard`: Dark-mode HUD displaying flux heatmap, resonance spectrum, power efficiency, and safety status.
- **CLI Command Group (`src/nearfield360/cli/wpt.py`)**:
  - `info`, `ping`, `align`, `fod`, `dock`, `efficiency`, `render`, `audit`.
- **Root App & Release Audit (`src/nearfield360/cli/app.py`, `src/nearfield360/cli/release.py`)**:
  - Registered `wpt` command group; release audit updated to 38 groups.

### 3. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `WPTConfig` defined with strict Pydantic bounds and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Domain models for SAE J2954 WPT, coil offsets, FOD/LOD status, and docking steps validate and serialize JSON | `uv run pytest tests/unit/wpt/test_wpt_models.py` |
| AC-3 | Magnetic beacon estimator computes millimeter-accurate coil offset $(\Delta x, \Delta y, \Delta z, \Delta \theta)$ from differential sensor voltages | `uv run pytest tests/unit/wpt/test_beacon.py` |
| AC-4 | Resonant FOD engine detects metallic foreign objects via frequency/Q shifts and LOD trips emergency field shutoff | `uv run pytest tests/unit/wpt/test_fod.py` |
| AC-5 | Coupling model computes $k$-factor and electrical transfer efficiency $\eta > 85\%$ within SAE J2954 tolerance box | `uv run pytest tests/unit/wpt/test_efficiency.py` |
| AC-6 | Micro-docking inching controller converges from initial offset to aligned docked target ($\Delta r \le 30\text{ mm}$) | `uv run pytest tests/unit/wpt/test_controller.py` |
| AC-7 | Tactical 1280x720 visualizer renders magnetic flux heatmap, resonance curves, efficiency gauge, and safety card to valid PNG | `uv run pytest tests/unit/wpt/test_wpt_viz.py` |
| AC-8 | Dedicated CLI command group `nearfield360 wpt` executes `info`, `ping`, `align`, `fod`, `dock`, `efficiency`, `render`, and `audit` | `uv run pytest tests/unit/test_wpt_cli.py` |
| AC-9 | Root CLI registers `wpt` command group, passing release audit with 38 groups | `uv run nearfield360 release audit` |
| AC-10 | All local CI-parity checks and remote CI workflow runs pass 100% | `pre-commit`, `pytest`, `build` |

### 4. Validation & CI Plan

1. Local checks: `uv lock --check`, `uv run pre-commit run --all-files`, `uv run pytest -q --cov=nearfield360 --cov-report=term-missing`, `uv build`, `uv run twine check dist/*`.
2. End-to-end CLI execution: `nearfield360 wpt dock --png artifacts/wpt_dashboard.png --output artifacts/wpt_report.json`.

### 5. Exclusions

- High-voltage 800V DC-DC silicon carbide (SiC) MOSFET gate driver switching transients.
- Physical hydraulic air suspension dynamic height leveling actuators.

### 6. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 46 SAE J2954 WPT and autonomous inductive docking scope`
2. [x] `feat(config): add WPTConfig schema and default inductive charging parameters`
3. [x] `test(config): verify WPTConfig defaults, validation bounds, and environment overrides`
4. [x] `feat(wpt): implement SAE J2954 WPT domain models, power classes, and alignment schemas`
5. [x] `test(wpt): verify WPT domain models validation, serialization, and JSON schema integrity`
6. [x] `feat(wpt): implement magnetic beacon differential sensing and coil offset estimator`
7. [x] `test(wpt): verify magnetic coil differential sensing and relative offset estimation`
8. [x] `feat(wpt): implement resonant frequency detuning FOD and living object detection LOD engine`
9. [x] `test(wpt): verify FOD metal detuning, Q-factor degradation, and LOD interlock tripping`
10. [x] `feat(wpt): implement coil coupling factor k and electrical transfer efficiency model`
11. [x] `test(wpt): verify coupling factor calculation, efficiency curves, and power throttling`
12. [x] `feat(wpt): implement closed-loop autonomous micro-docking inching controller`
13. [x] `test(wpt): verify micro-docking inching controller, Ackermann steering corrections, and docking success`
14. [x] `feat(wpt): implement tactical 1280x720 WPT HUD visualizer (render_wpt_dashboard)`
15. [x] `test(wpt): verify tactical WPT visualizer renders valid 1280x720 PNG artifacts`
16. [x] `feat(wpt): export public WPT API from package init`
17. [x] `feat(cli): implement nearfield360 wpt command group (info, ping, align, fod, dock, efficiency, render, audit)`
18. [x] `feat(cli): register wpt command group and update release audit expected count to 38`
19. [x] `test(cli): verify wpt CLI command group execution, subcommands, and exit codes`
20. [x] `docs(readme): add SAE J2954 WPT inductive docking capability and usage commands`
21. [x] `docs(progress): record Phase 46 implementation, Decision Log, and quality gates`
22. [x] `docs(roadmap): mark Phase 46 micro-tasks and acceptance criteria completed`


## Phase 47: Automated Vehicle Condition Inspection, 360° Optical Damage Assessment, Tire Tread Profiling & Liability Handover Audit (Roadmap Item 38)

### 1. Objective & Scope

Establish an automotive-grade automated vehicle condition inspection, 360° surround fisheye optical damage assessment, tire tread profiling, glass integrity verification, and cryptographically signed pre/post AVP liability handover certificate subsystem for NearField360:

- **360° Surround Fisheye Optical Damage Assessment (`nearfield360.inspection.optical`)**:
  - Four-camera surround views (`FV`, `RV`, `MVL`, `MVR`) surface scratch, dent, paint chip, and panel misalignment detection using multi-scale gradient anomaly detection.
  - Anomaly classification: type (`SCRATCH`, `DENT`, `PAINT_CHIP`, `GLASS_CRACK`, `PANEL_MISALIGNMENT`), severity (`NEGLIGIBLE`, `MINOR`, `MODERATE`, `SEVERE`, `CRITICAL`), normalized bounding boxes, and surface location estimation.
- **Tire Tread Profiling & Cold TPMS Pressure Analyzer (`nearfield360.inspection.tires`)**:
  - 4-wheel multi-groove tread depth analysis (inner rib, center rib, outer rib).
  - Wear asymmetry detection identifying camber/toe suspension misalignment and under/over-inflation.
  - Tire health classification against legal safety limits ($1.6\text{ mm}$ minimum, $3.0\text{ mm}$ recommended) and cold TPMS pressure tolerances ($2.4\text{ bar} \pm 0.25\text{ bar}$).
- **Windshield & Window Glass Integrity Inspection (`nearfield360.inspection.glass`)**:
  - ECE R43 compliant optical clarity, chip count, radial fissure detection, and optical transmittance assessment ($\ge 70\%$ legal minimum).
- **Cryptographic Liability Handover Certificate Manager (`nearfield360.inspection.certificate`)**:
  - Canonical JSON serialization of `VehicleConditionSnapshot` with SHA-256 payload digest and HMAC-SHA256 authentication.
  - Automated pre-dropoff vs post-pickup condition differential analysis: isolates new damage introduced during autonomous valet parking with deterministic liability verdict (`NO_NEW_DAMAGE`, `PRE_EXISTING_DOCUMENTED`, `NEW_DAMAGE_DETECTED`, `DISPUTE_REQUIRES_REVIEW`).
- **Tactical 1280x720 HUD Inspection Dashboard Visualizer (`nearfield360.inspection.viz`)**:
  - 4-panel dark-mode diagnostic canvas:
    1. 360° Vehicle Silhouette with Damage Hot-Spot Overlays and Severity Indicators.
    2. 4-Corner Tire Tread Depth & Cold TPMS Pressure Status Cards.
    3. ECE R43 Windshield & Window Glass Clarity Radar.
    4. Cryptographic Liability Handover Certificate Card with SHA-256 Digest and HMAC Signature Badge.
- **CLI Command Group `nearfield360 inspect` (`nearfield360.cli.inspect`)**:
  - Subcommands: `info`, `scan`, `tire`, `glass`, `certificate`, `compare`, `render`, `audit`.
  - Expand release audit from 38 to 39 registered command groups.

### 2. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `InspectionConfig` defined with Pydantic validation and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Pydantic domain models for optical anomalies, tire telemetry, glass integrity, and liability certificates | `uv run pytest tests/unit/inspection/test_inspection_models.py` |
| AC-3 | `OpticalDamageDetector` detects scratches, dents, paint chips, and classifies severity from multi-view inputs | `uv run pytest tests/unit/inspection/test_optical.py` |
| AC-4 | `TireProfiler` evaluates 4-corner multi-groove tread depth, asymmetric shoulder wear, and TPMS pressure limits | `uv run pytest tests/unit/inspection/test_tires.py` |
| AC-5 | `GlassIntegrityAnalyzer` evaluates ECE R43 compliance, crack lengths, chips, and optical transmittance | `uv run pytest tests/unit/inspection/test_glass.py` |
| AC-6 | `LiabilityCertificateManager` generates cryptographically signed certificates and compares pre/post snapshots | `uv run pytest tests/unit/inspection/test_certificate.py` |
| AC-7 | Tactical 1280x720 inspection HUD visualizer renders valid PNG dashboard artifacts with 4 diagnostic panels | `uv run pytest tests/unit/inspection/test_inspection_viz.py` |
| AC-8 | Dedicated CLI command group `nearfield360 inspect` executes all subcommands with JSON and artifact export | `uv run pytest tests/unit/test_inspect_cli.py` |
| AC-9 | Root CLI registers `inspect` command group, passing release audit with 39 verified command groups | `uv run nearfield360 release audit` |
| AC-10 | Full test suite passes with zero failures, 100% green CI parity locally and remotely, clean Ruff, and clean Mypy | `uv run pre-commit run --all-files`, remote CI green |

### 3. Validation Plan

1. Local unit test coverage: `tests/unit/inspection/` and `tests/unit/test_inspect_cli.py` maintaining $\ge 85.0\%$ coverage.
2. CLI verification: execute all 8 subcommands of `nearfield360 inspect` with `--json` and `--output`.
3. Strict static analysis: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`.
4. Release audit verification: `uv run nearfield360 release audit` passing with exactly 39 groups.
5. Full repository test suite: `uv run pytest -q`.
6. Remote GitHub Actions CI parity: verify 100% green status across all 6 runner matrix jobs.

### 4. Exclusions

- Ultrasonic non-destructive thickness testing of internal sheet metal alloys.
- Chemical spectrometer analysis of motor oil or brake fluid contaminants.

### 5. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 47 vehicle condition inspection and damage audit scope`
2. [x] `feat(config): add InspectionConfig schema and default inspection parameters`
3. [x] `test(config): verify InspectionConfig defaults, validation bounds, and overrides`
4. [x] `feat(inspection): implement domain models, damage enums, and certificate schemas`
5. [x] `test(inspection): verify inspection domain models validation, serialization, and JSON schemas`
6. [x] `feat(inspection): implement 360-degree optical surface damage and anomaly detector`
7. [x] `test(inspection): verify optical scratch, dent, chip detection, and severity scoring`
8. [x] `feat(inspection): implement 4-wheel tire tread depth profiling and TPMS pressure analyzer`
9. [x] `test(inspection): verify tire tread depth, shoulder wear asymmetry, and pressure faults`
10. [x] `feat(inspection): implement windshield and window glass integrity analyzer (ECE R43)`
11. [x] `test(inspection): verify glass crack detection, chip count, and transmittance assessment`
12. [x] `feat(inspection): implement cryptographically signed liability certificate manager`
13. [x] `test(inspection): verify certificate signing, HMAC verification, and pre/post comparison`
14. [x] `feat(inspection): implement tactical 1280x720 inspection HUD visualizer (render_inspection_dashboard)`
15. [x] `test(inspection): verify tactical inspection visualizer renders valid 1280x720 PNG artifacts`
16. [x] `feat(inspection): export public inspection API from package init`
17. [x] `feat(cli): implement nearfield360 inspect command group (info, scan, tire, glass, certificate, compare, render, audit)`
18. [x] `feat(cli): register inspect command group and update release audit expected count to 39`
19. [x] `test(cli): verify inspect CLI command group execution, subcommands, and exit codes`
20. [x] `docs(readme): add vehicle condition inspection capability and CLI usage commands`
21. [x] `docs(progress): record Phase 47 implementation, Decision Log, and quality gates`
22. [x] `docs(roadmap): mark Phase 47 micro-tasks and acceptance criteria completed`

## Phase 48: High-Definition (HD) Map Vector Tile Generation, Lanelet2 / OpenDRIVE Topology & Fisheye Feature-Map Localization (Roadmap Item 39)

### 1. Objective & Scope

Establish an automotive-grade High-Definition (HD) vector map generator, metric spatial tiling, Lanelet2 / OpenDRIVE topological graph exporter, and multi-hypothesis particle filter / Monte Carlo Localizer (MCL) fusing 4-camera fisheye semantic observations with vehicle odometry for GPS-denied autonomous valet parking facilities:

- **HD Map Vector Primitives & Domain Schemas (`nearfield360.hdmap.models`)**:
  - Geometric primitives: 2D points, polylines, bounding boxes, and metric polygon boundaries.
  - Semantic map entities: `Lanelet` (left boundary, right boundary, centerline, direction, speed limit), `ParkingSpaceFeature` (slot ID, bounding polygon, entry heading, slot type), `ObstacleZone` (pillars, walls, curbs).
  - Spatial indexing containers: `MapTile` with metric coordinate bounds `[x_min, y_min, x_max, y_max]` and spatial tile IDs.
  - Localization state models: `PoseHypothesis` (x, y, theta, weight), `ParticleCloud`, and `LocalizationState` (estimated pose, covariance matrix, uncertainty ellipse, convergence status).
- **BEV Raster Vectorizer & Topology Generator (`nearfield360.hdmap.vectorizer`)**:
  - Automated contour tracing and Douglas-Peucker polyline simplification of near-field bird's-eye-view (BEV) semantic rasters into metric lane boundaries and curb lines.
  - Centerline extraction and connectivity graph synthesis (predecessor / successor topological linkages).
- **Spatial Metric Map Tiler (`nearfield360.hdmap.tiler`)**:
  - Quadtree / uniform grid metric tiling (default 50m x 50m tiles) enabling sub-millisecond local map retrieval for real-time localization.
  - Spatial query interface: retrieve map features within vehicle bounding radius $R$.
- **Standardized Map Exporters (`nearfield360.hdmap.formats`)**:
  - OpenDRIVE (.xodr) XML topology serialization.
  - Lanelet2 (.osm) XML topological primitive exporter.
  - GeoJSON FeatureCollection serialization with metric UTM / local tangent plane coordinates.
- **Fisheye Feature-Map Matching Monte Carlo Localizer (`nearfield360.hdmap.particle_filter`)**:
  - 4-camera surround fisheye observation fusion: matches detected curb lines, parking slot markings, and lane boundaries against active local map tile.
  - Motion model: kinematic bicycle odometry propagation with Gaussian process noise.
  - Likelihood model: Point-to-polyline orthogonal distance residual weighting $w_i = \exp(-\frac{1}{2} d_{\perp}^2 / \sigma_{\text{obs}}^2)$.
  - Adaptive Low-Variance Resampling with Kidnapped-Robot random injection when likelihood drops below threshold.
  - Sub-10cm lateral accuracy in covered, multi-level GPS-denied parking facilities.
- **Tactical 1280x720 HUD Diagnostic Visualizer (`nearfield360.hdmap.viz`)**:
  - 4-panel dark-mode diagnostic canvas:
    1. Top-Down Vectorized HD Map View with lanelet centerlines, curb polylines, and parking space polygons.
    2. Real-Time Particle Cloud Distribution with $2\sigma$ uncertainty covariance ellipse.
    3. Fisheye Observation vs. Map Feature Residual Association Radar.
    4. Metric Localization Telemetry & Convergence Health Card.
- **CLI Command Group `nearfield360 hdmap` (`nearfield360.cli.hdmap`)**:
  - Subcommands: `info`, `vectorize`, `tile`, `localize`, `export`, `render`, `audit`.
  - Expand release audit from 39 to 40 registered command groups.

### 2. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `HDMapConfig` defined with Pydantic validation and configured in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Pydantic domain models for vector primitives, lanelets, parking spaces, map tiles, and localization state | `uv run pytest tests/unit/hdmap/test_hdmap_models.py` |
| AC-3 | `BEVVectorizer` converts semantic occupancy rasters to Douglas-Peucker simplified metric polylines and lanelet topology | `uv run pytest tests/unit/hdmap/test_vectorizer.py` |
| AC-4 | `MapTiler` partitions HD vector maps into spatial tiles with sub-millisecond radius search query performance | `uv run pytest tests/unit/hdmap/test_tiler.py` |
| AC-5 | `MapFormatExporter` outputs valid Lanelet2 OSM, OpenDRIVE XML, and GeoJSON schemas | `uv run pytest tests/unit/hdmap/test_formats.py` |
| AC-6 | `FisheyeParticleFilter` localizer converges to $< 0.10\text{ m}$ lateral error and $< 1.5^\circ$ heading error in GPS-denied environment | `uv run pytest tests/unit/hdmap/test_particle_filter.py` |
| AC-7 | Tactical 1280x720 HD Map HUD visualizer renders valid PNG dashboard artifacts with 4 diagnostic panels | `uv run pytest tests/unit/hdmap/test_hdmap_viz.py` |
| AC-8 | Dedicated CLI command group `nearfield360 hdmap` executes all subcommands with JSON and artifact export | `uv run pytest tests/unit/test_hdmap_cli.py` |
| AC-9 | Root CLI registers `hdmap` command group, passing release audit with 40 verified command groups | `uv run nearfield360 release audit` |
| AC-10 | Full test suite passes with zero failures, 100% green CI parity locally and remotely, clean Ruff, and clean Mypy | `uv run pre-commit run --all-files`, remote CI green |

### 3. Validation Plan

1. Local unit test coverage: `tests/unit/hdmap/` and `tests/unit/test_hdmap_cli.py` maintaining $\ge 85.0\%$ coverage.
2. CLI verification: execute all 7 subcommands of `nearfield360 hdmap` with `--json` and `--output`.
3. Strict static analysis: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`.
4. Release audit verification: `uv run nearfield360 release audit` passing with exactly 40 groups.
5. Full repository test suite: `uv run pytest -q`.
6. Remote GitHub Actions CI parity: verify 100% green status across all 6 runner matrix jobs.

### 4. Exclusions

- Satellite orbital ephemeris differential corrections (RTK-GPS) since operation occurs inside multi-story/underground GPS-denied structures.
- Airborne LiDAR point cloud registration.

### 5. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 48 HD map vector tiling and fisheye localization scope`
2. [x] `feat(config): add HDMapConfig schema and default mapping parameters`
3. [x] `test(config): verify HDMapConfig defaults, validation bounds, and overrides`
4. [x] `feat(hdmap): implement vector primitives, lanelets, and localization domain models`
5. [x] `test(hdmap): verify HD map domain models validation, serialization, and JSON schemas`
6. [x] `feat(hdmap): implement BEV semantic raster to vector polyline extractor and Douglas-Peucker simplifier`
7. [x] `test(hdmap): verify vectorizer polyline simplification, lanelet extraction, and curvature bounds`
8. [x] `feat(hdmap): implement spatial metric map tiler and radius spatial query engine`
9. [x] `test(hdmap): verify spatial map tiling, index hashing, and localized radius queries`
10. [x] `feat(hdmap): implement OpenDRIVE, Lanelet2 OSM, and GeoJSON format exporters`
11. [x] `test(hdmap): verify format export schemas, XML/JSON generation, and coordinate integrity`
12. [x] `feat(hdmap): implement multi-hypothesis fisheye feature-map matching Monte Carlo particle filter localizer`
13. [x] `test(hdmap): verify particle filter convergence, observation weighting, and kidnapped robot recovery`
14. [x] `feat(hdmap): implement tactical 1280x720 HD map and localization HUD visualizer (render_hdmap_dashboard)`
15. [x] `test(hdmap): verify tactical HD map visualizer renders valid 1280x720 PNG artifacts`
16. [x] `feat(hdmap): export public HD map API from package init`
17. [x] `feat(cli): implement nearfield360 hdmap command group (info, vectorize, tile, localize, export, render, audit)`
18. [x] `feat(cli): register hdmap command group and update release audit expected count to 40`
19. [x] `test(cli): verify hdmap CLI command group execution, subcommands, and exit codes`
20. [x] `docs(readme): add HD map vector tiling and fisheye localization capability and CLI usage commands`
21. [x] `docs(progress): record Phase 48 implementation, Decision Log, and quality gates`
22. [x] `docs(roadmap): mark Phase 48 micro-tasks and acceptance criteria completed`

## Phase 49: Map-Anchored Online Extrinsic Self-Calibration, Camera Misalignment Drift Monitoring & Recalibration Gating (Roadmap Item 40)

### 1. Objective & Scope

Fisheye cameras on a parked or valet-driven vehicle drift out of their factory extrinsics (bumper knocks, thermal creep, wheel-well vibration). Phase 6 only *injects* synthetic extrinsic perturbations to measure sensitivity; nothing *estimates* or *monitors* real drift. Phase 49 closes that gap: given landmarks whose ground position is known from the Phase 48 HD map (or a calibration target), estimate each camera's residual rotation error online, track it over time, and gate perception when it exceeds safe limits.

- **Configuration (`nearfield360.config.SelfCalConfig`, `configs/default.yaml`)**: minimum correspondences, Gauss-Newton iteration budget, Huber robust-loss scale, EWMA smoothing, and drift thresholds (warning / recalibrate / fault, in degrees).
- **Domain models (`nearfield360.selfcal.models`)**: `RotationDelta` (roll/pitch/yaw, rotation matrix, angular magnitude), `GroundObservation`, `CalibrationEstimate`, `DriftStatus`, `DriftReport`.
- **Robust estimator (`nearfield360.selfcal.estimator`)**: Levenberg-Marquardt over a 3-parameter small rotation, minimizing ground-plane reprojection residuals with Huber IRLS reweighting; reports RMS before/after, inlier ratio, 1-sigma angular uncertainty from the weighted normal equations, and Jacobian condition number for observability.
- **Drift monitor (`nearfield360.selfcal.monitor`)**: per-camera EWMA of accepted estimates, hysteresis-free threshold classification (`NOMINAL`, `WARNING`, `RECALIBRATE`, `FAULT`, `UNOBSERVABLE`), rejection of low-confidence estimates.
- **Synthetic scenario generator (`nearfield360.selfcal.synthetic`)**: seeded landmark/ray synthesis with configurable true misalignment, pixel-equivalent noise, and outlier fraction for tests and the CLI demo.
- **Tactical HUD (`nearfield360.selfcal.viz`)**: 1280x720 dashboard with before/after residual scatter, per-camera drift bars against thresholds, and a status table.
- **CLI group `nearfield360 selfcal`**: `info`, `estimate`, `monitor`, `render`, `audit`; release audit grows from 40 to 41 command groups.

### 2. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `SelfCalConfig` validated by Pydantic and present in `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Domain models validate inputs, expose rotation matrix/magnitude, and serialize to JSON | `uv run pytest tests/unit/selfcal/test_selfcal_models.py` |
| AC-3 | Estimator recovers a known 0.5 degree misalignment to within 0.05 degrees on noisy data and survives 20% outliers | `uv run pytest tests/unit/selfcal/test_estimator.py` |
| AC-4 | Estimator flags degenerate geometry (too few or collinear points) as unobservable instead of returning a bogus delta | `uv run pytest tests/unit/selfcal/test_estimator.py` |
| AC-5 | Drift monitor classifies a ramping misalignment through NOMINAL, WARNING, RECALIBRATE, FAULT and ignores low-confidence estimates | `uv run pytest tests/unit/selfcal/test_monitor.py` |
| AC-6 | HUD renders a valid 1280x720 PNG | `uv run pytest tests/unit/selfcal/test_selfcal_viz.py` |
| AC-7 | `nearfield360 selfcal` executes all five subcommands with JSON/artifact output | `uv run pytest tests/unit/test_selfcal_cli.py` |
| AC-8 | Release audit passes with 41 registered command groups | `uv run nearfield360 release audit` |
| AC-9 | All local CI-parity checks and remote CI workflow runs pass 100% | `uv run pre-commit run --all-files`, remote CI green |

### 3. Validation Plan

1. Focused tests: `uv run pytest tests/unit/selfcal tests/unit/test_selfcal_cli.py --cov=nearfield360.selfcal` with coverage at or above 85%.
2. Static analysis exactly as CI: `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`.
3. Packaging: `uv build` and `uv run twine check dist/*`.
4. Real execution: run every `selfcal` subcommand and inspect the JSON and PNG output.
5. Remote CI: all six jobs green on the phase branch PR.

### 4. Exclusions

- Intrinsic (fisheye polynomial) recalibration and photometric calibration; only extrinsic rotation is estimated.
- Translation (lever-arm) estimation; rotation dominates reprojection error at parking ranges and translation is weakly observable from ground landmarks.
- Automatic landmark detection from imagery; observations are supplied (HD-map matches, targets, or synthetic).

### 5. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 49 online extrinsic self-calibration scope`
2. [x] `feat(config): add SelfCalConfig schema and default thresholds`
3. [x] `test(config): verify SelfCalConfig defaults, bounds, and ordering`
4. [x] `feat(selfcal): add RotationDelta model with rotation matrix and magnitude`
5. [x] `feat(selfcal): add observation, estimate, and drift report models`
6. [x] `test(selfcal): verify selfcal domain models and serialization`
7. [x] `feat(selfcal): add seeded synthetic ground observation generator`
8. [x] `feat(selfcal): implement robust Levenberg-Marquardt extrinsic estimator`
9. [x] `test(selfcal): verify estimator accuracy, outlier robustness, and degeneracy detection`
10. [x] `feat(selfcal): implement per-camera EWMA drift monitor with status gating`
11. [x] `test(selfcal): verify drift monitor classification and low-confidence rejection`
12. [x] `feat(selfcal): implement 1280x720 self-calibration HUD visualizer`
13. [x] `test(selfcal): verify HUD renders valid PNG artifacts`
14. [x] `feat(selfcal): export public self-calibration API from package init`
15. [x] `feat(cli): implement nearfield360 selfcal command group`
16. [x] `feat(cli): register selfcal group and update release audit count to 41`
17. [x] `test(cli): verify selfcal subcommands, JSON output, and exit codes`
18. [x] `docs(readme): add self-calibration capability and CLI usage`
19. [x] `docs(progress): record Phase 49 implementation, Decision Log, and quality gates`
20. [x] `docs(roadmap): mark Phase 49 micro-tasks and acceptance criteria completed`

## Phase 50: Pixel-Space Fisheye Landmark Association (Point-to-Line ICP) for Extrinsic Self-Calibration (Roadmap Item 41)

### 1. Objective & Scope

Phase 49 estimates camera rotation drift from *ground landmarks with known point correspondences*. In a real vehicle the input is not point pairs: it is pixel detections of painted lines (aisle edges, slot dividers, stop bars) that must be associated to HD-map polylines through the fisheye model. Painted lines are not points: displacement along a line is unobservable (the aperture problem), so point-to-point correspondence biases the estimate. Phase 50 delivers the missing front end:

- **Configuration (`SelfCalConfig`)**: coarse-to-fine association gates (`association_gate_start_m`, `association_gate_end_m`) and an association round budget.
- **Point-to-line residuals**: `GroundObservation` gains an optional unit `reference_normal`; the estimator then penalizes only the cross-line component, with degrees of freedom counted per effective dimension.
- **Polyline map (`nearfield360.selfcal.association.PolylineMap`)**: vectorized nearest-point-on-segment queries over vehicle-frame HD-map polylines.
- **Detection association**: unproject pixels with the real `CalibratedCamera` fisheye model, apply the current rotation hypothesis, intersect the ground plane, gate against the map, and emit point-to-line `GroundObservation`s.
- **ICP driver (`ImageLandmarkCalibrator`)**: alternates association and robust estimation while shrinking the gate, recording a per-round trace; returns the final `CalibrationEstimate`.
- **Synthetic scene (`nearfield360.selfcal.scene`)**: a demo fisheye camera, a parking-aisle map with longitudinal and cross lines, and seeded pixel detections with pixel noise and clutter, generated through the true (drifted) camera.
- **CLI**: `nearfield360 selfcal image` and extended `selfcal audit`.

### 2. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `SelfCalConfig` validates new gate/round fields (end gate not above start gate) and defaults load from YAML | `uv run pytest tests/unit/test_config.py` |
| AC-2 | Point-to-line residuals ignore along-line displacement and match point-to-point accuracy on cross-line geometry | `uv run pytest tests/unit/selfcal/test_estimator.py` |
| AC-3 | `PolylineMap` returns exact nearest points/distances, handles degenerate segments, and rejects empty maps | `uv run pytest tests/unit/selfcal/test_association.py` |
| AC-4 | Association gates out far detections and emits unit normals | `uv run pytest tests/unit/selfcal/test_association.py` |
| AC-5 | ICP recovers a 0.5 degree misalignment to within 0.05 degrees from pixel detections with 1 px noise and 20% clutter | `uv run pytest tests/unit/selfcal/test_image_calibrator.py` |
| AC-6 | A scene with only parallel lines is reported as unobservable or ill-conditioned rather than returning a bogus rotation | `uv run pytest tests/unit/selfcal/test_image_calibrator.py` |
| AC-7 | `nearfield360 selfcal image` runs end to end with JSON and trace output; audit includes the image scenario | `uv run pytest tests/unit/test_selfcal_cli.py` |
| AC-8 | All local CI-parity checks and remote CI workflow runs pass 100% | `uv run pre-commit run --all-files`, remote CI green |

### 3. Validation Plan

1. Focused tests: `uv run pytest tests/unit/selfcal tests/unit/test_selfcal_cli.py` with `nearfield360.selfcal` coverage at or above 85%.
2. CI parity exactly as the workflow: `uv lock --check`, `uv run pre-commit run --all-files --show-diff-on-failure`, `uv run pytest -q --cov=nearfield360 --cov-report=term-missing --cov-report=xml`, `uv build`, `uv run twine check dist/*`.
3. Real execution: run `selfcal image` with several truths and inspect traces; run `selfcal audit`.
4. Remote CI: all six jobs green on the phase branch PR.

### 4. Exclusions

- Learned lane/curb detection from raw imagery; detections are supplied (the interface is pixel coordinates).
- Photometric calibration and intrinsic (polynomial) re-estimation.
- Fusing the estimate back into the live rig (applying the delta to `CalibratedCamera` extrinsics); the monitor only gates.

### 5. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 50 pixel-space landmark association scope`
2. [x] `feat(config): add association gate and round fields to SelfCalConfig`
3. [x] `feat(config): add association defaults to default.yaml`
4. [x] `test(config): verify association gate ordering and bounds`
5. [x] `refactor(selfcal): bundle estimator problem inputs with no behavior change`
6. [x] `feat(selfcal): add optional reference_normal to GroundObservation`
7. [x] `feat(selfcal): support point-to-line residuals in the estimator`
8. [x] `test(selfcal): verify point-to-line residuals and aperture handling`
9. [x] `feat(selfcal): add PolylineMap nearest-point queries`
10. [x] `test(selfcal): verify PolylineMap nearest points and validation`
11. [x] `feat(selfcal): associate fisheye pixel detections to map polylines`
12. [x] `test(selfcal): verify association gating and normals`
13. [x] `feat(selfcal): add demo fisheye camera, parking-aisle map, and synthetic detections`
14. [x] `test(selfcal): verify synthetic scene geometry and detection round-trip`
15. [x] `feat(selfcal): implement ImageLandmarkCalibrator ICP driver`
16. [x] `test(selfcal): verify ICP accuracy, clutter robustness, and aperture detection`
17. [x] `feat(selfcal): export image-landmark calibration API`
18. [x] `feat(cli): add selfcal image subcommand and extend audit`
19. [x] `test(cli): verify selfcal image and extended audit`
20. [x] `docs(readme): document selfcal image workflow`
21. [x] `docs(progress): record Phase 50 implementation, Decision Log, and quality gates`
22. [x] `docs(roadmap): mark Phase 50 micro-tasks and acceptance criteria completed`

## Phase 51: Semantic Mask Landmark Extraction & Atomic Online Extrinsic Compensation with Rollback Protection (Roadmap Item 42)

### 1. Objective & Scope

Phase 50 ran point-to-line ICP on pre-supplied `(u, v)` pixel coordinates, while `DriftMonitor` only classified drift without correcting live rig extrinsics. Phase 51 closes both ends of the online self-calibration loop:

- **Configuration (`nearfield360.config.SelfCalConfig`, `configs/default.yaml`)**: semantic landmark class IDs (WoodScape `2=lanemarks`, `3=curb`), deterministic extraction pixel cap (`max_extracted_pixels`), safety compensation cap (`max_compensation_deg`), and minimum accepted monitor updates before write-back (`min_updates_to_apply`).
- **Semantic Mask Extractor (`nearfield360.selfcal.mask_extractor`)**: extracts deterministic `(u, v)` contour/boundary pixels for configured WoodScape semantic classes from 2D `uint8` label masks, plus a synthetic semantic mask renderer projecting drifted HD-map polylines into a label mask for reproducible testing and CLI execution.
- **Atomic Extrinsic Compensation (`nearfield360.selfcal.compensation`)**:
  - `apply_rotation_delta(camera, delta)`: left-composes vehicle-frame residual rotation onto `CalibratedCamera.camera_to_vehicle` while preserving camera translation and intrinsics.
  - `ExtrinsicCompensationManager`: wraps a factory `SurroundRig` with an immutable factory snapshot, gates updates by `DriftReport` status, update count, recalibration threshold, and safety clamp (`max_compensation_deg`), atomically updates the active rig, and supports deterministic `rollback(camera_id)` to factory extrinsics with full `CompensationRecord` audit history.
- **CLI (`nearfield360.cli.selfcal`)**: adds `selfcal mask` (semantic mask → extractor → ICP) and `selfcal compensate` (monitor → atomic rig update → post-compensation verification / rollback), and extends `selfcal audit` to 11 checks.

### 2. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `SelfCalConfig` validates new mask/compensation fields and defaults load from YAML | `uv run pytest tests/unit/test_config.py` |
| AC-2 | `extract_landmark_pixels` extracts deterministic `(u, v)` pixels for configured classes, caps count, and validates inputs | `uv run pytest tests/unit/selfcal/test_mask_extractor.py` |
| AC-3 | End-to-end mask → extractor → ICP recovers a 0.5° misalignment within 0.08° on a rendered semantic mask | `uv run pytest tests/unit/selfcal/test_mask_extractor.py` |
| AC-4 | `apply_rotation_delta` exactly matches `R(delta) @ nominal_ray` and preserves camera origin | `uv run pytest tests/unit/selfcal/test_compensation.py` |
| AC-5 | `ExtrinsicCompensationManager` gates below-threshold, insufficient-update, safety-cap-exceeding, and FAULT reports, applies valid compensations atomically, and rolls back cleanly to factory extrinsics | `uv run pytest tests/unit/selfcal/test_compensation.py` |
| AC-6 | `nearfield360 selfcal mask` and `selfcal compensate` run end to end with JSON/artifact output; `selfcal audit` passes 11/11 checks | `uv run pytest tests/unit/test_selfcal_cli.py` |
| AC-7 | All local CI-parity checks and remote CI workflow runs pass 100% | `uv run pre-commit run --all-files`, remote CI green |

### 3. Validation Plan

1. Focused tests: `uv run pytest tests/unit/selfcal tests/unit/test_selfcal_cli.py --cov=nearfield360.selfcal` with branch coverage at or above 85%.
2. Local CI parity: `uv lock --check`, `uv run pre-commit run --all-files --show-diff-on-failure`, `uv run nearfield360 release audit`, `uv build`, `uv run twine check dist/*`.
3. Real CLI execution: run `selfcal mask`, `selfcal compensate`, `selfcal compensate --rollback`, and `selfcal audit`.
4. Remote CI: all 6 GitHub Actions jobs green on the phase branch Draft PR.

### 4. Exclusions

- Persistent non-volatile EEPROM / calibration JSON file overwrite on disk (compensation operates on in-memory `SurroundRig` instances with explicit rollback).
- Multi-camera cross-view bundle adjustment (each camera is compensated independently against the shared HD map).

### 5. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 51 semantic mask extraction and extrinsic compensation scope`
2. [x] `feat(config): add semantic mask and compensation safety fields to SelfCalConfig`
3. [x] `feat(config): add mask extraction and compensation defaults to default.yaml`
4. [x] `test(config): verify SelfCalConfig mask and compensation bounds`
5. [x] `feat(selfcal): implement semantic mask landmark pixel extractor`
6. [x] `feat(selfcal): add synthetic drifted semantic mask renderer for testing and demos`
7. [x] `test(selfcal): verify mask landmark extraction and mask-to-ICP recovery`
8. [x] `feat(selfcal): implement apply_rotation_delta for CalibratedCamera extrinsics`
9. [x] `feat(selfcal): implement ExtrinsicCompensationManager with safety gating and rollback`
10. [x] `test(selfcal): verify extrinsic compensation gating, application, and rollback`
11. [x] `feat(selfcal): export mask extraction and compensation API from package init`
12. [x] `feat(cli): add nearfield360 selfcal mask subcommand`
13. [x] `feat(cli): add nearfield360 selfcal compensate subcommand`
14. [x] `feat(cli): extend selfcal audit with mask-ICP and compensation checks`
15. [x] `test(cli): verify selfcal mask, compensate, and extended audit`
16. [x] `docs(readme): document selfcal mask and compensate workflows`
17. [x] `docs(progress): record Phase 51 implementation, Decision Log, and quality gates`
18. [x] `docs(roadmap): mark Phase 51 micro-tasks and acceptance criteria completed`

## Phase 52: Live Surround Pipeline Self-Calibration Runner, Drift-Aware Evidence Discounting & Compensation Telemetry (Roadmap Item 43)

### 1. Objective & Scope

Phases 49–51 built the complete self-calibration stack (estimator, drift monitor, pixel-to-line ICP, WoodScape semantic mask extractor, and atomic rig compensation), but `nearfield360 pipeline run` does not yet invoke it during live four-camera surround execution. Phase 52 integrates the full self-calibration loop into the surround perception pipeline:

- **Drift-Aware Evidence Discounting (`nearfield360.selfcal.pipeline_stage.DriftDiscountPolicy`)**: maps each camera's `DriftStatus` (and active compensation state) to a deterministic Bayesian occupancy evidence weight (`NOMINAL=1.0`, `WARNING=0.75`, `RECALIBRATE=0.25`, `FAULT=0.0` quarantined, `UNOBSERVABLE=0.5`, restored to `1.0` once compensated).
- **Pipeline Stage Orchestrator (`nearfield360.selfcal.pipeline_stage.SurroundSelfCalStage`)**: runs `extract_landmark_pixels` → `ImageLandmarkCalibrator` → `DriftMonitor` → `ExtrinsicCompensationManager` across all cameras in a `SurroundRig` per frame, returning per-camera evidence weights, exposing the compensated `active_rig`, and producing a JSON-serializable `PipelineSelfCalReport`.
- **Surround Pipeline Integration (`nearfield360.cli.pipeline`)**: adds `--selfcal/--no-selfcal` (and optional `--selfcal-png` HUD export) to `nearfield360 pipeline run`, running `SurroundSelfCalStage` on each four-camera frame, recording `timings.selfcal_ms`, embedding `payload["selfcal"]` telemetry, setting `samples.selfcal = True`, and printing a concise `SelfCal complete:` summary.

### 2. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `DriftDiscountPolicy` maps every `DriftStatus` to bounded `[0, 1]` evidence weights and quarantines `FAULT` cameras (`0.0`) | `uv run pytest tests/unit/selfcal/test_pipeline_stage.py` |
| AC-2 | `SurroundSelfCalStage` processes multi-camera frames, compensates drifted cameras after `min_updates_to_apply`, restores evidence weight to `1.0`, and quarantines `FAULT` cameras | `uv run pytest tests/unit/selfcal/test_pipeline_stage.py` |
| AC-3 | `PipelineSelfCalReport` serializes cleanly to JSON with per-camera snapshots, weights, history, and compensation records | `uv run pytest tests/unit/selfcal/test_pipeline_stage.py` |
| AC-4 | `nearfield360 pipeline run --selfcal` executes end to end on 4-camera datasets, records `timings.selfcal_ms`, `samples.selfcal`, and `payload["selfcal"]`; `--no-selfcal` omits it | `uv run pytest tests/unit/test_pipeline_selfcal.py` |
| AC-5 | `nearfield360 pipeline run --selfcal --selfcal-png <path>` renders a valid 1280×720 self-calibration HUD PNG | `uv run pytest tests/unit/test_pipeline_selfcal.py` |
| AC-6 | All local CI-parity checks and remote CI workflow runs pass 100% | `uv run pre-commit run --all-files`, remote CI green |

### 3. Validation Plan

1. Focused tests: `uv run pytest tests/unit/selfcal tests/unit/test_selfcal_cli.py tests/unit/test_pipeline_selfcal.py --cov=nearfield360.selfcal` with branch coverage at or above 85%.
2. Local CI parity: `uv lock --check`, `uv run pre-commit run --all-files --show-diff-on-failure`, `uv run nearfield360 release audit`, `uv build`, `uv run twine check dist/*`.
3. Remote CI: all 6 GitHub Actions jobs green on the phase branch Draft PR.

### 4. Exclusions

- Loading external per-frame HD map tile files via CLI flags (uses `demo_parking_aisle_map()` by default in `pipeline run --selfcal`; callers of `SurroundSelfCalStage` may pass any `PolylineMap` or `PolylineMap.from_hdmap(...)`).
- Modifying the core `OccupancyEvidence` Bayesian fusion formula itself (discounting weights are computed and surfaced by `SurroundSelfCalStage`).

### 5. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 52 surround pipeline self-calibration integration scope`
2. [x] `feat(selfcal): add DriftDiscountPolicy and pipeline telemetry report models`
3. [x] `feat(selfcal): implement SurroundSelfCalStage multi-camera frame orchestrator`
4. [x] `test(selfcal): verify DriftDiscountPolicy and SurroundSelfCalStage compensation/quarantine`
5. [x] `feat(selfcal): export pipeline stage classes from package init`
6. [x] `feat(cli): add --selfcal and --selfcal-png options to nearfield360 pipeline run`
7. [x] `test(cli): add pipeline run --selfcal and --no-selfcal integration tests`
8. [x] `docs(readme): document pipeline run --selfcal integration`
9. [x] `docs(progress): record Phase 52 implementation, Decision Log, and quality gates`
10. [x] `docs(roadmap): mark Phase 52 micro-tasks and acceptance criteria completed`

## Phase 53: Closed-Loop Self-Calibration Feedback in Surround Pipeline (Active Extrinsic Compensation & Drift-Discounted Bayesian Occupancy Fusion, Roadmap Item 44)

### 1. Objective & Scope

Phase 52 wired `SurroundSelfCalStage` into `nearfield360 pipeline run --selfcal` in monitor/telemetry mode, computing drift weights and compensated cameras without feeding them back into occupancy rasterization or dynamic obstacle footprinting. Phase 53 closes the active control/perception feedback loop:

- **Drift Evidence Discounting (`nearfield360.selfcal.pipeline_stage`)**:
  - `apply_drift_discount(evidence: OccupancyEvidence, weight: float) -> OccupancyEvidence`: validates `weight in [0.0, 1.0]` and scales Bayesian occupancy evidence mass symmetrically with `apply_health_discount`.
  - `SurroundSelfCalStage.active_camera(camera_id: CameraId) -> CalibratedCamera | None`: O(1) lookup for the currently active (compensated) camera.
  - Extend `PipelineSelfCalReport` with closed-loop feedback counters (`closed_loop_feedback`, `compensated_camera_frames`, `quarantined_camera_frames`).
- **Backwards-Compatible Occupancy Hook (`nearfield360.cli.occupancy._frame_evidence`)**:
  - Add optional `camera_override: CalibratedCamera | None = None` (replaces factory `_build_camera` when supplied) and `evidence_scale: float = 1.0` (applies `apply_drift_discount` when `< 1.0`, stacking cleanly with `health_aware` discounting).
- **Closed-Loop Pipeline Execution (`nearfield360.cli.pipeline`)**:
  - Add optional `camera_override: CalibratedCamera | None = None` to `_frame_footprints`.
  - Run `selfcal_stage.process_frame(...)` at the **start** of each surround frame so compensated `active_camera` extrinsics and `evidence_weight` immediately feed `_frame_evidence` and `_frame_footprints`.
  - Suppress dynamic obstacle footprints from quarantined (`FAULT`, `weight == 0.0`) cameras while preserving healthy cameras.

### 2. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `apply_drift_discount` validates `[0, 1]` bounds, scales `OccupancyEvidence` mass, and zeros evidence at `0.0` | `uv run pytest tests/unit/selfcal/test_pipeline_stage.py` |
| AC-2 | `SurroundSelfCalStage.active_camera` returns `None` before frame 1 and the compensated `CalibratedCamera` after application | `uv run pytest tests/unit/selfcal/test_pipeline_stage.py` |
| AC-3 | `_frame_evidence` supports `camera_override` and `evidence_scale` with full backwards compatibility | `uv run pytest tests/unit/test_pipeline_selfcal.py` |
| AC-4 | `pipeline run --selfcal` actively discounts Bayesian occupancy evidence mass compared to `--no-selfcal` | `uv run pytest tests/unit/test_pipeline_selfcal.py` |
| AC-5 | `pipeline run --selfcal` uses compensated extrinsics on drifted cameras and suppresses detections from `FAULT`-quarantined cameras | `uv run pytest tests/unit/test_pipeline_selfcal.py` |
| AC-6 | All local CI-parity checks and remote CI workflow runs pass 100% | `uv run pre-commit run --all-files`, remote CI green |

### 3. Validation Plan

1. Focused tests: `uv run pytest tests/unit/selfcal tests/unit/test_selfcal_cli.py tests/unit/test_pipeline_selfcal.py tests/unit/test_pipeline_cli.py --cov=nearfield360.selfcal`.
2. Local CI parity: `uv lock --check`, `uv run pre-commit run --all-files --show-diff-on-failure`, `uv run nearfield360 release audit`, `uv build`, `uv run twine check dist/*`.
3. Remote CI: all 6 GitHub Actions jobs green on the phase branch Draft PR.

### 4. Exclusions

- Persistent calibration write-back to disk or EEPROM.
- Changing the default `DriftDiscountPolicy` weight constants.

### 5. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 53 closed-loop self-calibration feedback scope`
2. [x] `feat(selfcal): add apply_drift_discount and active_camera lookup to pipeline_stage`
3. [x] `feat(selfcal): track closed-loop feedback counters in PipelineSelfCalReport`
4. [x] `test(selfcal): verify apply_drift_discount and active_camera lookup`
5. [x] `feat(selfcal): export apply_drift_discount from package init`
6. [x] `feat(occupancy): support camera_override and evidence_scale in _frame_evidence`
7. [x] `feat(pipeline): close selfcal feedback loop for occupancy and obstacle footprints`
8. [x] `test(pipeline): verify closed-loop evidence discounting, active compensation, and fault suppression`
9. [x] `docs(readme): document closed-loop selfcal feedback in pipeline run`
10. [x] `docs(progress): record Phase 53 implementation, Decision Log, and quality gates`
11. [x] `docs(roadmap): mark Phase 53 micro-tasks and acceptance criteria completed`

## Phase 54: Multi-Camera Cross-View Extrinsic Consistency Checking & Signed Calibration Override Persistence (Roadmap Item 45)

### 1. Objective & Scope

Phases 49–53 calibrate each camera independently in memory. Phase 54 adds inter-camera geometric verification across overlapping surround fisheye views and tamper-evident persistence across vehicle power cycles:

- **Multi-Camera Cross-View Consistency (`nearfield360.selfcal.crossview`)**:
  - Evaluates ground-plane projection discrepancy across adjacent overlapping surround camera pairs (`(FV, MVL)`, `(FV, MVR)`, `(RV, MVL)`, `(RV, MVR)`).
  - Models: `CrossViewPairResult` and `CrossViewConsistencyReport`.
  - Functions: `check_crossview_consistency(...)`, `demo_four_camera_rig()`, and `synthesize_crossview_correspondences(...)`.
- **Signed Calibration Override Persistence (`nearfield360.selfcal.persistence`)**:
  - Canonical JSON SHA-256 + HMAC-SHA256 signed `SignedCalibrationOverride` schema (UN R155 / ISO/SAE 21434 tamper-evidence).
  - Functions: `sign_calibration_override`, `verify_calibration_override`, `save_signed_override`, `load_signed_override`, and `apply_signed_override_to_rig`.
- **CLI (`nearfield360.cli.selfcal`)**:
  - Adds `nearfield360 selfcal crossview` and `nearfield360 selfcal persist`.
  - Extends `nearfield360 selfcal audit` to 13 checks covering cross-view consistency and HMAC tamper rejection.

### 2. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `check_crossview_consistency` reports consistent (`rms <= 0.15 m`) on a calibrated 4-camera rig and flags inconsistent when one camera drifts by `1.5°` | `uv run pytest tests/unit/selfcal/test_crossview.py` |
| AC-2 | Applying compensation to the drifted camera restores cross-view consistency (`overall_consistent=True`) | `uv run pytest tests/unit/selfcal/test_crossview.py` |
| AC-3 | `sign_calibration_override` / `load_signed_override` round-trip cleanly and reject tampered deltas, timestamps, or wrong keys | `uv run pytest tests/unit/selfcal/test_persistence.py` |
| AC-4 | `apply_signed_override_to_rig` verifies signature before updating `SurroundRig` extrinsics | `uv run pytest tests/unit/selfcal/test_persistence.py` |
| AC-5 | `nearfield360 selfcal crossview` and `selfcal persist` execute end to end with JSON/artifact output; `selfcal audit` passes 13/13 checks | `uv run pytest tests/unit/test_selfcal_cli.py` |
| AC-6 | All local CI-parity checks and remote CI workflow runs pass 100% | `uv run pre-commit run --all-files`, remote CI green |

### 3. Validation Plan

1. Focused tests: `uv run pytest tests/unit/selfcal tests/unit/test_selfcal_cli.py --cov=nearfield360.selfcal` with branch coverage at or above 85%.
2. Local CI parity: `uv lock --check`, `uv run pre-commit run --all-files --show-diff-on-failure`, `uv run nearfield360 release audit`, `uv build`, `uv run twine check dist/*`.
3. Remote CI: all 6 GitHub Actions jobs green on the phase branch Draft PR.

### 4. Exclusions

- Hardware Security Module (HSM) / TPM key storage (uses explicit caller-supplied HMAC key).
- Joint 4-camera nonlinear bundle adjustment (cross-view module audits consistency; per-camera compensation corrects drift).

### 5. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 54 cross-view consistency and signed override persistence scope`
2. [x] `feat(selfcal): implement multi-camera cross-view extrinsic consistency checker`
3. [x] `feat(selfcal): add demo four-camera surround rig and cross-view correspondence synthesizer`
4. [x] `test(selfcal): verify cross-view consistency detection and post-compensation recovery`
5. [x] `feat(selfcal): implement HMAC-SHA256 signed calibration override persistence and rig loader`
6. [x] `test(selfcal): verify signed override round-trip, tamper rejection, and rig application`
7. [x] `feat(selfcal): export cross-view and persistence API from package init`
8. [x] `feat(cli): add nearfield360 selfcal crossview subcommand`
9. [x] `feat(cli): add nearfield360 selfcal persist subcommand`
10. [x] `feat(cli): extend selfcal audit with cross-view and tamper-detection checks`
11. [x] `test(cli): verify selfcal crossview, persist, and 13-check audit`
12. [x] `docs(readme): document selfcal crossview and persist workflows`
13. [x] `docs(progress): record Phase 54 implementation, Decision Log, and quality gates`
14. [x] `docs(roadmap): mark Phase 54 micro-tasks and acceptance criteria completed`

## Phase 55: End-to-End Surround Pipeline Integration for Signed Calibration Override Persistence & Cross-View Extrinsic Consistency Auditing (Roadmap Item 46)

### 1. Objective & Scope

Phase 54 introduced multi-camera cross-view extrinsic consistency auditing and HMAC-SHA256 signed calibration override persistence as standalone `selfcal` subcommands. Phase 55 integrates both capabilities directly into the live closed-loop surround perception pipeline (`SurroundSelfCalStage` and `nearfield360 pipeline run --selfcal`) so calibrated extrinsics persist safely across vehicle power cycles and overlapping surround views are audited end to end:

- **Configuration (`nearfield360.config.SelfCalConfig`, `configs/default.yaml`)**:
  - Add `crossview_threshold_m` (default `0.15 m`) and `default_vehicle_id` (default `"VEH-NEARFIELD360"`).
- **Preload & Snapshot Support (`nearfield360.selfcal.compensation`)**:
  - Add `CompensationDecision.PRELOADED`.
  - Add `ExtrinsicCompensationManager.applied_deltas()` and `preload_deltas(...)` with `max_compensation_deg` safety-cap enforcement and immutable factory-rig preservation for rollback.
- **Pipeline Stage Persistence & Cross-View Audit (`nearfield360.selfcal.pipeline_stage`)**:
  - Accept optional `initial_override: SignedCalibrationOverride | None = None` in `SurroundSelfCalStage` to warm-start active extrinsics on frame 1.
  - Add `SurroundSelfCalStage.export_signed_override(...)` to sign currently active deltas with HMAC-SHA256.
  - Add `SurroundSelfCalStage.audit_crossview(...)` to run multi-camera ground-plane consistency checks against the active rig.
  - Extend `PipelineSelfCalReport` with backwards-compatible override and cross-view telemetry fields (`override_loaded`, `override_vehicle_id`, `override_applied_cameras`, `override_saved_path`, `crossview_report`).
- **Pipeline CLI & Compliance Audit (`nearfield360.cli.pipeline`, `nearfield360.cli.selfcal`)**:
  - Add `--selfcal-override`, `--selfcal-save-override`, `--selfcal-key` (`NEARFIELD360_SELFCAL_KEY`), `--selfcal-vehicle-id`, and `--selfcal-crossview/--no-selfcal-crossview` to `nearfield360 pipeline run`, with fail-closed HMAC verification.
  - Extend `nearfield360 selfcal audit` from 13 to 15 checks covering stage override preload/export and stage cross-view auditing.

### 2. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `SelfCalConfig` validates `crossview_threshold_m` and `default_vehicle_id` and matches `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | `ExtrinsicCompensationManager.preload_deltas` enforces `max_compensation_deg`, records `PRELOADED`, exposes `applied_deltas()`, and preserves factory rollback | `uv run pytest tests/unit/selfcal/test_compensation.py` |
| AC-3 | `SurroundSelfCalStage` warm-starts from a verified `SignedCalibrationOverride`, exports re-signed active deltas, and runs `audit_crossview` | `uv run pytest tests/unit/selfcal/test_pipeline_stage.py` |
| AC-4 | `nearfield360 pipeline run` round-trips `--selfcal-save-override` -> `--selfcal-override`, embeds `--selfcal-crossview` report, and fails closed on tampered signatures or missing keys | `uv run pytest tests/unit/test_pipeline_selfcal.py` |
| AC-5 | `nearfield360 selfcal audit` passes 15/15 compliance checks including stage override and cross-view checks | `uv run pytest tests/unit/test_selfcal_cli.py` |
| AC-6 | All local CI-parity checks and remote CI workflow runs pass 100% | `uv run pre-commit run --all-files`, `uv run pytest`, remote CI green |

### 3. Validation Plan

1. Focused tests: `uv run pytest tests/unit/test_config.py tests/unit/selfcal tests/unit/test_selfcal_cli.py tests/unit/test_pipeline_selfcal.py --cov=nearfield360.selfcal`.
2. Local CI parity: `uv lock --check`, `uv run pre-commit run --all-files --show-diff-on-failure`, `uv run nearfield360 release audit`, `uv build`, `uv run twine check dist/*`.
3. Remote CI: all 6 GitHub Actions jobs green on the phase branch Draft PR.

### 4. Exclusions

- Hardware Security Module (HSM) / TPM key storage or automated key rotation.
- Automatic online rollback triggered solely by cross-view audit without per-camera landmark confirmation.

### 5. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 55 pipeline override persistence and cross-view audit scope`
2. [x] `feat(config): add crossview_threshold_m and default_vehicle_id to SelfCalConfig`
3. [x] `chore(config): add crossview_threshold_m and default_vehicle_id to configs/default.yaml`
4. [x] `test(config): verify SelfCalConfig crossview_threshold_m and default_vehicle_id validation`
5. [x] `feat(selfcal): add CompensationDecision.PRELOADED and applied_deltas snapshot helper`
6. [x] `feat(selfcal): implement ExtrinsicCompensationManager.preload_deltas with safety-cap check`
7. [x] `test(selfcal): verify preload_deltas, applied_deltas, safety-cap rejection, and rollback`
8. [x] `feat(selfcal): extend PipelineSelfCalReport with override and cross-view telemetry fields`
9. [x] `feat(selfcal): support initial_override warm-start in SurroundSelfCalStage`
10. [x] `feat(selfcal): add export_signed_override to SurroundSelfCalStage`
11. [x] `feat(selfcal): add audit_crossview to SurroundSelfCalStage`
12. [x] `test(selfcal): verify SurroundSelfCalStage override preload, export, and cross-view audit`
13. [x] `feat(pipeline): add selfcal override, key, vehicle-id, and crossview CLI options`
14. [x] `feat(pipeline): wire fail-closed override preload, save-override, and cross-view audit`
15. [x] `test(pipeline): verify signed override round-trip, tamper fail-closed, and crossview report`
16. [x] `feat(cli): extend selfcal audit to 15 checks with stage override and cross-view verification`
17. [x] `docs(readme): document pipeline run selfcal override persistence and cross-view flags`
18. [x] `docs(progress): record Phase 55 implementation, Decision Log, and quality gates`
19. [x] `docs(roadmap): mark Phase 55 micro-tasks and acceptance criteria completed`

## Phase 56: Calibration Override Keyring Rotation, Expiry Enforcement & Cross-View-Guided Automatic Rollback Guard (Roadmap Item 47)

### 1. Objective & Scope

Phase 55 wired HMAC-SHA256 signed calibration override persistence and cross-view consistency auditing into `nearfield360 pipeline run`. Phase 56 closes the two remaining production-safety gaps for UN R155 / ISO/SAE 21434 cybersecurity lifecycle management and ISO 21448 SOTIF runtime safety:

- **Configuration (`nearfield360.config.SelfCalConfig`, `configs/default.yaml`)**:
  - Add `override_ttl_hours` (default `720.0`, 30 days), `default_key_id` (default `"k1"`), and `crossview_rollback_enabled` (default `True`).
- **Keyring Rotation & Override Expiry (`nearfield360.selfcal.persistence`)**:
  - Add `OverrideKeyring` (multi-key store with `active_key_id`, `keys`, and `from_cli_spec(...)` parser).
  - Extend `SignedCalibrationOverride` with optional backwards-compatible `key_id` and `expires_utc` fields cryptographically bound into canonical SHA-256 and HMAC-SHA256.
  - Add `is_override_expired(...)` and `rotate_signed_override(...)`, and extend `sign_calibration_override`, `verify_calibration_override`, `load_signed_override`, and `apply_signed_override_to_rig` with keyring verification and fail-closed expiry enforcement.
- **Cross-View-Guided Automatic Rollback Guard (`nearfield360.selfcal.crossview`, `nearfield360.selfcal.pipeline_stage`)**:
  - Add `identify_inconsistent_cameras(report)` to isolate offending camera(s) from overlapping adjacent pair failures.
  - Add `CrossViewRollbackResult` and `SurroundSelfCalStage.guard_crossview_or_rollback(...)` to automatically roll back suspect compensated cameras to factory extrinsics and re-audit consistency.
  - Extend `SurroundSelfCalStage.export_signed_override(...)` and `PipelineSelfCalReport` with `override_key_id`, `override_expires_utc`, and `crossview_rollback` telemetry.
- **CLI & 17-Check Compliance Audit (`nearfield360.cli.selfcal`, `nearfield360.cli.pipeline`)**:
  - Add `nearfield360 selfcal rotate` subcommand and extend `selfcal persist` with `--key-id` and `--ttl-hours`.
  - Extend `nearfield360 pipeline run` with `--selfcal-keyring` (`NEARFIELD360_SELFCAL_KEYRING`), `--selfcal-key-id`, `--selfcal-ttl-hours`, and `--selfcal-crossview-rollback/--no-selfcal-crossview-rollback`.
  - Extend `nearfield360 selfcal audit` from 15 to 17 checks covering keyring rotation/expiry and cross-view auto-rollback.

### 2. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `SelfCalConfig` validates `override_ttl_hours`, `default_key_id`, and `crossview_rollback_enabled` and matches `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | `OverrideKeyring` signs, verifies, rotates (`k1 -> k2`), rejects unknown `key_id`, and enforces fail-closed `expires_utc` expiry | `uv run pytest tests/unit/selfcal/test_persistence.py` |
| AC-3 | `identify_inconsistent_cameras` isolates single-camera drift in a 4-camera ring and handles multi-pair/clean reports | `uv run pytest tests/unit/selfcal/test_crossview.py` |
| AC-4 | `SurroundSelfCalStage.guard_crossview_or_rollback` rolls back suspect compensated cameras and restores cross-view consistency | `uv run pytest tests/unit/selfcal/test_pipeline_stage.py` |
| AC-5 | `nearfield360 selfcal rotate`, `selfcal persist --key-id/--ttl-hours`, and `pipeline run --selfcal-keyring/--selfcal-crossview-rollback` work end to end; `selfcal audit` passes 17/17 checks | `uv run pytest tests/unit/test_selfcal_cli.py tests/unit/test_pipeline_selfcal.py` |
| AC-6 | All local CI-parity checks and remote CI workflow runs pass 100% | `uv lock --check`, `uv run pre-commit run --all-files`, `uv run pytest`, `uv build`, remote CI green |

### 3. Validation Plan

1. Focused tests: `uv run pytest tests/unit/test_config.py tests/unit/selfcal tests/unit/test_selfcal_cli.py tests/unit/test_pipeline_selfcal.py --cov=nearfield360.selfcal`.
2. Local CI parity: `uv lock --check`, `uv run pre-commit run --all-files --show-diff-on-failure`, `uv run pytest -q --cov=nearfield360`, `uv run nearfield360 release audit`, `uv build`, `uv run twine check dist/*`.
3. Remote CI: all 6 GitHub Actions jobs green on the phase branch Draft PR.

### 4. Exclusions

- Hardware Security Module (HSM) / PKCS#11 or TPM hardware key attestation (explicit in-memory `OverrideKeyring` provided).
- External fleet key-management server (KMS) network transport.

### 5. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 56 keyring rotation, expiry, and cross-view rollback scope`
2. [x] `feat(config): add override_ttl_hours, default_key_id, and crossview_rollback_enabled to SelfCalConfig`
3. [x] `chore(config): add Phase 56 selfcal lifecycle defaults to configs/default.yaml`
4. [x] `test(config): verify SelfCalConfig lifecycle and cross-view rollback fields`
5. [x] `feat(selfcal): add OverrideKeyring model with CLI spec parser`
6. [x] `feat(selfcal): add backwards-compatible key_id and expires_utc to SignedCalibrationOverride`
7. [x] `feat(selfcal): implement is_override_expired and TTL support in sign_calibration_override`
8. [x] `feat(selfcal): support keyring lookup and expiry enforcement in override verify/load/apply`
9. [x] `feat(selfcal): implement rotate_signed_override for active-key re-signing`
10. [x] `test(selfcal): verify OverrideKeyring, expiry fail-closed, and key rotation`
11. [x] `feat(selfcal): implement identify_inconsistent_cameras for cross-view culprit isolation`
12. [x] `test(selfcal): verify identify_inconsistent_cameras across single, multi, and nominal rigs`
13. [x] `feat(selfcal): add CrossViewRollbackResult and lifecycle fields to PipelineSelfCalReport`
14. [x] `feat(selfcal): support keyring, key_id, and ttl_hours in SurroundSelfCalStage.export_signed_override`
15. [x] `feat(selfcal): implement SurroundSelfCalStage.guard_crossview_or_rollback`
16. [x] `test(selfcal): verify stage keyring export and cross-view automatic rollback guard`
17. [x] `feat(selfcal): export Phase 56 keyring, expiry, and rollback symbols from package init`
18. [x] `feat(cli): add --key-id and --ttl-hours options to selfcal persist`
19. [x] `feat(cli): add nearfield360 selfcal rotate subcommand`
20. [x] `feat(cli): extend selfcal audit to 17 checks covering keyring rotation, expiry, and auto-rollback`
21. [x] `test(cli): verify selfcal persist lifecycle flags, selfcal rotate, and 17-check audit`
22. [x] `feat(pipeline): add selfcal keyring, key-id, ttl-hours, and crossview-rollback CLI options`
23. [x] `feat(pipeline): wire keyring verification, rotation-ready export, and cross-view auto-rollback`
24. [x] `test(pipeline): verify pipeline keyring round-trip, expired rejection, and cross-view rollback`
25. [x] `docs(readme): document Phase 56 keyring rotation, override TTL, and cross-view rollback`
26. [x] `docs(progress): record Phase 56 implementation, Decision Log, and quality gates`
27. [x] `docs(roadmap): mark Phase 56 micro-tasks and acceptance criteria completed`

## Phase 57: Calibration Override Revocation Lists (CRL) & Tamper-Evident Hash-Chained Audit Ledger (Roadmap Item 48)

### 1. Objective & Scope

Phase 56 introduced multi-key HMAC rotation (`OverrideKeyring`), override TTL expiry (`expires_utc`), and cross-view-guided automatic rollback (`guard_crossview_or_rollback`). Phase 57 completes the UN R155 / ISO/SAE 21434 cybersecurity revocation and UN R157 DSSAD forensic chain-of-custody lifecycle for online self-calibration:

- **Configuration (`nearfield360.config.SelfCalConfig`, `configs/default.yaml`)**:
  - Add `require_signed_revocation_list` (default `True`) and `ledger_max_entries` (default `10000`, bounded `[1, 1000000]`).
- **Signed Calibration Override Revocation List (`nearfield360.selfcal.revocation`)**:
  - Add `RevocationTargetType` (`"override_sha256"`, `"key_id"`), `RevocationEntry`, and `SignedRevocationList` with canonical SHA-256 and HMAC-SHA256 integrity.
  - Implement `sign_revocation_list`, `verify_revocation_list`, `save_revocation_list`, `load_revocation_list`, `is_override_revoked`, and `append_revocation_entry` supporting both single-secret and `OverrideKeyring` verification.
- **Revocation Enforcement in Override Persistence (`nearfield360.selfcal.persistence`)**:
  - Extend `verify_calibration_override`, `load_signed_override`, `apply_signed_override_to_rig`, and `rotate_signed_override` with optional `revocation_list: SignedRevocationList | None` fail-closed enforcement.
- **Tamper-Evident Hash-Chained Audit Ledger (`nearfield360.selfcal.ledger`)**:
  - Add `LedgerEventType`, `CalibrationLedgerEntry`, `LedgerVerificationResult`, and `CalibrationAuditLedger` implementing SHA-256 hash chaining (`prev_hash` -> `entry_hash`), capacity enforcement (`max_entries`), JSON persistence, and cryptographic chain verification.
- **Pipeline Stage & Pipeline CLI (`nearfield360.selfcal.pipeline_stage`, `nearfield360.cli.pipeline`)**:
  - Extend `PipelineSelfCalReport` with `revocation_checked`, `ledger_entries_appended`, and `ledger_tip_hash`.
  - Extend `nearfield360 pipeline run` with `--selfcal-revocation-list` (`NEARFIELD360_SELFCAL_REVOCATION_LIST`) and `--selfcal-ledger`, failing closed on revoked overrides or tampered ledgers and recording `PRELOADED`, `CROSSVIEW_ROLLBACK`, and `EXPORTED` events.
- **Self-Cal CLI & 19-Check Compliance Audit (`nearfield360.cli.selfcal`)**:
  - Add `nearfield360 selfcal revoke` and `nearfield360 selfcal ledger-verify` subcommands.
  - Extend `nearfield360 selfcal audit` from 17 to 19 compliance checks covering CRL revocation enforcement and audit ledger hash-chain verification.

### 2. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `SelfCalConfig` validates `require_signed_revocation_list` and `ledger_max_entries` and matches `configs/default.yaml` | `uv run pytest tests/unit/test_config.py` |
| AC-2 | `SignedRevocationList` signs, verifies (single key & keyring), appends idempotently, rejects tampering, and identifies revoked overrides by `payload_sha256` or `key_id` | `uv run pytest tests/unit/selfcal/test_revocation.py` |
| AC-3 | `verify_calibration_override`, `load_signed_override`, `apply_signed_override_to_rig`, and `rotate_signed_override` fail closed on revoked overrides or keys | `uv run pytest tests/unit/selfcal/test_persistence.py` |
| AC-4 | `CalibrationAuditLedger` builds valid SHA-256 hash chains, persists/reloads JSON, enforces `max_entries`, and detects any mutated or reordered entry | `uv run pytest tests/unit/selfcal/test_ledger.py` |
| AC-5 | `nearfield360 selfcal revoke`, `selfcal ledger-verify`, and `pipeline run --selfcal-revocation-list / --selfcal-ledger` work end to end; `selfcal audit` passes 19/19 checks | `uv run pytest tests/unit/test_selfcal_cli.py tests/unit/test_pipeline_selfcal.py` |
| AC-6 | All local CI-parity checks and remote CI workflow runs pass 100% | `uv lock --check`, `uv run pre-commit run --all-files`, `uv run pytest`, `uv build`, remote CI green |

### 3. Validation Plan

1. Focused tests: `uv run pytest tests/unit/test_config.py tests/unit/selfcal tests/unit/test_selfcal_cli.py tests/unit/test_pipeline_selfcal.py tests/unit/test_pipeline_cli.py --cov=nearfield360.selfcal`.
2. Local CI parity: `uv lock --check`, `uv run pre-commit run --all-files --show-diff-on-failure`, `uv run pytest -q --cov=nearfield360`, `uv run nearfield360 release audit`, `uv build`, `uv run twine check dist/*`.
3. Remote CI: all 6 GitHub Actions jobs green on the phase branch Draft PR.

### 4. Exclusions

- External OCSP / network-hosted CRL distribution endpoints (file-backed signed CRL provided).
- Hardware TPM monotonic counter anchoring for the audit ledger (pure SHA-256 hash-chain JSON ledger provided).

### 5. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 57 override revocation list and audit ledger scope`
2. [x] `feat(config): add require_signed_revocation_list and ledger_max_entries to SelfCalConfig`
3. [x] `chore(config): add Phase 57 selfcal revocation and ledger defaults to configs/default.yaml`
4. [x] `test(config): verify SelfCalConfig revocation and ledger configuration validation`
5. [x] `feat(selfcal): add RevocationTargetType, RevocationEntry, and SignedRevocationList models`
6. [x] `feat(selfcal): implement sign_revocation_list and verify_revocation_list with keyring support`
7. [x] `feat(selfcal): implement CRL persistence, is_override_revoked, and append_revocation_entry`
8. [x] `test(selfcal): add unit tests for signed revocation list lifecycle and tamper rejection`
9. [x] `feat(selfcal): enforce revocation_list in override verify, load, apply, and rotate`
10. [x] `test(selfcal): verify fail-closed revocation enforcement in persistence module`
11. [x] `feat(selfcal): add LedgerEventType, CalibrationLedgerEntry, and LedgerVerificationResult models`
12. [x] `feat(selfcal): implement CalibrationAuditLedger hash-chaining, persistence, and verification`
13. [x] `test(selfcal): add unit tests for CalibrationAuditLedger chain integrity and tamper detection`
14. [x] `feat(selfcal): extend PipelineSelfCalReport with revocation and audit ledger telemetry`
15. [x] `feat(selfcal): export Phase 57 revocation and audit ledger symbols from package init`
16. [x] `feat(cli): add nearfield360 selfcal revoke subcommand`
17. [x] `feat(cli): add nearfield360 selfcal ledger-verify subcommand`
18. [x] `feat(cli): extend selfcal audit to 19 checks covering CRL revocation and audit ledger`
19. [x] `test(cli): verify selfcal revoke, ledger-verify, and 19-check compliance audit`
20. [x] `feat(pipeline): add --selfcal-revocation-list and --selfcal-ledger CLI options`
21. [x] `feat(pipeline): wire fail-closed CRL checking and hash-chained ledger recording in pipeline run`
22. [x] `test(pipeline): verify pipeline run CRL rejection and audit ledger chain persistence`
23. [x] `docs(readme): document Phase 57 revocation list and hash-chained audit ledger CLI usage`
24. [x] `docs(progress): record Phase 57 implementation, Decision Log, and quality gates`
25. [x] `docs(roadmap): mark Phase 57 micro-tasks and acceptance criteria completed`

## Phase 58: Signed Audit Ledger Checkpoints (Anti-Truncation Anchoring) & Revocation Verification CLI

### 1. Objective & Scope

Phase 57 added HMAC-signed calibration override revocation lists (`SignedRevocationList`) and a SHA-256 hash-chained audit ledger (`CalibrationAuditLedger`). While hash chaining detects internal mutation of existing entries, it cannot detect **tail truncation** (dropping recent `REVOKED_REJECTED` or `TAMPER_REJECTED` entries) or **full-ledger replacement** with a freshly built valid chain. Additionally, operators have `selfcal revoke` to write/append CRLs but no standalone `selfcal crl-verify` CLI command.

Phase 58 closes both gaps for UN R157 DSSAD / UN R155 chain-of-custody completeness:

- **Signed Audit Ledger Checkpoints (`nearfield360.selfcal.checkpoint`)**:
  - `SignedLedgerCheckpoint` Pydantic model (`schema_version`, `issuer`, `checkpoint_utc`, `key_id`, `entry_count`, `tip_hash`, `payload_sha256`, `hmac_sha256`).
  - `create_ledger_checkpoint`, `verify_ledger_checkpoint`, `save_ledger_checkpoint`, `load_ledger_checkpoint`, and `verify_ledger_against_checkpoint` supporting both single-secret and `OverrideKeyring` verification.
  - Detects: (a) invalid/tampered checkpoint HMAC, (b) ledger truncation (`entry_count < checkpoint.entry_count`), (c) full-ledger replacement or prefix fork (`entries[checkpoint.entry_count - 1].entry_hash != checkpoint.tip_hash`), and (d) valid post-checkpoint appends (`entry_count >= checkpoint.entry_count` with matching anchored hash).
- **Package Exports (`nearfield360.selfcal`)**:
  - Export `CHECKPOINT_SCHEMA_VERSION`, `SignedLedgerCheckpoint`, `create_ledger_checkpoint`, `verify_ledger_checkpoint`, `save_ledger_checkpoint`, `load_ledger_checkpoint`, and `verify_ledger_against_checkpoint`.
- **Self-Cal CLI & 21-Check Compliance Audit (`nearfield360.cli.selfcal`)**:
  - Add `nearfield360 selfcal ledger-checkpoint` to sign and persist an anti-truncation checkpoint anchor from a valid ledger.
  - Extend `nearfield360 selfcal ledger-verify` with optional `--checkpoint`, `--key`, and `--keyring` flags to verify the ledger against a signed checkpoint.
  - Add `nearfield360 selfcal crl-verify` to inspect and cryptographically verify a signed revocation list file on disk.
  - Extend `nearfield360 selfcal audit` from 19 to 21 compliance checks covering checkpoint anti-truncation anchoring and CRL verification.

### 2. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `SignedLedgerCheckpoint` signs and verifies with single key or `OverrideKeyring`, rejects tampering, and detects ledger truncation and prefix fork while allowing valid post-checkpoint appends | `uv run pytest tests/unit/selfcal/test_checkpoint.py` |
| AC-2 | `nearfield360 selfcal ledger-checkpoint` writes a verified checkpoint and `selfcal ledger-verify --checkpoint` accepts valid/appended ledgers and exits non-zero on truncated or replaced ledgers | `uv run pytest tests/unit/test_selfcal_cli.py` |
| AC-3 | `nearfield360 selfcal crl-verify` verifies valid CRLs (single key & keyring) and exits non-zero on tampered CRLs or unknown key IDs | `uv run pytest tests/unit/test_selfcal_cli.py` |
| AC-4 | `nearfield360 selfcal audit` passes 21/21 checks including signed checkpoint anti-truncation and CRL verification | `uv run nearfield360 selfcal audit` |
| AC-5 | All local CI-parity checks (`ruff`, `mypy --strict`, `pytest`, coverage, `release audit`, `uv build`, `twine`) and remote CI pass | Full CI suite |

### 3. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 58 signed ledger checkpoints and CRL verify CLI`
2. [x] `feat(selfcal): add SignedLedgerCheckpoint model and canonical payload helper`
3. [x] `feat(selfcal): implement create_ledger_checkpoint and verify_ledger_checkpoint`
4. [x] `feat(selfcal): implement checkpoint persistence and verify_ledger_against_checkpoint`
5. [x] `test(selfcal): verify signed ledger checkpoints and anti-truncation detection`
6. [x] `feat(selfcal): export Phase 58 ledger checkpoint symbols from package init`
7. [x] `feat(cli): add nearfield360 selfcal ledger-checkpoint subcommand`
8. [x] `feat(cli): support checkpoint verification in selfcal ledger-verify`
9. [x] `feat(cli): add nearfield360 selfcal crl-verify subcommand`
10. [x] `feat(cli): extend selfcal audit to 21 checks covering checkpoints and CRL verify`
11. [x] `test(cli): verify ledger-checkpoint, crl-verify, and 21-check selfcal audit`
12. [x] `docs(readme): document Phase 58 ledger checkpoint and CRL verification CLI`
13. [x] `docs(progress): record Phase 58 implementation, Decision Log, and quality gates`
14. [x] `docs(roadmap): mark Phase 58 micro-tasks and acceptance criteria completed`

## Phase 59: Pipeline Automatic Ledger Checkpoint Anchoring (`--selfcal-ledger-checkpoint`)

### 1. Objective & Scope

Phase 58 delivered `SignedLedgerCheckpoint` and the standalone `nearfield360 selfcal ledger-checkpoint` / `ledger-verify --checkpoint` CLI commands, but `nearfield360 pipeline run` still reads and appends `--selfcal-ledger` without verifying against or advancing a signed anti-truncation checkpoint. An attacker truncating the ledger between two pipeline runs would go undetected.

Phase 59 wires automatic checkpoint verification and advancement directly into `nearfield360 pipeline run`:

- **Pipeline Stage Telemetry (`nearfield360.selfcal.pipeline_stage`)**:
  - Extend `PipelineSelfCalReport` and `SurroundSelfCalStage.summary` with `ledger_checkpoint_verified: bool = False` and `ledger_checkpoint_saved: bool = False`.
- **Pipeline CLI (`nearfield360.cli.pipeline`)**:
  - Add `--selfcal-ledger-checkpoint` (`NEARFIELD360_SELFCAL_LEDGER_CHECKPOINT`) option; auto-enables `--selfcal`.
  - When `--selfcal-ledger-checkpoint` is set:
    - Require signing/verification material (`--selfcal-key` or `--selfcal-keyring`); fail closed if missing.
    - If the checkpoint file already exists, verify the loaded audit ledger against it **before** appending or modifying anything; fail closed on invalid signature, unknown `key_id`, tail truncation, or prefix fork.
    - Whenever the ledger is saved (including fail-closed override rejection events and end-of-run saves), re-sign and atomically update the checkpoint anchor.
- **Verification & Docs**:
  - Add pipeline integration tests covering first-run checkpoint creation, subsequent-run verification & append, fail-closed truncation rejection, and missing-key rejection.
  - Document `--selfcal-ledger-checkpoint` in `README.md`, record Phase 59 in `PROGRESS.md`, and mark roadmap complete.

### 2. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `PipelineSelfCalReport` exposes `ledger_checkpoint_verified` and `ledger_checkpoint_saved` defaulting to `False` | `uv run pytest tests/unit/selfcal/test_pipeline_stage.py` |
| AC-2 | `nearfield360 pipeline run --selfcal-ledger ... --selfcal-ledger-checkpoint ...` creates a signed checkpoint on first run and verifies + advances it on subsequent runs | `uv run pytest tests/unit/test_pipeline_selfcal.py` |
| AC-3 | `nearfield360 pipeline run` fails closed if the ledger is truncated or forked relative to an existing checkpoint, or if signing material is missing | `uv run pytest tests/unit/test_pipeline_selfcal.py` |
| AC-4 | All local CI-parity checks (`ruff`, `mypy --strict`, focused tests, audits, `uv build`, `twine`) and remote CI pass | Full CI suite |

### 3. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 59 pipeline automatic ledger checkpoint anchoring`
2. [x] `feat(selfcal): add checkpoint telemetry fields to PipelineSelfCalReport and summary`
3. [x] `feat(pipeline): add --selfcal-ledger-checkpoint CLI option`
4. [x] `feat(pipeline): verify and advance signed ledger checkpoint in pipeline run`
5. [x] `test(pipeline): verify pipeline checkpoint anchoring, append, and truncation fail-closed`
6. [x] `docs(readme): document --selfcal-ledger-checkpoint pipeline usage`
7. [x] `docs(progress): record Phase 59 implementation, Decision Log, and quality gates`
8. [x] `docs(roadmap): mark Phase 59 micro-tasks and acceptance criteria completed`

## Phase 60: Self-Calibration Forensic Ledger Query & Signed Compliance Bundle

### 1. Objective & Scope

Phases 57–59 established tamper-evident SHA-256 hash chaining (`CalibrationAuditLedger`), signed revocation lists (`SignedRevocationList`), signed anti-truncation checkpoints (`SignedLedgerCheckpoint`), and automatic pipeline anchoring (`--selfcal-ledger-checkpoint`). However, incident investigators and external UN R157 DSSAD / UN R155 auditors still lack:

1. A structured **forensic query & summary** API/CLI (`ledger-query`) to filter audit ledger entries by vehicle ID, event type, key ID, camera, and UTC time window.
2. A single portable, **HMAC-SHA256-sealed compliance bundle** (`SelfCalForensicBundle`) binding the full audit ledger, its signed checkpoint anchor, and an optional signed revocation list (CRL) so an external auditor or vSOC can verify the entire chain of custody offline in one step (`bundle-export` / `bundle-verify`).

### 2. Acceptance Criteria

| ID | Criterion | Verification Method |
|---|---|---|
| AC-1 | `filter_ledger_entries` & `summarize_ledger_entries` accurately filter by `vehicle_id`, `event_type`, `key_id`, `camera`, `since_utc`, and `until_utc` with strict timezone parsing | `uv run pytest tests/unit/selfcal/test_forensics.py` |
| AC-2 | `build_forensic_bundle` / `verify_forensic_bundle` cross-verify ledger hash chain, checkpoint anchor, optional CRL signature, and bundle HMAC (single key & `OverrideKeyring`), rejecting any tampered component or unknown `key_id` | `uv run pytest tests/unit/selfcal/test_forensics.py` |
| AC-3 | `nearfield360 selfcal ledger-query`, `bundle-export`, and `bundle-verify` execute cleanly in JSON and text modes and fail closed on invalid timestamps, missing keys, or tampered bundles | `uv run pytest tests/unit/test_selfcal_cli.py` |
| AC-4 | `nearfield360 selfcal audit` passes 23/23 checks covering forensic query and signed compliance bundle verification | `uv run nearfield360 selfcal audit` |
| AC-5 | All local CI-parity checks and remote CI workflow runs pass 100% | `uv lock --check`, `uv run pre-commit run --all-files --show-diff-on-failure`, `uv run pytest`, `uv build`, `uv run twine check dist/*`, remote CI green |

### 3. Validation & CI Plan

- Focused checks per commit: `uv run ruff check <file>`, `uv run mypy <file>`, and matching pytest file.
- Full local CI parity: `uv lock --check`, `uv run pre-commit run --all-files --show-diff-on-failure`, `uv run nearfield360 selfcal audit`, `uv run nearfield360 release audit`, `uv run pytest -q tests/unit/test_config.py tests/unit/selfcal tests/unit/test_selfcal_cli.py tests/unit/test_pipeline_selfcal.py tests/unit/test_pipeline_cli.py`, `uv build`, `uv run twine check dist/*`.
- Remote CI: push every 3–5 micro-commits, open Draft PR #48 stacked on PR #47, verify all 6 GitHub Actions jobs pass on `HEAD`.

### 4. Exclusions

- External HTTP upload / vSOC SIEM forwarding of forensic bundles (local portable JSON artifact provided).
- Asymmetric Ed25519/X.509 certificate chains (consistent HMAC-SHA256 + `OverrideKeyring` scheme preserved).

### 5. Micro-Task Breakdown

1. [x] `docs(roadmap): define Phase 60 forensic ledger query and signed bundle scope`
2. [x] `feat(selfcal): add parse_utc_timestamp helper with strict timezone handling`
3. [x] `feat(selfcal): add LedgerQueryFilter and LedgerQuerySummary models`
4. [x] `feat(selfcal): implement filter_ledger_entries with multi-criteria matching`
5. [x] `feat(selfcal): implement summarize_ledger_entries aggregation helper`
6. [x] `test(selfcal): test parse_utc_timestamp and invalid timestamp rejection`
7. [x] `test(selfcal): test filter_ledger_entries across vehicle, event, key, and camera`
8. [x] `test(selfcal): test filter_ledger_entries UTC time-window boundaries and summary`
9. [x] `feat(selfcal): add FORENSIC_BUNDLE_SCHEMA_VERSION and SelfCalForensicBundle model`
10. [x] `feat(selfcal): add _canonical_bundle_bytes helper binding component digests`
11. [x] `feat(selfcal): add _resolve_signing_key helper for secret and keyring modes`
12. [x] `feat(selfcal): implement build_forensic_bundle verifying ledger, checkpoint, and CRL`
13. [x] `feat(selfcal): implement verify_forensic_bundle with full cross-component validation`
14. [x] `feat(selfcal): implement save_forensic_bundle and load_forensic_bundle helpers`
15. [x] `test(selfcal): test build/verify/save/load forensic bundle with single key`
16. [x] `test(selfcal): test forensic bundle keyring rotation and unknown key rejection`
17. [x] `test(selfcal): test forensic bundle detects tampered ledger, checkpoint, CRL, and metadata`
18. [x] `test(selfcal): test forensic bundle validation errors and missing signing key`
19. [x] `feat(selfcal): export Phase 60 forensic query and bundle symbols from package init`
20. [x] `feat(cli): add nearfield360 selfcal ledger-query subcommand`
21. [x] `feat(cli): add nearfield360 selfcal bundle-export subcommand`
22. [x] `feat(cli): add nearfield360 selfcal bundle-verify subcommand`
23. [x] `feat(cli): add ledger-query check to selfcal audit (check 22)`
24. [x] `feat(cli): add signed forensic bundle check to selfcal audit (check 23)`
25. [x] `test(cli): update selfcal audit expected check count from 21 to 23`
26. [x] `test(cli): verify selfcal ledger-query JSON, table, and invalid filter handling`
27. [x] `test(cli): verify selfcal bundle-export and bundle-verify valid and tampered paths`
28. [x] `docs(readme): document ledger-query, bundle-export, and bundle-verify CLI usage`
29. [x] `docs(readme): update selfcal audit description from 21 to 23 checks`
30. [x] `docs(progress): record Phase 60 outcome, Decision Log, and local CI evidence`
31. [x] `docs(roadmap): mark Phase 60 micro-tasks and acceptance criteria completed`
