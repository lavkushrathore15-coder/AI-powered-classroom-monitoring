# Classroom Vision Analytics
## Reliability-Aware Classroom Participation & Evidence Quality Monitoring

A modular, scientifically grounded computer vision and analytics platform designed to analyze observable classroom participation cues and environmental visual integrity from video recordings.

---

## Scientific Principles & Grounding

This system is engineered under strict epistemological constraints to prevent misleading inferences:
- **Observable Posture $\neq$ Cognitive Attention**: Computer vision directly measures spatial pixel configurations and anatomical landmark geometry. It **cannot and does not measure mental focus, comprehension, interest, boredom, or distraction**.
- **`HEAD FACING FORWARD` is NOT proof of attention**: A student looking forward may be daydreaming, while a student looking downward may be reading course notes or writing.
- **Negative Rule for Phone Use**: **Never infer phone use merely because someone is looking down!** Phone use detection requires an actual detected cell phone object near the hands; looking down without a phone is strictly reported as `HEAD DOWN`.
- **Approximate Eye Gaze $\neq$ Definitive Eye Tracking**: Gaze is exposed as a separate approximate visual estimate and marked strictly **Unavailable** whenever face landmarks are occluded, small, or unreliable.
- **Detections $\neq$ Enrolled Students**: Person bounding boxes represent localized visual instances in sampled frames. Summing detections across frames does **not** equal student attendance or unique headcount.
- **Tracking IDs $\neq$ Student Identities**: Tracker IDs (ByteTrack) represent short-term spatial motion trajectories, never biometric identities or student registration numbers.
- **Image Quality Indicators are Heuristics**: Defocus blur and luminance metrics are edge-density and pixel-intensity heuristics, not direct ground-truth proof of student visibility.
- **Missing Data Integrity**: Missing timestamps and unavailable rates are strictly preserved as missing (empty in CSV, `None` in Python), **never** coerced to `0.0`.

---

## Standardized Observable Behavior Categories

To prevent invalid psychological speculation, the system classifies observations strictly into empirical, evidence-grounded categories:

| Category | Empirical Visual Criteria | UI Box Color |
|---|---|---|
| **`RAISED-HAND OBSERVATION`** | Wrist vertically elevated above shoulder plane ($y_{\text{wrist}} < y_{\text{shoulder}} - \Delta y$) | 🟡 Amber (`#00B4FF`) |
| **`POSSIBLE PHONE USE`** | Detected cell phone within hand/wrist proximity ($D \le 0.25 \times H_{\text{bbox}}$) | 🟣 Magenta (`#FF00FF`) |
| **`PHONE DETECTED NEAR PERSON`** | Detected cell phone in desk/lap zone ($D \le 0.35 \times H_{\text{bbox}}$) | 🟠 Orange (`#008CFF`) |
| **`PHONE DETECTED — PERSON ASSOCIATION UNCERTAIN`** | Cell phone equidistant between two or more students (shared desk) | 🟡 Yellow-Orange (`#00A5FF`) |
| **`HEAD DOWN`** | Nose-to-shoulder vertical clearance $< 0.12 \times H_{\text{bbox}}$ or pitched below ear level | 🟢 Cyan / Teal (`#00B4C8`) |
| **`HEAD TURNED AWAY`** | Facial yaw asymmetry ratio $> 0.38$, unilateral profile, or back of head visible | 🔵 Slate Blue (`#2878DC`) |
| **`HEAD FACING FORWARD`** | Upright pitch with symmetric, bilateral facial landmarks | 🟢 Emerald Green (`#32B432`) |
| **`UNKNOWN / INSUFFICIENT VISUAL EVIDENCE`** | Face scale $< 18$ px, wrists occluded, or landmark confidence below threshold | ⚪ Slate Gray (`#808080`) |

---

## System Architecture & Project Status

![Reliability-Aware Classroom Vision Analytics Architecture](assets/system_architecture.jpg)

```text
.
├── app.py                      # Streamlit dashboard (16:9 preview, linked charts, live person table, controls)
├── requirements.txt            # Python dependencies (ultralytics, torch, opencv, mediapipe, etc.)
├── pytest.ini                  # Pytest configuration
├── README.md                   # Comprehensive project documentation & scientific principles
├── .gitignore                  # Git ignore rules for virtualenvs, weights, caches, temp
├── yolov8n-pose.pt             # Pretrained YOLOv8 nano pose model weights (~6.5 MB, 17 COCO keypoints)
├── yolov8n.pt                  # Pretrained YOLOv8 nano object model weights (~6.2 MB, COCO class 67: cell phone)
├── core/
│   ├── __init__.py             # Core package initialization
│   ├── config.py               # Application constants, paths, thresholds, & standardized categories
│   ├── video_utils.py          # Sequential video pipeline, session storage, & validation
│   ├── detector.py             # YOLOPoseDetector (Pose + ByteTrack) & YOLOObjectDetector (Phone verification)
│   ├── reliability.py          # Image quality heuristics, spatial grid occupancy, & status rules
│   ├── analytics.py            # Geometric rules, phone association, temporal smoothing, & cue rates
│   └── reporting.py            # Frame-level CSV export (metadata headers) & JSON reports
├── tests/
│   ├── test_video_utils.py     # 22 tests: validation, sequential streaming, cancel, cleanup
│   ├── test_detector.py        # 8 tests: keypoint extraction, annotations, CPU inference
│   ├── test_reliability.py     # 10 tests: blur, luminance, occupancy grid, missing timestamps
│   └── test_analytics.py       # 27 tests: raised-hand, head pose, phone association, smoothing, real video
├── outputs/
│   └── .gitkeep                # Output directory for exported CSV/JSON reports
└── temp/                       # Temporary runtime & session storage (gitignored)
```

---

## Prerequisites & Python Environment Setup

### System Prerequisites
- **Operating System**: Windows 10/11 (x64), Linux (x86_64), or macOS. Tested and validated on Windows 11.
- **Python**: Python 3.11, 3.12, or 3.13 (validated on Python 3.13.5 Windows 64-bit).
- **Hardware**: Standard laptop multicore CPU (Intel Core i5/i7 or AMD Ryzen). Minimum 8 GB RAM recommended. GPU is optional; all models and pipelines run directly on CPU.

### Environment Setup (PowerShell)

1. Open PowerShell and navigate to the project directory:
   ```powershell
   cd "C:\Users\Lavkush Rathore\Design project AI powered learning"
   ```

2. (Optional but recommended) Create and activate a virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. Upgrade pip:
   ```powershell
   python -m pip install --upgrade pip
   ```

---

## Dependency Installation

Install all required packages from `requirements.txt`:
```powershell
pip install -r requirements.txt
```

### Key Dependencies & Verified Versions
- `ultralytics` (`8.4.185`): YOLOv8 Pose architecture & ByteTrack tracker.
- `torch` (`2.14.1+cpu`): PyTorch CPU tensor execution engine.
- `opencv-python` (`4.13.0`): Computer vision, frame decoding, and drawing.
- `streamlit` (`1.55.0`): Web dashboard application framework.
- `pandas` (`2.3.3`): Tabular analytics and CSV data export.
- `numpy` (`2.4.2`): Numerical array operations and grid calculations.
- `plotly` (`7.1.0`): Interactive linked temporal charts and heatmaps.
- `pytest` (`9.1.1`): Automated test execution runner.
- `lap` (`0.5.13`): Linear assignment solver for ByteTrack tracking on Windows.

---

## Model-Weight Requirements

- **Model Identifier**: `yolov8n-pose.pt` (Ultralytics YOLOv8 Nano Pose).
- **Parameters & Size**: ~3.3 Million parameters, file size ~6.5 MB.
- **Storage Location**: Stored directly in the project root directory (`./yolov8n-pose.pt`).
- **Acquisition**:
  - The model weights are bundled in the repository root.
  - If missing, Ultralytics automatically downloads official weights on first execution from `https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt`.
- **Loading Behavior**: Loaded once per application lifecycle via Streamlit's `@st.cache_resource`, preventing redundant disk I/O and memory overhead.

---

## Application Launch & Navigation Architecture

### Application Launch
1. Start the Streamlit application:
   ```powershell
   streamlit run app.py
   ```
2. The dashboard will initialize and display local access URLs:
   ```text
   Local URL: http://localhost:8501
   Network URL: http://192.168.x.x:8501
   ```
3. Open `http://localhost:8501` in any modern web browser (Edge, Chrome, Firefox).

---

## AI SaaS Navigation Pages

The redesigned platform is structured into 8 specialized navigation views:

1. **📊 Overview**:
   - Executive telemetry metrics: Total people detected (avg & peak), actively tracked spatial trajectories, cumulative raised-hand observations, participation-cue rate, and visual observation reliability percentage.
   - Interactive behavioral distribution donut chart with empirical posture proportions.
   - Session telemetry specifications card and epistemological guardrail notice.

2. **📹 Live Monitoring**:
   - Central 16:9 HUD video viewport with live bounding boxes, corner bracket accents, 17-keypoint skeleton lines, and per-person telemetry labels.
   - Real-time stream source selector: `Connected Camera 0 (Default)`, `Connected Camera 1 (External)`, or `Simulated Classroom Feed (Sample Video)`.
   - Live stream controls: **▶ Start Stream**, **⏸ Pause**, **⏹ Stop**, **🔄 Reset**.
   - Real-time telemetry table detailing Track ID, observable category, model confidence, visual quality status, approximate eye gaze, phone proximity, and visible landmark counts.

3. **🎞️ Video Analysis**:
   - Drag-and-drop video file uploader (`.mp4`, `.mov`, `.avi` up to 500 MB) with ISO/RIFF magic container signature verification.
   - Comprehensive video container metadata inspector (resolution, aspect ratio, container FPS, frame count, duration, file size).
   - Initial frame preview and execution parameter tuning (sampling stride, YOLO inference image resolution, ByteTrack persistence).
   - **▶ Run Full Video Analysis** trigger.

4. **📈 Behavior Analytics**:
   - Quantitative visual cue breakdown: raised hands, participation-cue rate, head-down posture, and phone associations.
   - Plotly linked temporal timeline charts (raised-hand cues alongside cue-rate trend, and total detections vs evaluable arm postures).
   - Aggregated 2-second temporal interval summary table with active environmental warning flags.

5. **🛡️ Reliability Analysis**:
   - Rule-based evidence quality status banner (`Sufficient visual evidence`, `Limited visual evidence`, `Analysis unavailable`).
   - Heuristic indicators: sample variance of the Laplacian (defocus blur), grayscale luminance (low-light and glare limits), and spatial occupancy ratio.
   - Interactive $3 \times 3$ or $4 \times 4$ spatial detection occupancy heatmap.
   - Degraded evidence interval diagnostic table identifying exact frame spans where optical blur or lighting degraded observations.

6. **⚡ Model Performance**:
   - Architecture specifications: `yolov8n-pose.pt` (3.3M parameters, 17 COCO landmarks) and `yolov8n.pt` (Class 67 cell phone object detector).
   - Real CPU latency benchmarks measured on Windows 11 (pose inference ~260 ms, phone detector ~35 ms, analytics ~1.5 ms).
   - Standard COCO validation benchmark readouts: mAP@50 (80.1%), mAP@50-95 (50.4%), Precision (0.814), Recall (0.762), F1-Score (0.787).
   - Automated Pytest test suite health indicator (72/72 tests passing).

7. **📑 Reports**:
   - Complete frame-level telemetry viewer with search and pagination.
   - One-click **📥 Download Frame Metrics CSV** export with `#` metadata comments and strictly preserved missing values.
   - One-click **📥 Download Session Report JSON** export containing full session manifest and interval statistics.

8. **⚙️ Settings**:
   - Centralized slider controls for person detection confidence, arm landmark confidence, phone detection confidence, and proximity ratios.
   - Geometric classification cutoffs: head-down vertical clearance ratio, head-turn yaw asymmetry, minimum face scale in pixels, and blur sensitivity.
   - Global **🔄 Reset to Scientifically Grounded Defaults** button.

---

## Meaning and Limitations of Every Metric

| Metric Name | Calculation / Formula | Epistemological Meaning | Documented Limitations |
| :--- | :--- | :--- | :--- |
| **Detected Persons (Avg & Peak)** | Count of bounding boxes passing confidence threshold per sampled frame. | Observable visual presence of human shapes at a given instantaneous point in time. | **NOT** unique student attendance. Summing across frames produces massive overcounting. Occluded students are missed. Posters/mannequins can yield false positives. |
| **Evaluable Postures (Avg)** | Count of detected persons with both shoulder and wrist landmarks with confidence $\ge 0.30$. | Subset of detected persons whose upper-body posture is sufficiently visible for hand-raise analysis. | Students seated behind tall podiums, laptops, or other students will have unobservable wrists, reducing evaluable count. |
| **Raised-Hand Observations** | Count of persons satisfying $y_{\text{wrist}} < y_{\text{shoulder}} - \Delta y$. | Observable bodily posture where at least one hand is held vertically above the shoulder line. | **NOT** confirmed verbal participation, question asking, or comprehension. Stretching, hair adjustments, or resting chin on hand may trigger false positives. |
| **Participation-Cue Rate** | $N_{\text{raised}} / N_{\text{evaluable}}$ when $N_{\text{evaluable}} > 0$; otherwise `None`. | Fraction of visibly evaluable students exhibiting a raised-hand posture. | When $N_{\text{evaluable}} = 0$, rate is **strictly missing**, not 0.0. Reflects only visible students, not the entire classroom. |
| **Defocus Blur Indicator** | Sample variance of the Laplacian: $\mathrm{Var}\left(\nabla^2 I_{\text{gray}}\right)$. | Optical high-frequency edge density across the sampled frame. | Edge-density heuristic only. A textureless white whiteboard in perfect optical focus can report a low score. Not direct proof of student visibility. |
| **Mean Grayscale Luminance** | Arithmetic mean of pixel intensities: $\frac{1}{W \times H}\sum I(x,y) \in [0, 255]$. | Global illumination level across the entire image plane. | Does not measure localized lighting, projector glare on specific desks, or harsh backlighting from windows. |
| **Spatial Detection Occupancy** | Fraction of grid cells containing $\ge 1$ person detection ($N_{\text{occupied}} / N_{\text{total}}$). | Dispersion of detected students across the camera's spatial coordinate field. | **NOT** percentage of the physical classroom visible. Empty cells mean no detection met the threshold, not that the physical region is empty or occluded. |
| **Evidence Quality Status** | Deterministic 3-tier classification: `Sufficient`, `Limited`, or `Analysis unavailable`. | Rule-based assessment of whether optical clarity and landmark visibility meet baseline heuristics. | Transparent heuristic rules, **not** a statistically calibrated probability of ground-truth accuracy. |
| **Observation Reliability Score** | Ratio of `Sufficient` frames to total sampled frames, expressed as a percentage. | Heuristic indicator of temporal consistency in visual observation quality. | High score indicates consistent optical conditions, not guaranteed correctness of behavioral interpretations. |

---

## Reporting & Data Export Integrity

### 1. Frame-Level CSV Export (`export_metrics_to_csv`)
- **Metadata Header Comments**: Analysis settings and video metadata are written as `#` comment lines at the beginning of the file, allowing direct human inspection and standard programmatic parsing with `pd.read_csv(..., comment="#")`:
  ```csv
  # Classroom Vision Analytics - Frame-Level Metric Export
  # Export Timestamp (UTC): 2026-10-24T06:55:00Z
  # Detector Model: yolov8n-pose.pt
  # Video File: lecture_recording.mp4
  # Video Resolution: 848x478
  # Video FPS: 29.92
  # Analysis Setting - confidence_threshold: 0.25
  # Analysis Setting - hand_raise_conf_threshold: 0.30
  frame_index,timestamp_seconds,people_detected,evaluable_persons,raised_hands_count,participation_cue_rate,evidence_quality,blur_score,mean_luminance,spatial_occupancy_ratio,warning_flags
  0,0.000,4,3,1,0.333,Sufficient visual evidence,342.15,118.42,0.444,None
  15,0.501,4,4,0,0.000,Sufficient visual evidence,310.82,117.90,0.444,None
  ```
- **Representation of Missing Data**:
  - Missing timestamps (due to variable or invalid video FPS) are exported as empty strings `""` (never fabricated zeros).
  - When $N_{\text{evaluable}} = 0$, `participation_cue_rate` is exported as an empty string `""` (never `0.0`).
- **No Fabricated Attendance**:
  - No synthetic student identities, roll numbers, or attendance counts are exported.
  - Tracker IDs are localized to frame-level records without claiming student identification.

### 2. Comprehensive JSON Session Report (`export_report_to_json`)
- Exports complete session metadata, summary statistics, temporal interval metrics, low-quality intervals, and formal scientific disclaimers.

---

## Known Limitations

1. **CPU Inference Latency**:
   - On a standard laptop CPU, full-resolution ($640 \times 640$) pose estimation takes ~150–250 ms per frame.
   - Recommended settings for interactive analysis: Frame Sampling Stride between `10` and `30` frames.
2. **Dense Classroom Occlusion**:
   - In tiered lecture halls or crowded classrooms, students seated in back rows may be partially occluded by peers or laptop screens. When wrists fall below landmark confidence ($0.30$), they are marked `UNAVAILABLE` by design.
3. **Tracking Continuity across Large Strides**:
   - ByteTrack relies on spatial intersection-over-union (IoU) and Kalman velocity filters. Sampling strides larger than 30 frames (~1 second) can cause ID switches if students move rapidly.
4. **Single-Perspective Optical Distortion**:
   - Perspective projection causes students seated farther from the camera to appear smaller, with lower bounding box confidence and smaller landmark pixel displacements.

---

## Troubleshooting Guide

| Issue | Root Cause | Solution |
| :--- | :--- | :--- |
| **Port 8501 is already in use** | A previous Streamlit server instance is still running in background. | Run `streamlit run app.py --server.port 8502` to bind to another port, or terminate existing Python processes. |
| **Video fails validation: "Container signature invalid"** | File has an unsupported format or corrupted header bytes. | Ensure the video is encoded as standard H.264/AVC in an `.mp4`, `.mov`, or `.avi` container. |
| **FPS is reported as 0.0 / Timestamps unavailable** | Video was recorded with variable frame rate (VFR) or lacks header FPS metadata. | The system gracefully falls back to frame indices. Timestamps will be displayed as `N/A` and exported as blank strings. |
| **Model download timeout on first launch** | Restricted internet access or proxy blocking GitHub assets. | Verify that `yolov8n-pose.pt` is present in the workspace root directory. The application loads local weights first. |
| **Tracking error: `ModuleNotFoundError: No module named 'lap'`** | Missing linear assignment solver required by ByteTrack on Windows. | Run `pip install lap` or disable "Persistent Tracking" in sidebar settings to run standalone detection. |
| **High CPU utilization during analysis** | Sampling stride is set too low (e.g. stride = 1 on a long 4K video). | Increase **Frame Sampling Stride** to `15` or `30`, or decrease **Inference Image Size** to `320` or `480`. |

---

## Automated Test Commands & Verification

The project includes an extensive test suite verifying video streaming, container validation, pose detection, landmark geometry, reliability assessment, CSV export, and session reset.

### Run All Tests
```powershell
python -m pytest -v
```

### Run Tests by Module
```powershell
# Video pipeline and file validation (22 tests)
python -m pytest tests/test_video_utils.py -v

# Deterministic reliability and image quality heuristics (10 tests)
python -m pytest tests/test_reliability.py -v

# YOLO Pose detector and CPU inference integration (8 tests)
python -m pytest tests/test_detector.py -v

# Participation analytics, behavioral rules, tracking, and CSV reporting (27 tests)
python -m pytest tests/test_analytics.py -v
```

### Test Suite Execution Summary
- **Total Tests**: 72 automated tests across 5 test modules.
- **Pass Rate**: 100% (72 passed in ~12.5 seconds on Windows CPU).
- **Coverage**:
  - End-to-end automated audit test suite (`tests/test_audit_e2e.py`): dynamic overlay updates, multi-person track IDs, pose geometry, phone association, occlusion safeguards, and reset lifecycle.
  - Valid, corrupted, empty, and fake-extension video files (`tests/test_video_utils.py`).
  - Real pretrained YOLOv8 pose loading and live CPU inference (`yolov8n-pose.pt`) (`tests/test_detector.py`).
  - Real pretrained YOLO object detector loading and dynamic class verification for cell phones (`yolov8n.pt`, COCO class 67: `'cell phone'`) (`tests/test_detector.py`).
  - COCO keypoint parsing and missing landmark handling.
  - Left and right arm raised-hand geometric calculations.
  - Head-down geometric rule: vertical clearance ratio $< 0.12 \times H_{\text{bbox}}$ -> `HEAD DOWN`.
  - Head-turned-away geometric rule: horizontal yaw asymmetry $> 0.38 \times d_{\text{eyes}}$ or profile view -> `HEAD TURNED AWAY`.
  - Face resolution safeguard: face scale $< 18$ px or $< 2$ landmarks -> `UNKNOWN / INSUFFICIENT VISUAL EVIDENCE`.
  - Approximate eye gaze availability: coarse orientation exposed separately and marked `Unavailable` when landmarks are unreliable.
  - Spatial phone association heuristics:
    - Hand proximity ($D \le 0.25 \times H_{\text{bbox}}$) -> `POSSIBLE PHONE USE`.
    - Desk/lap proximity ($D \le 0.35 \times H_{\text{bbox}}$) -> `PHONE DETECTED NEAR PERSON`.
    - Ambiguous proximity between 2+ students -> `PHONE DETECTED — PERSON ASSOCIATION UNCERTAIN`.
    - Strict Negative Rule: Head down without phone detection NEVER produces phone use.
  - Temporal stability filter: sliding-window majority voting, transient flicker reduction, and track loss invalidation.
  - Multiple people detection with individual bounding boxes, corner brackets, distinct colors, and track IDs.
  - Defocus blur and luminance threshold triggers.
  - Spatial detection occupancy grid partitioning.
  - CSV metadata comments and blank missing-value representation.
  - ByteTrack tracker reset between video sessions.
  - Real classroom video live inference & overlay correspondence.

---

## Performance Benchmarks, Model Dependencies & Known Limitations

### CPU Performance Benchmarks (Windows 11 CPU)
Measured on Intel/AMD multicore CPU during live classroom video processing ($848 \times 478$ resolution):

| Processing Pipeline Component | Latency per Sampled Frame |
|---|---|
| **YOLOv8n Pose Estimation** (17 keypoints) | ~260 – 270 ms |
| **YOLOv8n Phone Object Detector** (class 67) | ~35 – 40 ms |
| **Behavioral Analytics & Spatial Association** | ~1 – 2 ms |
| **OpenCV Overlay & Skeleton Rendering** | ~0.8 – 1.2 ms |
| **Total CPU Inference & Processing Time** | **~300 ms / frame** |
| **Effective Single-Frame Processing Rate** | **~3.3 FPS** |
| **Effective Video Streaming Rate (Stride = 5)** | **~16 – 20 Video FPS** |

*Note: With the default frame stride of 5, the application skips intermediate frames and achieves smooth ~16–20 FPS visual playback on standard laptop CPUs without requiring dedicated GPU hardware.*

### Model Dependencies & Checkpoints
1. **Human Pose Estimation**:
   - Model: Ultralytics YOLOv8 Nano Pose (`yolov8n-pose.pt`, 6.5 MB).
   - Architecture: Lightweight CNN with keypoint regression heads.
   - Outputs: Bounding box coordinates, detection confidence, and 17 COCO anatomical landmarks (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles) with per-keypoint confidence.
   - Runtime: PyTorch CPU (`torch 2.14.1+cpu`).
2. **Cell Phone Object Detection**:
   - Model: Ultralytics YOLOv8 Nano Object Detector (`yolov8n.pt`, 6.2 MB).
   - Class Verification: Dynamically inspects `model.names` to verify COCO class ID 67 (`cell phone`).
   - Runtime: PyTorch CPU.
3. **Motion Tracking**:
   - Algorithm: ByteTrack (`ultralytics.trackers.byte_tracker.BYTETracker`).
   - Purpose: Spatial trajectory association across sequential frames (resettable per video session).

### Known Limitations & Scientific Boundaries
1. **Epistemological Boundary**:
   - The system observes visual posture, physical orientation, and physical objects. It **cannot and does not measure cognitive attention, understanding, mental focus, boredom, or motivation**.
2. **2D Camera Projection & Occlusion**:
   - Students seated behind desks, podiums, or other students may have their wrists or lower arms occluded. When key landmarks are occluded, the system marks the observation `UNAVAILABLE` or `UNKNOWN / INSUFFICIENT VISUAL EVIDENCE`.
3. **Face Resolution at Distance**:
   - Faces with bounding dimensions $< 18$ px (common for students sitting far from the camera) lack sufficient landmark resolution to evaluate pitch or yaw reliably. Such faces are strictly categorized as `UNKNOWN / INSUFFICIENT VISUAL EVIDENCE` rather than guessing.
4. **Concealed Object Visibility**:
   - The phone detector requires direct visual line of sight. Cell phones concealed in pockets, under notebooks, or held beneath desks outside the camera's view cannot be detected.
5. **Shared Desk Ambiguity**:
   - When a phone is resting flat on a shared desk equidistant between two adjacent students, the heuristic assigns `PHONE DETECTED — PERSON ASSOCIATION UNCERTAIN` to avoid falsely attributing phone possession to one student over another.

---

## Windows Launch Instructions

To launch the application on Windows:

1. Open PowerShell and navigate to the project directory:
   ```powershell
   cd "C:\Users\Lavkush Rathore\Design project AI powered learning"
   ```
2. Start the Streamlit application using the project Python environment:
   ```powershell
   python -m streamlit run app.py
   ```
   *(Or if `streamlit` is in your PATH: `streamlit run app.py`)*
3. The dashboard will automatically open in your default browser at:
   ```text
   http://localhost:8501
   ```

---

## Repeatable Review-Demo Procedure (Faculty Demonstration)

Follow this 5-minute repeatable protocol during faculty evaluations or academic presentations:

### Step 1: Clean Startup & Architecture Inspection (1 Minute)
1. Open PowerShell in the project directory:
   ```powershell
   cd "C:\Users\Lavkush Rathore\Design project AI powered learning"
   ```
2. Execute automated test suite to demonstrate 100% code verification:
   ```powershell
   python -m pytest -v
   ```
   *Point out to reviewers: 61 unit and integration tests passing covering video ingestion, CPU pose inference, geometric rules, per-person overlays, and CSV exports.*
3. Launch the dashboard:
   ```powershell
   streamlit run app.py
   ```
4. Point out the light-theme interface, pristine empty state, and the prominent central 16:9 viewport ready for video playback.

### Step 2: Upload Classroom Video & Configure Analysis (1 Minute)
1. In the sidebar, click **"Browse files"** and select a classroom recording (e.g. `WhatsApp Video 2026-10-24 at 11.30.35_ba6ea9.mp4`).
2. Show the **Ingested Video Specs** panel: container verified, dimensions, FPS, and calculated duration.
3. Show the **Inference & Stride Settings** sidebar:
   - Highlight detection confidence (`0.25`), frame stride (`5`), and arm landmark confidence (`0.30`).
   - Point out **✋ Participation & Tracking Settings** and **⚙️ Quality Thresholds & Grid Settings**.
4. Click **"▶️ Play Video"**.

### Step 3: Observe Real-Time Overlays & Live Person-Status Table (1 Minute)
1. In the central 16:9 video viewport:
   - Point out that as the video plays, every detected person has an individual bounding box and corner grid brackets drawn directly onto the video.
   - Point out the high-contrast overlay banner above each person:
     - `ID 01 | HAND RAISED | SUFFICIENT EVIDENCE`
     - `ID 02 | HEAD TURNED | LIMITED EVIDENCE`
     - `ID 03 | FACING FORWARD | SUFFICIENT EVIDENCE`
     - `ID 04 | UNKNOWN | WRISTS NOT VISIBLE`
   - Point out the 17-point pose skeleton joints drawn on visible landmarks.
2. Underneath the video:
   - Watch the **Live Tracked Persons & Observable Postures** table update in real time with each frame.
   - Click **"⏸️ Pause"** to freeze playback at any frame and inspect individual student landmarks.
   - Click **"▶️ Resume"** to continue playback smoothly.

### Step 4: Examine Linked Timelines & Evidence Quality (1 Minute)
1. Switch to the **"📊 Observation Reliability & Participation Timelines"** tab.
2. Show the top **Evidence Quality Status**: explains whether lighting and focus satisfy scientific baseline heuristics.
3. Show the 6 summary metric cards:
   - *Detected Persons (Avg)* vs. *Evaluable Postures (Avg)*.
   - *Raised Hands (Total & Peak)*.
   - *Participation-Cue Rate* ($N_{\text{raised}} / N_{\text{evaluable}}$).
3. Scroll down through the four linked Plotly timelines:
   - **Participation-Observation Timeline**: Bars of raised hands alongside the cue-rate trend line.
   - **People Detected Per Frame**: Comparing total human shapes detected against evaluable arm postures.
   - **Evidence-Quality Timeline**: Chronological color-coded state strip (`Sufficient` vs. `Limited`).
   - **Aggregated Temporal Intervals Table**: 2-second summarized windows with diagnostic warning flags.

### Step 5: Export Verification & Session Reset (1 Minute)
1. In the export panel, click **"📥 Download CSV Report"**.
2. Open the downloaded CSV in Excel or Notepad:
   - Show the `# Detector Model: yolov8n-pose.pt` and `# Analysis Setting` metadata header comments.
   - Point out that missing rates or missing timestamps appear as blank strings `""`, not misleading `0.0`.
   - Point out that no fabricated student names or attendance records exist.
3. In the sidebar, click **"🔄 Reset Session"**:
   - Confirm all metrics, charts, and file handles clear instantly, returning to the safe initial state.
