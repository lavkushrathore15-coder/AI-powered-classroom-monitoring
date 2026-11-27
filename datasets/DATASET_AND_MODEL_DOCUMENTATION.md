# Dataset and Model Documentation — AI-Powered Classroom Monitoring System

## 1. Dataset Information

### COCO Dataset
The **COCO (Common Objects in Context)** dataset was used upstream by Ultralytics to pretrain the **YOLOv8n** object detection model across **80 object classes**. In this application, detections from YOLOv8n are filtered to **COCO class ID `67` (`cell phone`)** to identify mobile phones.

### COCO Keypoints Dataset
The **COCO Keypoints** dataset was used upstream by Ultralytics to pretrain the **YOLOv8n-Pose** model. It defines **17 human body keypoints** (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, and ankles), which this system uses for geometric posture and body-position analysis.

### Dataset Usage Clarification
* These datasets were used by Ultralytics to pretrain the downloaded model weights.
* We did not personally collect or annotate these datasets.
* We did not train or fine-tune our own model on any custom dataset.
* The complete COCO datasets are not included in this project repository.

---

## 2. Models and Tracking

| Component | Purpose |
| :--- | :--- |
| **YOLOv8n** | Detects objects, filtered to mobile phones (`cell phone`, class ID `67`) |
| **YOLOv8n-Pose** | Detects people (`person`, class ID `0`) and 17 human body keypoints |
| **ByteTrack** | Tracks detected individuals across video frames using temporary IDs |

The project uses the pretrained model weight files **`yolov8n.pt`** and **`yolov8n-pose.pt`**. **ByteTrack** is an inference-time multi-object tracking algorithm configured through Ultralytics (`tracker="bytetrack.yaml"`), not a dataset or a separately trained deep-learning model.

---

## 3. Actual Formulas Used in the Project

In OpenCV image coordinates, the origin $(0,0)$ is at the top-left corner, so vertical coordinate $y$ increases downward. Keypoints require a minimum visibility confidence of $0.30$ unless noted otherwise, and distances scale by person bounding-box height $h = \max(1.0,\; y_2 - y_1)$.

### A. Raised-Hand Detection (`core/analytics.py`)
$$y_{\text{wrist}} < y_{\text{shoulder}} - (r_{\text{margin}} \times h)$$

* **Variables:** $y_{\text{wrist}}$ is the vertical coordinate of the left or right wrist (landmarks `9`, `10`); $y_{\text{shoulder}}$ is the corresponding shoulder coordinate (landmarks `5`, `6`); $h$ is the person bounding-box height; $r_{\text{margin}}$ is the configurable vertical margin ratio (default $0.0$). Both keypoints require confidence $\ge 0.30$.
* **What it determines:** Identifies an arm as **Raised** when the wrist lies vertically above the shoulder plane; missing or occluded wrists are recorded as `Unavailable` rather than lowered.

### B. Head Position Analysis (`core/analytics.py`)
Evaluated only when at least 2 facial keypoints are visible and the facial landmark span $\max(w_{\text{face}}, h_{\text{face}}) \ge 18\text{ px}$ (`DEFAULT_MIN_FACE_SIZE_PX = 18`).

**Head-Down Conditions:**
$$R_{\text{clearance}} = \frac{y_{\text{mid-shoulder}} - y_{\text{nose}}}{h} < 0.12 \qquad \text{or} \qquad R_{\text{pitch}} = \frac{y_{\text{nose}} - y_{\text{mid-ear}}}{h} > 0.14$$

**Head-Turned Condition** *(when both eyes and nose are visible with $|x_{\text{right-eye}} - x_{\text{left-eye}}| > 3.0\text{ px}$)*:
$$R_{\text{yaw}} = \frac{\left|x_{\text{nose}} - \frac{x_{\text{left-eye}} + x_{\text{right-eye}}}{2}\right|}{\left|x_{\text{right-eye}} - x_{\text{left-eye}}\right|} > 0.38$$

* **Variables:** $y_{\text{nose}}, y_{\text{mid-shoulder}}, y_{\text{mid-ear}}$ are the vertical positions of the nose (`0`), average shoulders (`5, 6`), and average ears (`3, 4`); $x_{\text{nose}}, x_{\text{left-eye}}, x_{\text{right-eye}}$ are the horizontal positions of the nose and eyes (`1, 2`). Thresholds are `DEFAULT_HEAD_DOWN_RATIO = 0.12`, ear pitch `0.14`, and `DEFAULT_HEAD_TURN_RATIO = 0.38`.
* **What it determines:** Classifies head posture as `HEAD DOWN`, `HEAD TURNED AWAY` (also triggered by unilateral eye/ear profile views), or `HEAD FACING FORWARD`.

### C. Phone Proximity Analysis (`core/analytics.py`)
$$D_{\text{wrist}} = \frac{\sqrt{(x_c - x_w)^2 + (y_c - y_w)^2}}{h}$$

* **Variables:** $(x_c, y_c)$ is the center of a detected phone box (class `67`); $(x_w, y_w)$ is a visible wrist keypoint (confidence $\ge 0.25$); $h$ is the person bounding-box height. A secondary fallback check uses bounding-box distance $D_{\text{bbox}}$ relative to `DEFAULT_PHONE_PROXIMITY_RATIO = 0.35`.
* **What it determines:** Associates a detected phone with a person as **`POSSIBLE PHONE USE`** when $D_{\text{wrist}} \le 0.25$, or **`PHONE DETECTED NEAR PERSON`** when $D_{\text{wrist}} \le 0.35$ (or $D_{\text{bbox}} \le 0.35$). If two nearby people differ in distance by $< 0.10$, the match is marked uncertain (`PHONE DETECTED — PERSON ASSOCIATION UNCERTAIN`).

### D. Participation Rate (`core/analytics.py`, `app.py`)
$$\text{Participation Rate (\%)} = \left(\frac{N_{\text{raised}}}{N_{\text{evaluable}}}\right) \times 100, \qquad N_{\text{evaluable}} = N_{\text{raised}} + N_{\text{lowered}}$$

* **Variables:** $N_{\text{raised}}$ is the number of detected persons with a raised hand in the frame; $N_{\text{lowered}}$ is the number with lowered evaluable arms; $N_{\text{evaluable}}$ excludes persons whose wrists are occluded or unavailable.
* **What it determines:** Measures the share of observable raised-hand cues among evaluable students per frame (calculated internally as a ratio when $N_{\text{evaluable}} > 0$ and formatted as a percentage in the dashboard).

### E. Temporal Smoothing (`core/analytics.py`)
$$V_{\text{required}} = \left\lceil \frac{k}{2} \right\rceil$$

* **Variables:** $k \le 3$ (`DEFAULT_TEMPORAL_SMOOTHING_FRAMES = 3`) is the number of recent frames stored in a sliding window for a given ByteTrack ID; $V_{\text{required}}$ is the minimum vote count needed for majority confirmation. Track history resets if a person is absent for more than $5$ frames.
* **What it determines:** Confirms a behaviour label only when it wins majority support across the recent 3-frame window (for example, at least 2 out of 3 frames), reducing frame-to-frame label flicker.

### F. Video Reliability Checks (`core/reliability.py`)

**Blur Detection (Laplacian Variance):**
$$B = \operatorname{Var}\!\left(\nabla^2 I_{\text{gray}}\right)$$

**Average Frame Brightness (Mean Grayscale Intensity):**
$$L = \frac{1}{M \cdot N} \sum_{r=1}^{M} \sum_{c=1}^{N} I_{\text{gray}}(r, c)$$

* **Variables:** $I_{\text{gray}}$ is the $M \times N$ grayscale image matrix of the frame; $\nabla^2 I_{\text{gray}}$ is its 64-bit Laplacian (`cv2.Laplacian`); $B$ is blur sharpness score; $L$ is mean pixel brightness (`0`–`255`).
* **Thresholds and purpose:** Flags optical/motion blur when $B < 100.0$ (`BLUR_THRESHOLD_VAR_LAPLACIAN = 100.0`), low illumination when $L < 40.0$ (`LOW_LIGHT_THRESHOLD_MEAN = 40.0`), and glare/overexposure when $L > 220.0$ (`HIGH_LIGHT_THRESHOLD_MEAN = 220.0`).

---

## 4. System Workflow

1. Input classroom video.
2. YOLO models (`yolov8n-pose.pt` and `yolov8n.pt`) detect people, mobile phones, and body keypoints.
3. ByteTrack assigns temporary tracking IDs across consecutive frames.
4. Custom rule-based logic evaluates frame reliability, raised-hand geometry, head orientation, phone proximity, and temporal smoothing.
5. Streamlit displays the resulting live video overlays, analytics charts, and downloadable CSV/JSON reports.

---

## 5. Important Limitations

* The project uses pretrained models (`yolov8n.pt` and `yolov8n-pose.pt`).
* Behaviour analysis is rule-based, not a separately trained behaviour-classification model.
* Head position or phone proximity does not conclusively prove attention, distraction, or actual phone usage.
* The system has not been validated against a manually annotated classroom ground-truth dataset.
