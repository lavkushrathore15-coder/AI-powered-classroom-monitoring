"""
core/config.py
Central configuration and settings for Reliability-Aware Classroom Analytics.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

# Base Directories
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "outputs"
TEMP_DIR = BASE_DIR / "temp"

# Runtime Storage Directories
SESSIONS_DIR = TEMP_DIR / "sessions"
UPLOADS_DIR = TEMP_DIR / "uploads"

# Ensure runtime directories exist
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

# Application Information
APP_TITLE = "Classroom Vision Analytics"
APP_SUBTITLE = "Reliability-Aware Classroom Participation Monitoring"
APP_VERSION = "1.0.0"
APP_ICON = "🎓"

# YOLO Pose Detector Configurations (Phase 3)
DEFAULT_POSE_MODEL: str = "yolov8n-pose.pt"
DEFAULT_CONF_THRESHOLD: float = 0.25
DEFAULT_IMGSZ: int = 640
DEFAULT_MIN_KEYPOINT_CONF: float = 0.30

# Observation Reliability & Quality Thresholds (Phase 4)
DEFAULT_GRID_ROWS: int = 3
DEFAULT_GRID_COLS: int = 3
MIN_DETECTION_CONF_THRESHOLD: float = 0.40  # Mean detection confidence below this triggers warning
MIN_POSE_LANDMARKS_COUNT: int = 5          # Required visible keypoints per person for a valid pose observation
BLUR_THRESHOLD_VAR_LAPLACIAN: float = 100.0 # Variance of Laplacian < 100 denotes noticeable blur heuristic
LOW_LIGHT_THRESHOLD_MEAN: float = 40.0     # Mean grayscale luminance < 40 denotes low-light heuristic
HIGH_LIGHT_THRESHOLD_MEAN: float = 220.0   # Mean grayscale luminance > 220 denotes glare heuristic
OCCLUSION_PIXEL_RATIO: float = 0.85        # Ratio of near-black pixels suggesting lens occlusion

# Participation & Hand-Raise Observation Settings (Phase 5)
DEFAULT_HAND_RAISE_CONF_THRESHOLD: float = 0.30     # Minimum confidence required for wrist and shoulder landmarks
DEFAULT_VERTICAL_MARGIN_RATIO: float = 0.0          # Multiplied by bbox height: wrist.y < shoulder.y - (margin * height)
DEFAULT_TEMPORAL_WINDOW_SECONDS: float = 2.0        # Window duration in seconds for temporal interval aggregation
DEFAULT_ENABLE_TRACKING: bool = True                # Enable persistent multi-object tracking if supported

# Standardized Observable Behavior Categories (Evidence-Based, Non-Cognitive)
OBS_CAT_FACING_FORWARD = "HEAD FACING FORWARD"
OBS_CAT_TURNED_AWAY = "HEAD TURNED AWAY"
OBS_CAT_HEAD_DOWN = "HEAD DOWN"
OBS_CAT_PHONE_USE = "POSSIBLE PHONE USE"
OBS_CAT_HAND_RAISE = "RAISED-HAND OBSERVATION"
OBS_CAT_UNKNOWN = "UNKNOWN / INSUFFICIENT VISUAL EVIDENCE"
OBS_CAT_PHONE_NEAR = "PHONE DETECTED NEAR PERSON"
OBS_CAT_PHONE_UNCERTAIN = "PHONE DETECTED — PERSON ASSOCIATION UNCERTAIN"

# Phone Detection & Association Settings
DEFAULT_OBJECT_MODEL: str = "yolov8n.pt"
DEFAULT_PHONE_CLASS_NAME: str = "cell phone"
DEFAULT_PHONE_CONF_THRESHOLD: float = 0.25
DEFAULT_PHONE_PROXIMITY_RATIO: float = 0.35         # Distance threshold relative to bbox height

# Head Pose Geometric Thresholds
DEFAULT_HEAD_DOWN_RATIO: float = 0.12               # Vertical nose-to-shoulder clearance ratio
DEFAULT_HEAD_TURN_RATIO: float = 0.38               # Horizontal asymmetry ratio across eyes and nose
DEFAULT_MIN_FACE_SIZE_PX: int = 18                  # Minimum face bounding size in pixels to prevent hallucinated orientations

# Temporal Smoothing Settings
DEFAULT_TEMPORAL_SMOOTHING_FRAMES: int = 3          # Frame window for reducing transient label flicker

# Video Constraints & Validation
SUPPORTED_VIDEO_EXTENSIONS: Set[str] = {".mp4", ".avi", ".mov"}
MAX_FILE_SIZE_MB: int = 500
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024
MIN_VIDEO_WIDTH: int = 120
MIN_VIDEO_HEIGHT: int = 120
MIN_VIDEO_FPS: float = 1.0
MIN_FRAME_COUNT: int = 1
MIN_DURATION_SECONDS: float = 0.1

MAGIC_SIGNATURES: Dict[str, Tuple[bytes, ...]] = {
    ".mp4": (b"ftyp", b"moov", b"mdat"),
    ".mov": (b"ftyp", b"moov", b"mdat", b"wide", b"skip"),
    ".avi": (b"RIFF",),
}

# UI Light Theme Constants (Legacy)
THEME_PRIMARY = "#2563eb"       # Vibrant professional blue
THEME_PRIMARY_HOVER = "#1d4ed8"
THEME_BG = "#f8fafc"            # Neutral soft light background
THEME_CARD_BG = "#ffffff"       # Pure white card background
THEME_BORDER = "#e2e8f0"        # Subtle slate border
THEME_TEXT_MAIN = "#0f172a"     # Slate 900
THEME_TEXT_MUTED = "#64748b"    # Slate 500
THEME_SUCCESS = "#10b981"       # Emerald green
THEME_WARNING = "#f59e0b"       # Amber
THEME_ERROR = "#ef4444"         # Rose red

# Premium Dark SaaS Theme Constants
DARK_BG = "#080D18"             # Main deep obsidian background
DARK_SIDEBAR = "#0D1423"        # Sidebar dark navy surface
DARK_CARD = "#121D30"           # Card container surface
DARK_CARD_HOVER = "#18263E"     # Card hover state
DARK_BORDER = "#1E2C42"         # Subtle blue-gray border
DARK_BORDER_ACCENT = "rgba(79, 140, 255, 0.16)"
DARK_TEXT_PRIMARY = "#F1F5F9"   # Main crisp text
DARK_TEXT_SECONDARY = "#94A3B8" # Secondary muted text
DARK_TEXT_MUTED = "#64748B"     # Subtle caption text
DARK_ACCENT_PRIMARY = "#4F8CFF" # Primary electric blue accent
DARK_ACCENT_VIOLET = "#8B5CF6"  # Secondary violet accent
DARK_SUCCESS = "#10B981"        # Emerald green
DARK_WARNING = "#F59E0B"        # Amber
DARK_DANGER = "#EF4444"         # Rose red
DARK_INFO = "#38BDF8"           # Sky blue


@dataclass
class VideoMetadata:
    """Structured video file metadata container with safe optional metrics."""
    filename: str
    file_path: str
    file_size_bytes: int
    file_size_mb: float
    width: int
    height: int
    aspect_ratio: str
    fps: Optional[float] = None
    frame_count: Optional[int] = None
    duration_seconds: Optional[float] = None
    codec: str = "Unknown"

    def to_dict(self) -> Dict[str, any]:
        """Convert metadata to dictionary representation with explicit availability handling."""
        fps_str = f"{self.fps:.2f}" if (self.fps is not None and self.fps > 0) else "Unavailable"
        dur_str = (
            f"{self.duration_seconds:.2f}s"
            if (self.duration_seconds is not None and self.duration_seconds > 0)
            else "Unavailable"
        )
        frame_str = (
            f"{self.frame_count:,}"
            if (self.frame_count is not None and self.frame_count > 0)
            else "Unavailable"
        )
        res_str = (
            f"{self.width} x {self.height}"
            if (self.width > 0 and self.height > 0)
            else "Unavailable"
        )
        return {
            "Filename": self.filename,
            "Resolution": res_str,
            "Aspect Ratio": self.aspect_ratio,
            "FPS": fps_str,
            "Frames": frame_str,
            "Duration": dur_str,
            "File Size": f"{self.file_size_mb:.2f} MB",
            "Codec": self.codec or "Unknown",
        }
