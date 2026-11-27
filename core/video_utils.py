"""
core/video_utils.py
Video validation, metadata extraction, session storage, and sequential frame processing.
Built strictly with OpenCV and standard libraries:
- Validates container signatures, headers, and readability.
- Calculates duration ONLY when valid metadata is available (never invents missing FPS).
- Streams frames sequentially one by one without loading large videos into memory.
- Preserves exact frame indices and timestamps (or marks unavailable).
- Guarantees safe release of cv2.VideoCapture resources.
- Supports configurable frame sampling and safe-boundary cancellation.
- Keeps uploaded videos isolated in dedicated session storage separate from generated outputs.
"""

import math
import os
import shutil
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Generator, List, Optional, Tuple, Union

import cv2
import numpy as np

from core.config import (
    MAGIC_SIGNATURES,
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    MIN_DURATION_SECONDS,
    MIN_FRAME_COUNT,
    MIN_VIDEO_FPS,
    MIN_VIDEO_HEIGHT,
    MIN_VIDEO_WIDTH,
    SESSIONS_DIR,
    SUPPORTED_VIDEO_EXTENSIONS,
    TEMP_DIR,
    VideoMetadata,
)


@dataclass
class VideoFramePacket:
    """Represents a single decoded frame from the video stream."""
    frame_index: int                       # 0-indexed sequential frame position in source video
    timestamp_seconds: Optional[float]     # Timestamp in seconds, or None if FPS is missing/invalid
    frame: np.ndarray                      # Decoded frame array (RGB or BGR)
    is_valid: bool = True                  # True if decode succeeded
    error_message: Optional[str] = None    # Error detail if decode failed


@dataclass
class VideoProcessingSummary:
    """Summary of a sequential video processing run."""
    video_path: str
    total_frames_in_video: Optional[int]
    frames_read: int
    frames_sampled: int
    stopped_early: bool
    fps: Optional[float]
    duration_processed_seconds: Optional[float]
    success: bool
    error_message: Optional[str] = None


# -----------------------------------------------------------------------------
# Session and Storage Directory Management
# -----------------------------------------------------------------------------
def get_session_dir(session_id: str) -> Path:
    """Return dedicated temporary session directory path, creating it if needed."""
    sess_dir = SESSIONS_DIR / session_id
    sess_dir.mkdir(parents=True, exist_ok=True)
    return sess_dir


def get_session_uploads_dir(session_id: str) -> Path:
    """Return dedicated uploads directory for a session to isolate user input."""
    uploads_dir = get_session_dir(session_id) / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    return uploads_dir


def save_session_upload(
    file_source: Union[BinaryIO, bytes],
    filename: str,
    session_id: str,
) -> Path:
    """
    Save an uploaded file into a session-isolated directory with a unique, safe filename.
    Separates user uploads from generated outputs.
    """
    uploads_dir = get_session_uploads_dir(session_id)
    safe_stem = Path(filename).stem
    suffix = Path(filename).suffix.lower()
    unique_suffix = uuid.uuid4().hex[:6]
    target_path = uploads_dir / f"{safe_stem}_{unique_suffix}{suffix}"

    if isinstance(file_source, bytes):
        target_path.write_bytes(file_source)
    elif hasattr(file_source, "read"):
        file_source.seek(0)
        with open(target_path, "wb") as f_out:
            shutil.copyfileobj(file_source, f_out)
        file_source.seek(0)
    else:
        raise TypeError("file_source must be bytes or a file-like object")

    return target_path


def save_uploaded_file(
    file_source: Union[BinaryIO, bytes],
    filename: str,
    target_dir: Optional[Path] = None,
) -> Path:
    """Compatibility helper to save uploaded file into target_dir or temp."""
    if target_dir is None:
        target_dir = TEMP_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = Path(filename).stem
    suffix = Path(filename).suffix.lower()
    target_path = target_dir / f"{safe_stem}_{uuid.uuid4().hex[:6]}{suffix}"

    if isinstance(file_source, bytes):
        target_path.write_bytes(file_source)
    elif hasattr(file_source, "read"):
        file_source.seek(0)
        with open(target_path, "wb") as f_out:
            shutil.copyfileobj(file_source, f_out)
        file_source.seek(0)
    else:
        raise TypeError("file_source must be bytes or a file-like object")
    return target_path


def cleanup_session(session_id: str) -> bool:
    """Recursively clean up temporary session directory and its uploads."""
    try:
        sess_dir = SESSIONS_DIR / session_id
        if sess_dir.exists() and sess_dir.is_dir():
            shutil.rmtree(sess_dir, ignore_errors=True)
            return True
        return False
    except Exception:
        return False


def cleanup_temp_file(file_path: Union[str, Path]) -> bool:
    """Safely delete a temporary file if it resides within the temp directory."""
    try:
        p = Path(file_path).resolve()
        temp_dir_resolved = TEMP_DIR.resolve()
        if temp_dir_resolved in p.parents or p.parent == temp_dir_resolved:
            if p.exists():
                p.unlink()
                return True
        return False
    except Exception:
        return False


# -----------------------------------------------------------------------------
# Metadata & Duration Calculation
# -----------------------------------------------------------------------------
def calculate_aspect_ratio(width: int, height: int) -> str:
    """Calculate and return a human-readable aspect ratio string."""
    if width <= 0 or height <= 0:
        return "Unknown"

    gcd = math.gcd(width, height)
    aspect_w = width // gcd
    aspect_h = height // gcd

    ratio_float = width / height
    if abs(ratio_float - (16.0 / 9.0)) < 0.05:
        return "16:9"
    elif abs(ratio_float - (4.0 / 3.0)) < 0.05:
        return "4:3"
    elif abs(ratio_float - (16.0 / 10.0)) < 0.05:
        return "16:10"
    elif abs(ratio_float - 1.0) < 0.02:
        return "1:1"
    elif abs(ratio_float - (9.0 / 16.0)) < 0.05:
        return "9:16 (Vertical)"

    if aspect_w <= 32 and aspect_h <= 32:
        return f"{aspect_w}:{aspect_h}"

    return f"{ratio_float:.2f}:1"


def calculate_video_duration(
    frame_count: Optional[int],
    fps: Optional[float],
) -> Optional[float]:
    """
    Calculate video duration in seconds only when both frame_count and fps are valid.
    Never invents nominal defaults when FPS is invalid or missing.
    """
    if frame_count is None or fps is None:
        return None
    if frame_count <= 0 or fps <= 0 or math.isnan(fps) or math.isinf(fps):
        return None
    return float(frame_count / fps)


def verify_container_signature(header_bytes: bytes, ext: str) -> Tuple[bool, Optional[str]]:
    """
    Verify container magic bytes against declared video extension.
    Catches renamed non-video files early before invoking OpenCV.
    """
    if not header_bytes or len(header_bytes) < 8:
        return False, "File is empty or truncated; insufficient header bytes."

    ext = ext.lower().strip()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        return False, f"Unsupported file extension '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}."

    if ext == ".avi":
        if not header_bytes.startswith(b"RIFF") or len(header_bytes) < 12 or header_bytes[8:12] != b"AVI ":
            return False, "Invalid AVI format: missing 'RIFF' or 'AVI ' container signature."
        return True, None

    if ext in {".mp4", ".mov"}:
        allowed_atoms = MAGIC_SIGNATURES.get(ext, (b"ftyp", b"moov", b"mdat"))
        search_window = header_bytes[:64]
        has_atom = any(atom in search_window for atom in allowed_atoms)
        if not has_atom:
            return False, f"Invalid {ext.upper()[1:]} format: missing valid container atom headers."
        return True, None

    return False, f"Unsupported extension: {ext}"


@contextmanager
def open_video_capture(video_path: Union[str, Path]) -> Generator[cv2.VideoCapture, None, None]:
    """
    Context manager to safely open and always release a cv2.VideoCapture instance.
    Prevents resource leaks across exceptions and premature breaks.
    """
    cap = cv2.VideoCapture(str(video_path))
    try:
        yield cap
    finally:
        cap.release()


def read_video_metadata(video_path: Union[str, Path]) -> Tuple[bool, Optional[str], Optional[VideoMetadata]]:
    """
    Open video with cv2.VideoCapture, inspect container stream properties,
    and verify initial frame decode without loading the whole video.
    """
    path_obj = Path(video_path)
    if not path_obj.exists():
        return False, f"Video file not found: {video_path}", None

    file_size = path_obj.stat().st_size
    if file_size == 0:
        return False, "Video file is empty (0 bytes).", None

    ext = path_obj.suffix.lower()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        return False, f"Unsupported video extension '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}.", None

    with open(path_obj, "rb") as f:
        header = f.read(64)
    sig_valid, sig_err = verify_container_signature(header, ext)
    if not sig_valid:
        return False, sig_err, None

    with open_video_capture(str(path_obj)) as cap:
        if not cap.isOpened():
            return False, "OpenCV could not open video stream. Codec may be unsupported or file corrupted.", None

        raw_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        raw_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]).strip()

        # Verify initial frame decodability
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            return False, "Failed to decode video frames. The file does not contain readable visual data.", None

    # Check minimum dimensions
    if raw_width < MIN_VIDEO_WIDTH or raw_height < MIN_VIDEO_HEIGHT:
        return (
            False,
            f"Video resolution ({raw_width}x{raw_height}) is below minimum requirement of {MIN_VIDEO_WIDTH}x{MIN_VIDEO_HEIGHT}.",
            None,
        )

    # Validate FPS without inventing nominal values
    is_fps_valid = (raw_fps > 0 and not math.isnan(raw_fps) and not math.isinf(raw_fps))
    fps = float(raw_fps) if is_fps_valid else None

    # Validate frame count
    frame_count = int(raw_frames) if raw_frames > 0 else None

    # Calculate duration ONLY when valid metadata exists
    duration_sec = calculate_video_duration(frame_count, fps)

    # Check minimum duration if duration is determinable
    if duration_sec is not None and duration_sec < MIN_DURATION_SECONDS and (frame_count or 0) < MIN_FRAME_COUNT:
        return (
            False,
            f"Video is too short ({duration_sec:.2f}s, {frame_count} frames). Minimum duration is {MIN_DURATION_SECONDS}s.",
            None,
        )

    aspect_ratio = calculate_aspect_ratio(raw_width, raw_height)
    file_size_mb = file_size / (1024 * 1024)

    meta = VideoMetadata(
        filename=path_obj.name,
        file_path=str(path_obj),
        file_size_bytes=file_size,
        file_size_mb=file_size_mb,
        width=raw_width,
        height=raw_height,
        aspect_ratio=aspect_ratio,
        fps=fps,
        frame_count=frame_count,
        duration_seconds=duration_sec,
        codec=codec,
    )
    return True, None, meta


def validate_video_file(
    file_input: Union[str, Path, BinaryIO, bytes],
    filename: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Tuple[bool, Optional[str], Optional[VideoMetadata]]:
    """
    Validate uploaded video file, saving to session directory if stream/bytes.
    """
    temp_created = False
    temp_path: Optional[Path] = None

    try:
        if isinstance(file_input, (str, Path)):
            file_path = Path(file_input)
            if filename is None:
                filename = file_path.name
        else:
            if not filename:
                return False, "Filename must be provided for in-memory or stream inputs.", None
            sess = session_id or uuid.uuid4().hex[:8]
            temp_path = save_session_upload(file_input, filename, session_id=sess)
            temp_created = True
            file_path = temp_path

        is_valid, err_msg, meta = read_video_metadata(file_path)
        if not is_valid and temp_created and temp_path and temp_path.exists():
            temp_path.unlink(missing_ok=True)

        return is_valid, err_msg, meta

    except Exception as exc:
        if temp_created and temp_path and temp_path.exists():
            temp_path.unlink(missing_ok=True)
        return False, f"Unexpected error during video validation: {str(exc)}", None


def extract_frame(video_path: Union[str, Path], frame_index: int = 0) -> Optional[np.ndarray]:
    """Extract a single frame as RGB numpy array from a video file."""
    video_path = str(video_path)
    if not os.path.exists(video_path):
        return None

    with open_video_capture(video_path) as cap:
        if not cap.isOpened():
            return None
        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return None


# -----------------------------------------------------------------------------
# Sequential Video Frame Streaming & Processing Pipeline
# -----------------------------------------------------------------------------
def stream_video_frames(
    video_path: Union[str, Path],
    sample_stride: int = 1,
    max_frames: Optional[int] = None,
    stop_check: Optional[Callable[[], bool]] = None,
    convert_rgb: bool = True,
) -> Generator[VideoFramePacket, None, None]:
    """
    Sequentially stream frames one-by-one from a video file.
    - Never loads an entire large video into memory.
    - Preserves true frame indices (0, 1, 2, ...).
    - If FPS is missing or invalid, marks timestamp_seconds as None (never invents time).
    - Supports configurable frame sampling interval (sample_stride >= 1).
    - Checks stop_check at safe frame boundaries to support cancellation.
    - Releases VideoCapture resources safely via try...finally block.
    """
    video_path = str(video_path)
    stride = max(1, int(sample_stride))

    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            yield VideoFramePacket(
                frame_index=0,
                timestamp_seconds=None,
                frame=np.array([]),
                is_valid=False,
                error_message="Could not open video stream.",
            )
            return

        # Query FPS; if invalid, keep as None
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if (raw_fps > 0 and not math.isnan(raw_fps) and not math.isinf(raw_fps)) else None

        current_frame_idx = 0
        yielded_count = 0

        while cap.isOpened():
            # Check cancellation at safe frame boundary
            if stop_check is not None and stop_check():
                break

            ret, frame = cap.read()
            if not ret or frame is None:
                # Normal end of video or EOF
                break

            # Check if this frame matches the sampling stride
            if current_frame_idx % stride == 0:
                # Compute timestamp strictly only if FPS is valid
                timestamp = (current_frame_idx / fps) if fps is not None else None

                processed_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if convert_rgb else frame

                yield VideoFramePacket(
                    frame_index=current_frame_idx,
                    timestamp_seconds=timestamp,
                    frame=processed_frame,
                    is_valid=True,
                )
                yielded_count += 1

                if max_frames is not None and yielded_count >= max_frames:
                    break

            current_frame_idx += 1

    finally:
        cap.release()


def process_video_stream(
    video_path: Union[str, Path],
    frame_callback: Optional[Callable[[VideoFramePacket], None]] = None,
    progress_callback: Optional[Callable[[int, Optional[int], float], None]] = None,
    sample_stride: int = 1,
    max_frames: Optional[int] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> VideoProcessingSummary:
    """
    Execute sequential frame processing through reusable callback hooks.
    Ensures memory efficiency, safe frame cancellation, and resource release.
    """
    video_path_str = str(video_path)
    is_valid, err, meta = read_video_metadata(video_path_str)
    if not is_valid:
        return VideoProcessingSummary(
            video_path=video_path_str,
            total_frames_in_video=None,
            frames_read=0,
            frames_sampled=0,
            stopped_early=False,
            fps=None,
            duration_processed_seconds=None,
            success=False,
            error_message=err,
        )

    total_frames = meta.frame_count
    fps = meta.fps
    frames_sampled = 0
    last_frame_idx = 0
    stopped = False

    for packet in stream_video_frames(
        video_path=video_path_str,
        sample_stride=sample_stride,
        max_frames=max_frames,
        stop_check=stop_check,
        convert_rgb=True,
    ):
        if not packet.is_valid:
            return VideoProcessingSummary(
                video_path=video_path_str,
                total_frames_in_video=total_frames,
                frames_read=last_frame_idx,
                frames_sampled=frames_sampled,
                stopped_early=False,
                fps=fps,
                duration_processed_seconds=None,
                success=False,
                error_message=packet.error_message,
            )

        frames_sampled += 1
        last_frame_idx = packet.frame_index

        if frame_callback is not None:
            frame_callback(packet)

        if progress_callback is not None:
            fraction = (packet.frame_index / total_frames) if (total_frames and total_frames > 0) else 0.0
            fraction = min(1.0, max(0.0, fraction))
            progress_callback(packet.frame_index + 1, total_frames, fraction)

    # Check if process was cancelled
    if stop_check is not None and stop_check():
        stopped = True

    duration_processed = (last_frame_idx / fps) if (fps and fps > 0) else None

    return VideoProcessingSummary(
        video_path=video_path_str,
        total_frames_in_video=total_frames,
        frames_read=last_frame_idx + 1 if frames_sampled > 0 else 0,
        frames_sampled=frames_sampled,
        stopped_early=stopped,
        fps=fps,
        duration_processed_seconds=duration_processed,
        success=True,
    )
