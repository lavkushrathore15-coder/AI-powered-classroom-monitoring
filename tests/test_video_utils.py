"""
tests/test_video_utils.py
Unit tests for Phase 2:
- Video validation and metadata extraction
- Missing FPS and safe timestamp handling (never inventing time)
- Sequential frame streaming and memory safety
- Configurable frame sampling intervals
- Cancellation and stopping at safe frame boundaries
- End-of-video handling
- Frame-reading errors on corrupted/unreadable inputs
- Session directory isolation and temporary resource cleanup
"""

import math
import os
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from core.config import SESSIONS_DIR, TEMP_DIR, VideoMetadata
from core.video_utils import (
    VideoFramePacket,
    VideoProcessingSummary,
    calculate_aspect_ratio,
    calculate_video_duration,
    cleanup_session,
    cleanup_temp_file,
    extract_frame,
    get_session_dir,
    get_session_uploads_dir,
    open_video_capture,
    process_video_stream,
    read_video_metadata,
    save_session_upload,
    save_uploaded_file,
    stream_video_frames,
    validate_video_file,
    verify_container_signature,
)


@pytest.fixture
def synthetic_valid_video(tmp_path) -> Path:
    """Generate a synthetic, readable valid MP4 video for testing."""
    video_path = tmp_path / "valid_sample.mp4"
    width, height = 640, 480
    fps = 30.0
    num_frames = 20

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))

    for i in range(num_frames):
        frame = np.full((height, width, 3), 120, dtype=np.uint8)
        cv2.rectangle(frame, (50 + i * 5, 50), (200 + i * 5, 200), (0, 255, 0), -1)
        writer.write(frame)

    writer.release()
    assert video_path.exists()
    assert video_path.stat().st_size > 0
    return video_path


# -----------------------------------------------------------------------------
# 1. Aspect Ratio & Duration Calculation Tests
# -----------------------------------------------------------------------------
def test_calculate_aspect_ratio():
    assert calculate_aspect_ratio(1920, 1080) == "16:9"
    assert calculate_aspect_ratio(1280, 720) == "16:9"
    assert calculate_aspect_ratio(640, 480) == "4:3"
    assert calculate_aspect_ratio(800, 600) == "4:3"
    assert calculate_aspect_ratio(500, 500) == "1:1"
    assert calculate_aspect_ratio(1080, 1920) == "9:16 (Vertical)"
    assert calculate_aspect_ratio(0, 0) == "Unknown"


def test_calculate_video_duration_valid():
    dur = calculate_video_duration(frame_count=300, fps=30.0)
    assert dur is not None
    assert pytest.approx(dur, 0.01) == 10.0


def test_calculate_video_duration_invalid_or_missing():
    # If FPS is None, 0, or NaN, duration must be None
    assert calculate_video_duration(frame_count=100, fps=None) is None
    assert calculate_video_duration(frame_count=100, fps=0.0) is None
    assert calculate_video_duration(frame_count=100, fps=float("nan")) is None
    assert calculate_video_duration(frame_count=None, fps=25.0) is None
    assert calculate_video_duration(frame_count=0, fps=25.0) is None


# -----------------------------------------------------------------------------
# 2. Container Signature Verification Tests
# -----------------------------------------------------------------------------
def test_verify_container_signature_mp4():
    valid_mp4_header = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00isommp42"
    valid, err = verify_container_signature(valid_mp4_header, ".mp4")
    assert valid is True
    assert err is None

    text_header = b"This is just a plain text file pretending to be video."
    valid, err = verify_container_signature(text_header, ".mp4")
    assert valid is False
    assert "Invalid MP4 format" in err


def test_verify_container_signature_avi():
    valid_avi_header = b"RIFF\x24\x00\x00\x00AVI LIST"
    valid, err = verify_container_signature(valid_avi_header, ".avi")
    assert valid is True
    assert err is None

    bad_avi = b"RIFF\x24\x00\x00\x00WAVEfmt "
    valid, err = verify_container_signature(bad_avi, ".avi")
    assert valid is False
    assert "Invalid AVI format" in err


def test_verify_container_signature_unsupported():
    header = b"\x00" * 32
    valid, err = verify_container_signature(header, ".wmv")
    assert valid is False
    assert "Unsupported file extension" in err


# -----------------------------------------------------------------------------
# 3. File Validation & Metadata Tests
# -----------------------------------------------------------------------------
def test_validate_nonexistent_file():
    valid, err, meta = validate_video_file("non_existent_file.mp4")
    assert valid is False
    assert "not found" in err.lower() or "does not exist" in err.lower()
    assert meta is None


def test_validate_empty_file(tmp_path):
    empty_file = tmp_path / "empty.mp4"
    empty_file.write_bytes(b"")
    valid, err, meta = validate_video_file(empty_file)
    assert valid is False
    assert "empty" in err.lower()
    assert meta is None


def test_validate_renamed_fake_file(tmp_path):
    fake_file = tmp_path / "fake.mp4"
    fake_file.write_text("Hello, I am secretly a text file!")
    valid, err, meta = validate_video_file(fake_file)
    assert valid is False
    assert "Invalid MP4 format" in err
    assert meta is None


def test_validate_unsupported_extension(tmp_path):
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Notes")
    valid, err, meta = validate_video_file(txt_file)
    assert valid is False
    assert "Unsupported" in err


def test_validate_synthetic_valid_video(synthetic_valid_video):
    valid, err, meta = validate_video_file(synthetic_valid_video)
    assert valid is True
    assert err is None
    assert isinstance(meta, VideoMetadata)
    assert meta.width == 640
    assert meta.height == 480
    assert meta.aspect_ratio == "4:3"
    assert meta.frame_count >= 15
    assert meta.fps is not None and meta.fps > 0
    assert meta.duration_seconds is not None and meta.duration_seconds > 0
    dict_rep = meta.to_dict()
    assert dict_rep["FPS"] != "Unavailable"
    assert dict_rep["Duration"] != "Unavailable"


def test_metadata_with_missing_fps(synthetic_valid_video, monkeypatch):
    """Verify that if FPS cannot be determined, timestamps are not invented."""
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True

    def mock_get(prop_id):
        if prop_id == cv2.CAP_PROP_FPS:
            return 0.0  # Invalid FPS
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return 640.0
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return 480.0
        if prop_id == cv2.CAP_PROP_FRAME_COUNT:
            return 20.0
        if prop_id == cv2.CAP_PROP_FOURCC:
            return 0.0
        return 0.0

    mock_cap.get.side_effect = mock_get
    mock_cap.read.return_value = (True, np.full((480, 640, 3), 120, dtype=np.uint8))
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args, **kwargs: mock_cap)

    valid, err, meta = read_video_metadata(synthetic_valid_video)
    assert valid is True
    assert meta is not None
    assert meta.fps is None
    assert meta.duration_seconds is None
    dict_rep = meta.to_dict()
    assert dict_rep["FPS"] == "Unavailable"
    assert dict_rep["Duration"] == "Unavailable"


# -----------------------------------------------------------------------------
# 4. Sequential Frame Streaming & Sampling Tests
# -----------------------------------------------------------------------------
def test_stream_video_frames_sequential(synthetic_valid_video):
    """Test reading all frames sequentially and preserving frame indices."""
    frames: list[VideoFramePacket] = []
    for packet in stream_video_frames(synthetic_valid_video, sample_stride=1):
        frames.append(packet)

    assert len(frames) == 20
    for idx, packet in enumerate(frames):
        assert packet.is_valid is True
        assert packet.frame_index == idx
        assert packet.frame.shape == (480, 640, 3)
        assert packet.timestamp_seconds is not None
        # Check monotonic timestamp advancement
        if idx > 0:
            assert packet.timestamp_seconds > frames[idx - 1].timestamp_seconds


def test_stream_video_frames_sampling_interval(synthetic_valid_video):
    """Test frame sampling with configurable interval stride."""
    stride = 5
    sampled_frames = list(stream_video_frames(synthetic_valid_video, sample_stride=stride))
    # In 20 frames, stride=5 yields indices 0, 5, 10, 15 (4 frames)
    assert len(sampled_frames) == 4
    expected_indices = [0, 5, 10, 15]
    for packet, exp_idx in zip(sampled_frames, expected_indices):
        assert packet.frame_index == exp_idx


def test_stream_video_frames_missing_fps(synthetic_valid_video, monkeypatch):
    """Ensure timestamp is None and never invented when FPS is missing."""
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.get.return_value = 0.0  # Missing FPS

    frames_count = 0

    def mock_read():
        nonlocal frames_count
        if frames_count < 4:
            frames_count += 1
            return (True, np.full((480, 640, 3), 120, dtype=np.uint8))
        return (False, None)

    mock_cap.read.side_effect = mock_read
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args, **kwargs: mock_cap)

    packets = list(stream_video_frames(synthetic_valid_video, sample_stride=2))
    assert len(packets) == 2
    for packet in packets:
        assert packet.timestamp_seconds is None
        assert packet.frame_index in {0, 2}


def test_stream_video_frames_cancellation_safe_boundary(synthetic_valid_video):
    """Test cancellation/stopping at safe frame boundaries."""
    read_indices = []

    def should_stop():
        return len(read_indices) >= 3

    for packet in stream_video_frames(synthetic_valid_video, sample_stride=1, stop_check=should_stop):
        read_indices.append(packet.frame_index)

    # Should stop cleanly after 3 frames without reading all 20
    assert len(read_indices) == 3


def test_stream_video_frames_invalid_path():
    """Ensure invalid path yields single error packet and terminates safely."""
    packets = list(stream_video_frames("invalid_path_to_video.mp4"))
    assert len(packets) == 1
    assert packets[0].is_valid is False
    assert "Could not open" in packets[0].error_message


def test_process_video_stream_pipeline(synthetic_valid_video):
    """Test high-level sequential pipeline with callbacks."""
    collected_indices = []
    progress_updates = []

    def on_frame(p: VideoFramePacket):
        collected_indices.append(p.frame_index)

    def on_progress(processed, total, fraction):
        progress_updates.append((processed, fraction))

    summary: VideoProcessingSummary = process_video_stream(
        video_path=synthetic_valid_video,
        frame_callback=on_frame,
        progress_callback=on_progress,
        sample_stride=2,
    )

    assert summary.success is True
    assert summary.stopped_early is False
    assert summary.frames_sampled == 10  # 20 frames / stride 2
    assert len(collected_indices) == 10
    assert len(progress_updates) == 10
    assert summary.fps is not None and summary.fps > 0


# -----------------------------------------------------------------------------
# 5. Session Storage & Resource Cleanup Tests
# -----------------------------------------------------------------------------
def test_session_directory_isolation(tmp_path):
    session_id = "test_sess_iso_001"
    uploads_dir = get_session_uploads_dir(session_id)
    assert uploads_dir.exists()
    assert session_id in str(uploads_dir)

    # Save an upload
    dummy_bytes = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 50
    saved_file = save_session_upload(dummy_bytes, "class_recording.mp4", session_id=session_id)
    assert saved_file.exists()
    assert saved_file.parent == uploads_dir

    # Cleanup session
    cleanup_res = cleanup_session(session_id)
    assert cleanup_res is True
    assert not uploads_dir.exists()


def test_open_video_capture_context_manager(synthetic_valid_video):
    """Verify that context manager safely opens and releases VideoCapture."""
    with open_video_capture(synthetic_valid_video) as cap:
        assert cap.isOpened()
    # Once exited, capture must be released
    assert not cap.isOpened()


def test_extract_frame(synthetic_valid_video):
    frame = extract_frame(synthetic_valid_video, frame_index=0)
    assert frame is not None
    assert isinstance(frame, np.ndarray)
    assert frame.shape == (480, 640, 3)


def test_extract_frame_invalid_path():
    frame = extract_frame("non_existent_path.mp4")
    assert frame is None
