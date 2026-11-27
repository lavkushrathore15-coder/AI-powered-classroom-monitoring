"""
tests/test_reliability.py
Unit and integration tests for Reliability-Aware Classroom Observation Analysis (Phase 4).
Tests:
- Blank frames (black/dark frames)
- Blurred frames
- Low-confidence detections
- Missing keypoints (insufficient landmarks)
- No detections (clean zero detections vs. processing failure)
- Invalid image input (empty/None)
- Missing timestamps (preserved as None, not zeros)
- Spatial grid occupancy calculation
- Low-quality intervals aggregation
- Real video integration testing
"""

import cv2
import numpy as np
import pytest

from core.detector import FrameDetectionResult, PersonPoseDetection, PoseKeypoint
from core.reliability import (
    EvidenceQualityStatus,
    FrameObservationReliability,
    ObservationReliabilityAnalyzer,
    SpatialOccupancyResult,
    VideoObservationReliabilityReport,
)


@pytest.fixture
def analyzer() -> ObservationReliabilityAnalyzer:
    return ObservationReliabilityAnalyzer(
        blur_threshold=100.0,
        low_light_threshold=40.0,
        high_light_threshold=220.0,
        min_detection_conf=0.40,
        min_pose_landmarks=5,
        grid_rows=3,
        grid_cols=3,
    )


# -----------------------------------------------------------------------------
# 1. Blank & Invalid Image Tests
# -----------------------------------------------------------------------------
def test_invalid_image_input(analyzer):
    """Empty or None image should immediately yield UNAVAILABLE status and failure flag."""
    empty_frame = np.array([])
    res = analyzer.evaluate_frame_observation(empty_frame, frame_index=0)
    assert res.is_valid_frame is False
    assert res.is_processing_failure is True
    assert res.status == EvidenceQualityStatus.UNAVAILABLE
    assert any("Analysis unavailable" in w for w in res.warnings)
    assert res.blur_score is None
    assert res.brightness_mean is None


def test_blank_black_frame(analyzer):
    """Completely black frame triggers sub-optimal illumination / occlusion warning."""
    black_frame = np.zeros((300, 300, 3), dtype=np.uint8)
    res = analyzer.evaluate_frame_observation(black_frame, frame_index=1)
    assert res.is_valid_frame is True
    assert res.is_processing_failure is False
    assert res.is_extreme_lighting is True
    assert res.status == EvidenceQualityStatus.LIMITED
    assert any("Sub-optimal illumination" in w or "illumination" in w for w in res.warnings)


# -----------------------------------------------------------------------------
# 2. Blurred Image Tests
# -----------------------------------------------------------------------------
def test_blurred_frame_heuristic(analyzer):
    """Synthetic sharp frame vs. heavily blurred frame."""
    sharp = np.zeros((300, 300, 3), dtype=np.uint8)
    for i in range(0, 300, 20):
        cv2.line(sharp, (i, 0), (i, 300), (255, 255, 255), 2)
        cv2.line(sharp, (0, i), (300, i), (255, 255, 255), 2)

    blurred = cv2.GaussianBlur(sharp, (45, 45), 0)

    sharp_res = analyzer.evaluate_frame_observation(sharp, frame_index=0)
    blurred_res = analyzer.evaluate_frame_observation(blurred, frame_index=1)

    assert sharp_res.blur_score > blurred_res.blur_score
    assert sharp_res.is_blurry is False
    assert blurred_res.is_blurry is True
    assert any("Defocus blur" in w for w in blurred_res.warnings)


# -----------------------------------------------------------------------------
# 3. Detection Quality & Pose Completeness Tests
# -----------------------------------------------------------------------------
def test_no_detections_distinguished_from_failure(analyzer):
    """Ensure clean zero detections is NOT labeled as a processing failure."""
    valid_frame = np.full((300, 300, 3), 120, dtype=np.uint8)
    # Model ran fine, produced 0 detections
    det_res = FrameDetectionResult(frame_index=5, timestamp_seconds=1.2, person_detections=[])

    res = analyzer.evaluate_frame_observation(
        frame=valid_frame,
        frame_index=5,
        timestamp_seconds=1.2,
        detection_result=det_res,
        is_processing_failure=False,
    )

    assert res.is_valid_frame is True
    assert res.is_processing_failure is False
    assert res.person_detection_count == 0
    assert res.status == EvidenceQualityStatus.LIMITED
    assert any("Insufficient detections: No person detections" in w for w in res.warnings)


def test_low_confidence_detections(analyzer):
    """Detections with confidence below threshold trigger an explicit warning."""
    valid_frame = np.full((300, 300, 3), 120, dtype=np.uint8)
    det_low = PersonPoseDetection(
        detection_id=0,
        x1=50.0,
        y1=50.0,
        x2=150.0,
        y2=200.0,
        confidence=0.25,  # Below min_detection_conf 0.40
        keypoints=[PoseKeypoint(i, f"kp_{i}", 100.0, 100.0, 0.8, True) for i in range(10)],
    )
    det_res = FrameDetectionResult(frame_index=2, timestamp_seconds=0.5, person_detections=[det_low])

    res = analyzer.evaluate_frame_observation(valid_frame, frame_index=2, detection_result=det_res)
    assert res.person_detection_count == 1
    assert any("Low detection confidence" in w for w in res.warnings)


def test_missing_pose_keypoints(analyzer):
    """Persons with fewer than min_pose_landmarks visible trigger insufficient pose warning."""
    valid_frame = np.full((300, 300, 3), 120, dtype=np.uint8)
    # Only 2 visible keypoints out of 17 (threshold is 5)
    kps = [
        PoseKeypoint(0, "nose", 100.0, 100.0, 0.8, True),
        PoseKeypoint(1, "left_eye", 105.0, 95.0, 0.7, True),
    ] + [PoseKeypoint(i, f"kp_{i}", 0.0, 0.0, 0.1, False) for i in range(2, 17)]

    det = PersonPoseDetection(
        detection_id=0,
        x1=50.0,
        y1=50.0,
        x2=150.0,
        y2=200.0,
        confidence=0.85,
        keypoints=kps,
    )
    det_res = FrameDetectionResult(frame_index=3, timestamp_seconds=0.8, person_detections=[det])

    res = analyzer.evaluate_frame_observation(valid_frame, frame_index=3, detection_result=det_res)
    assert res.valid_pose_count == 0  # 2 < 5
    assert any("Insufficient pose landmarks" in w for w in res.warnings)


# -----------------------------------------------------------------------------
# 4. Spatial Detection Occupancy Tests
# -----------------------------------------------------------------------------
def test_spatial_grid_occupancy(analyzer):
    """Verify 3x3 grid occupancy calculation based on detection centers."""
    frame_shape = (300, 300, 3)

    # Det 1 center: (50, 50) -> Top-Left cell (row 0, col 0)
    det1 = PersonPoseDetection(0, 0.0, 0.0, 100.0, 100.0, 0.9)
    # Det 2 center: (250, 250) -> Bottom-Right cell (row 2, col 2)
    det2 = PersonPoseDetection(1, 200.0, 200.0, 300.0, 300.0, 0.9)

    occ: SpatialOccupancyResult = analyzer.calculate_spatial_occupancy(frame_shape, [det1, det2])
    assert occ.total_cells_count == 9
    assert occ.occupied_cells_count == 2
    assert pytest.approx(occ.occupancy_ratio, 0.01) == 2.0 / 9.0
    assert occ.label == "Grid cells containing detections"
    assert occ.occupied_mask[0, 0] is True or occ.occupied_mask[0, 0] == 1
    assert occ.occupied_mask[2, 2] is True or occ.occupied_mask[2, 2] == 1
    assert occ.occupied_mask[1, 1] is False or occ.occupied_mask[1, 1] == 0


# -----------------------------------------------------------------------------
# 5. Missing Timestamps & Aggregation Tests
# -----------------------------------------------------------------------------
def test_missing_timestamps_preserved_as_missing(analyzer):
    """Ensure timestamp_seconds=None is NOT converted to 0 in dataframe or results."""
    valid_frame = np.full((200, 200, 3), 120, dtype=np.uint8)

    # Frame with valid timestamp
    r1 = analyzer.evaluate_frame_observation(valid_frame, frame_index=0, timestamp_seconds=0.0)
    # Frame with missing timestamp
    r2 = analyzer.evaluate_frame_observation(valid_frame, frame_index=1, timestamp_seconds=None)

    assert r1.timestamp_seconds == 0.0
    assert r2.timestamp_seconds is None

    rep = analyzer.aggregate_observation_reports([r1, r2])
    df = rep.temporal_dataframe
    assert df.loc[0, "timestamp_seconds"] == 0.0
    assert np.isnan(df.loc[1, "timestamp_seconds"]) or df.loc[1, "timestamp_seconds"] is None


def test_aggregate_observation_reports_intervals(analyzer):
    """Verify aggregation computes low quality intervals and correct status counts."""
    # Textured sharp frame with normal exposure
    f = np.full((200, 200, 3), 120, dtype=np.uint8)
    f[::10, :] = 255
    f[:, ::10] = 0

    kps = [PoseKeypoint(i, f"kp_{i}", 100.0, 100.0, 0.8, True) for i in range(10)]
    det_good = PersonPoseDetection(0, 50.0, 50.0, 150.0, 200.0, 0.85, kps)
    good_res = FrameDetectionResult(frame_index=0, timestamp_seconds=0.0, person_detections=[det_good])

    # 1 good frame, 2 limited frames (no detections)
    e1 = analyzer.evaluate_frame_observation(f, frame_index=0, timestamp_seconds=0.0, detection_result=good_res)
    e2 = analyzer.evaluate_frame_observation(f, frame_index=1, timestamp_seconds=0.5, detection_result=None)
    e3 = analyzer.evaluate_frame_observation(f, frame_index=2, timestamp_seconds=1.0, detection_result=None)

    report: VideoObservationReliabilityReport = analyzer.aggregate_observation_reports([e1, e2, e3])

    assert report.total_frames_checked == 3
    assert report.sufficient_evidence_count == 1
    assert report.limited_evidence_count == 2
    assert report.overall_status == EvidenceQualityStatus.LIMITED
    assert len(report.low_quality_intervals) == 1
    interval = report.low_quality_intervals[0]
    assert interval["start_frame"] == 1
    assert interval["end_frame"] == 2


# -----------------------------------------------------------------------------
# 6. Real Video Integration Test
# -----------------------------------------------------------------------------
def test_real_video_reliability_integration(tmp_path, analyzer):
    """
    INTEGRATION TEST:
    Process a synthetic video through both YOLOPoseDetector and ObservationReliabilityAnalyzer.
    """
    from core.detector import YOLOPoseDetector
    from core.video_utils import stream_video_frames

    video_path = tmp_path / "reliability_test_video.mp4"
    width, height = 640, 480
    fps = 25.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))

    # Write 4 frames: 2 normal with silhouette, 2 dark frames
    for i in range(4):
        if i < 2:
            frame = np.full((height, width, 3), 140, dtype=np.uint8)
            cv2.circle(frame, (320, 120), 40, (30, 30, 30), -1)
            cv2.rectangle(frame, (270, 160), (370, 340), (20, 20, 120), -1)
        else:
            frame = np.full((height, width, 3), 10, dtype=np.uint8)  # Under-exposed dark frame
        writer.write(frame)
    writer.release()

    detector = YOLOPoseDetector(model_name="yolov8n-pose.pt", conf_threshold=0.20, device="cpu")
    assert detector.load_model() is True

    frame_evaluations = []
    for packet in stream_video_frames(video_path, sample_stride=1):
        det_result = detector.detect(
            frame=packet.frame,
            frame_index=packet.frame_index,
            timestamp_seconds=packet.timestamp_seconds,
            draw_annotations=False,
        )
        obs_rel = analyzer.evaluate_frame_observation(
            frame=packet.frame,
            frame_index=packet.frame_index,
            timestamp_seconds=packet.timestamp_seconds,
            detection_result=det_result,
        )
        frame_evaluations.append(obs_rel)

    report = analyzer.aggregate_observation_reports(frame_evaluations)
    assert report.total_frames_checked == 4
    # Dark frames should be flagged for poor illumination
    assert any("illumination" in w for w in report.warning_summary)
    assert report.temporal_dataframe is not None
    assert len(report.temporal_dataframe) == 4
    detector.release()
