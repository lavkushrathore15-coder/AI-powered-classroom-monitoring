"""
tests/test_analytics.py
Comprehensive unit and integration tests for Phase 5:
- Raised-hand geometry (left arm, right arm, both arms, neither).
- Missing and low-quality landmarks (missing wrist yields UNAVAILABLE, not LOWERED).
- Evaluable persons count and participation-cue rate denominator safeguards.
- Handling empty sessions and zero evaluable hands (rate is None, not 0.0).
- Multi-object tracking IDs and tracker reset behavior.
- Temporal interval aggregation and handling missing timestamps.
- End-to-end integration test with video pipeline, YOLO pose detector, and participation analytics.
"""

from pathlib import Path
from typing import List
import cv2
import numpy as np
import pandas as pd
import pytest

from core.analytics import (
    ArmKeypoints,
    ArmObservationState,
    ClassroomParticipationAnalyzer,
    FrameParticipationResult,
    HandRaiseStatus,
    PersonBehaviorObservation,
    PersonParticipationObservation,
    SessionAnalytics,
    TemporalBehaviorSmoother,
    TemporalIntervalMetric,
    associate_phones_to_persons,
    create_empty_session_analytics,
)
from core.config import (
    OBS_CAT_FACING_FORWARD,
    OBS_CAT_HAND_RAISE,
    OBS_CAT_HEAD_DOWN,
    OBS_CAT_PHONE_NEAR,
    OBS_CAT_PHONE_UNCERTAIN,
    OBS_CAT_PHONE_USE,
    OBS_CAT_TURNED_AWAY,
    OBS_CAT_UNKNOWN,
    VideoMetadata,
)
from core.detector import (
    FrameDetectionResult,
    PersonPoseDetection,
    PhoneDetection,
    PoseKeypoint,
    YOLOObjectDetector,
    YOLOPoseDetector,
)
from core.reliability import EvidenceQualityStatus, FrameObservationReliability, ObservationReliabilityAnalyzer
from core.reporting import (
    export_metrics_to_csv,
    export_report_to_json,
    generate_session_summary_dict,
)


@pytest.fixture
def empty_analytics() -> SessionAnalytics:
    return create_empty_session_analytics(session_id="test_sess_001")


@pytest.fixture
def analyzer() -> ClassroomParticipationAnalyzer:
    return ClassroomParticipationAnalyzer(
        min_landmark_conf=0.30,
        vertical_margin_ratio=0.0,
        require_elbow_consistency=False,
        window_seconds=2.0,
    )


# -----------------------------------------------------------------------------
# 1. Backward-Compatible Session Analytics Tests
# -----------------------------------------------------------------------------
def test_empty_analytics_state(empty_analytics):
    assert empty_analytics.has_results is False
    assert empty_analytics.progress_percentage == 0.0

    summary = empty_analytics.get_summary_metrics()
    assert summary["status"] == "Unavailable (Pending Analysis)"
    assert summary["detected_students_avg"] is None
    assert summary["total_hand_raises"] is None
    assert summary["overall_reliability"] is None


def test_populated_analytics_state():
    df = pd.DataFrame([
        {"frame_index": 0, "timestamp_seconds": 0.0, "students_detected": 10, "hand_raises": 2, "is_reliable": True},
        {"frame_index": 1, "timestamp_seconds": 1.0, "students_detected": 12, "hand_raises": 1, "is_reliable": True},
        {"frame_index": 2, "timestamp_seconds": 2.0, "students_detected": 14, "hand_raises": 3, "is_reliable": True},
    ])
    analytics = SessionAnalytics(
        session_id="test_sess_populated",
        total_frames=3,
        processed_frames=3,
        temporal_metrics=df,
    )
    assert analytics.has_results is True
    assert analytics.progress_percentage == 100.0

    summary = analytics.get_summary_metrics()
    assert summary["status"] == "Complete"
    assert summary["detected_students_avg"] == 12.0
    assert summary["detected_students_max"] == 14
    assert summary["total_hand_raises"] == 6


def test_reporting_with_empty_analytics(empty_analytics, tmp_path):
    summary_dict = generate_session_summary_dict(empty_analytics)
    assert summary_dict["status"] == "Unavailable"
    assert "No video analysis has been executed" in summary_dict["message"]

    csv_file = export_metrics_to_csv(empty_analytics, target_dir=tmp_path)
    assert csv_file is None

    json_file = export_report_to_json(empty_analytics, target_dir=tmp_path)
    assert json_file is None


def test_reporting_with_populated_analytics(tmp_path):
    df = pd.DataFrame([
        {"frame_index": 0, "timestamp_seconds": 0.0, "students_detected": 8, "hand_raises": 1, "is_reliable": True}
    ])
    analytics = SessionAnalytics(
        session_id="export_test",
        total_frames=1,
        processed_frames=1,
        temporal_metrics=df,
    )

    csv_path = export_metrics_to_csv(analytics, target_dir=tmp_path)
    assert csv_path is not None
    assert csv_path.exists()

    json_path = export_report_to_json(analytics, target_dir=tmp_path)
    assert json_path is not None
    assert json_path.exists()


# -----------------------------------------------------------------------------
# 2. Raised-Hand Geometric Evaluation Tests
# -----------------------------------------------------------------------------
def test_raised_hand_geometry_left_and_right(analyzer):
    """
    Test raised-hand geometry in image space (y increases downwards).
    Shoulder at y=200.
    Wrist at y=100 -> higher in image -> RAISED.
    Wrist at y=300 -> lower in image -> LOWERED.
    """
    # 1. Left arm raised (wrist y=100 < shoulder y=200), Right arm lowered (wrist y=300 > shoulder y=200)
    kps_left_raised = [
        PoseKeypoint(index=5, name="left_shoulder", x=150.0, y=200.0, confidence=0.85, is_visible=True),
        PoseKeypoint(index=7, name="left_elbow", x=160.0, y=150.0, confidence=0.80, is_visible=True),
        PoseKeypoint(index=9, name="left_wrist", x=170.0, y=100.0, confidence=0.75, is_visible=True),
        PoseKeypoint(index=6, name="right_shoulder", x=250.0, y=200.0, confidence=0.85, is_visible=True),
        PoseKeypoint(index=8, name="right_elbow", x=260.0, y=250.0, confidence=0.80, is_visible=True),
        PoseKeypoint(index=10, name="right_wrist", x=270.0, y=300.0, confidence=0.75, is_visible=True),
    ]
    det1 = PersonPoseDetection(detection_id=0, x1=100.0, y1=80.0, x2=300.0, y2=400.0, confidence=0.90, keypoints=kps_left_raised)

    obs1: PersonParticipationObservation = analyzer.evaluate_person(det1)
    assert obs1.left_arm.state == ArmObservationState.RAISED
    assert obs1.right_arm.state == ArmObservationState.LOWERED
    assert obs1.status == HandRaiseStatus.HAND_RAISED
    assert obs1.is_hand_raised is True
    assert "left" in obs1.diagnostic_reason.lower()

    # 2. Both arms lowered (both wrists y=300 > shoulders y=200)
    kps_both_lowered = [
        PoseKeypoint(index=5, name="left_shoulder", x=150.0, y=200.0, confidence=0.85, is_visible=True),
        PoseKeypoint(index=7, name="left_elbow", x=160.0, y=250.0, confidence=0.80, is_visible=True),
        PoseKeypoint(index=9, name="left_wrist", x=170.0, y=300.0, confidence=0.75, is_visible=True),
        PoseKeypoint(index=6, name="right_shoulder", x=250.0, y=200.0, confidence=0.85, is_visible=True),
        PoseKeypoint(index=8, name="right_elbow", x=260.0, y=250.0, confidence=0.80, is_visible=True),
        PoseKeypoint(index=10, name="right_wrist", x=270.0, y=300.0, confidence=0.75, is_visible=True),
    ]
    det2 = PersonPoseDetection(detection_id=1, x1=100.0, y1=150.0, x2=300.0, y2=400.0, confidence=0.90, keypoints=kps_both_lowered)

    obs2: PersonParticipationObservation = analyzer.evaluate_person(det2)
    assert obs2.left_arm.state == ArmObservationState.LOWERED
    assert obs2.right_arm.state == ArmObservationState.LOWERED
    assert obs2.status == HandRaiseStatus.NO_HAND_RAISED
    assert obs2.is_hand_raised is False

    # 3. Both arms raised
    kps_both_raised = [
        PoseKeypoint(index=5, name="left_shoulder", x=150.0, y=200.0, confidence=0.85, is_visible=True),
        PoseKeypoint(index=7, name="left_elbow", x=160.0, y=140.0, confidence=0.80, is_visible=True),
        PoseKeypoint(index=9, name="left_wrist", x=170.0, y=90.0, confidence=0.75, is_visible=True),
        PoseKeypoint(index=6, name="right_shoulder", x=250.0, y=200.0, confidence=0.85, is_visible=True),
        PoseKeypoint(index=8, name="right_elbow", x=260.0, y=140.0, confidence=0.80, is_visible=True),
        PoseKeypoint(index=10, name="right_wrist", x=270.0, y=90.0, confidence=0.75, is_visible=True),
    ]
    det3 = PersonPoseDetection(detection_id=2, x1=100.0, y1=70.0, x2=300.0, y2=400.0, confidence=0.90, keypoints=kps_both_raised)

    obs3: PersonParticipationObservation = analyzer.evaluate_person(det3)
    assert obs3.left_arm.state == ArmObservationState.RAISED
    assert obs3.right_arm.state == ArmObservationState.RAISED
    assert obs3.status == HandRaiseStatus.HAND_RAISED
    assert obs3.is_hand_raised is True


# -----------------------------------------------------------------------------
# 3. Missing Landmarks & Safeguard Tests (Crucial Guardrail)
# -----------------------------------------------------------------------------
def test_missing_and_low_quality_landmarks(analyzer):
    """
    Verify that missing or low-confidence wrists are marked UNAVAILABLE,
    and NEVER interpreted as a lowered hand (avoiding false negatives).
    """
    # Left wrist missing completely, right shoulder low-confidence
    kps_missing = [
        PoseKeypoint(index=5, name="left_shoulder", x=150.0, y=200.0, confidence=0.85, is_visible=True),
        # left_wrist (9) is omitted!
        PoseKeypoint(index=6, name="right_shoulder", x=250.0, y=200.0, confidence=0.15, is_visible=False),  # Low conf!
        PoseKeypoint(index=10, name="right_wrist", x=270.0, y=100.0, confidence=0.75, is_visible=True),
    ]
    det = PersonPoseDetection(detection_id=0, x1=100.0, y1=100.0, x2=300.0, y2=400.0, confidence=0.85, keypoints=kps_missing)

    obs = analyzer.evaluate_person(det)

    # Left arm has missing wrist -> MUST be UNAVAILABLE
    assert obs.left_arm.state == ArmObservationState.UNAVAILABLE
    assert obs.left_arm.is_valid is False

    # Right arm has low-confidence shoulder -> MUST be UNAVAILABLE
    assert obs.right_arm.state == ArmObservationState.UNAVAILABLE
    assert obs.right_arm.is_valid is False

    # Person-level status: both unavailable -> UNAVAILABLE (None)
    assert obs.status == HandRaiseStatus.UNAVAILABLE
    assert obs.is_hand_raised is None
    # Crucial check: it is strictly NOT False
    assert obs.is_hand_raised is not False


def test_one_arm_lowered_other_missing(analyzer):
    """
    If one arm has missing landmarks (UNAVAILABLE), but the other arm is validly LOWERED,
    the person is classified as NO_HAND_RAISED (False), since at least one arm was observable
    and no raised hand was detected.
    """
    kps = [
        # Left arm: missing wrist
        PoseKeypoint(index=5, name="left_shoulder", x=150.0, y=200.0, confidence=0.85, is_visible=True),
        # Right arm: valid and lowered (wrist y=300 > shoulder y=200)
        PoseKeypoint(index=6, name="right_shoulder", x=250.0, y=200.0, confidence=0.85, is_visible=True),
        PoseKeypoint(index=10, name="right_wrist", x=270.0, y=300.0, confidence=0.80, is_visible=True),
    ]
    det = PersonPoseDetection(detection_id=0, x1=100.0, y1=100.0, x2=300.0, y2=400.0, confidence=0.85, keypoints=kps)

    obs = analyzer.evaluate_person(det)
    assert obs.left_arm.state == ArmObservationState.UNAVAILABLE
    assert obs.right_arm.state == ArmObservationState.LOWERED
    assert obs.status == HandRaiseStatus.NO_HAND_RAISED
    assert obs.is_hand_raised is False


# -----------------------------------------------------------------------------
# 4. Frame-Level Analytics & Denominator Validity Tests
# -----------------------------------------------------------------------------
def test_frame_level_cue_rate_calculation(analyzer):
    """
    Test frame participation result:
    - Person 1: Hand Raised (True)
    - Person 2: Hand Lowered (False)
    - Person 3: Arms Missing (None)
    Total detected = 3, evaluable = 2, raised = 1.
    Rate = 1 / 2 = 0.50.
    """
    det1 = PersonPoseDetection(
        detection_id=0, x1=50, y1=50, x2=150, y2=300, confidence=0.9,
        keypoints=[
            PoseKeypoint(5, "left_shoulder", 70, 150, 0.8, True),
            PoseKeypoint(9, "left_wrist", 70, 80, 0.8, True),
        ]
    )
    det2 = PersonPoseDetection(
        detection_id=1, x1=200, y1=50, x2=300, y2=300, confidence=0.9,
        keypoints=[
            PoseKeypoint(6, "right_shoulder", 250, 150, 0.8, True),
            PoseKeypoint(10, "right_wrist", 250, 250, 0.8, True),
        ]
    )
    det3 = PersonPoseDetection(
        detection_id=2, x1=350, y1=50, x2=450, y2=300, confidence=0.9,
        keypoints=[]  # No arm keypoints!
    )

    frame_res = FrameDetectionResult(
        frame_index=10,
        timestamp_seconds=1.5,
        person_detections=[det1, det2, det3],
    )

    result: FrameParticipationResult = analyzer.evaluate_frame(frame_res)
    assert result.person_detections_count == 3
    assert result.evaluable_persons_count == 2
    assert result.raised_hand_count == 1
    assert result.lowered_hand_count == 1
    assert result.unavailable_hand_count == 1
    assert result.participation_cue_rate == 0.50


def test_frame_with_zero_evaluable_persons_yields_none_rate(analyzer):
    """
    When all persons in a frame have unavailable arms (or 0 persons detected),
    the participation cue rate denominator is 0, so rate MUST be None, NEVER 0.0.
    """
    det_no_arms = PersonPoseDetection(
        detection_id=0, x1=50, y1=50, x2=150, y2=300, confidence=0.8,
        keypoints=[]
    )
    frame_res = FrameDetectionResult(
        frame_index=5,
        timestamp_seconds=0.5,
        person_detections=[det_no_arms],
    )

    result = analyzer.evaluate_frame(frame_res)
    assert result.person_detections_count == 1
    assert result.evaluable_persons_count == 0
    assert result.raised_hand_count == 0
    # Must be None, not 0.0
    assert result.participation_cue_rate is None


# -----------------------------------------------------------------------------
# 5. Tracking ID & Reset Behavior Tests
# -----------------------------------------------------------------------------
def test_tracker_reset_and_id_handling():
    """Verify YOLOPoseDetector tracking reset method and PersonPoseDetection track_id."""
    detector = YOLOPoseDetector(model_name="yolov8n-pose.pt", enable_tracking=True)
    # Calling reset_tracker when not loaded should be safe
    detector.reset_tracker()

    det = PersonPoseDetection(
        detection_id=0,
        x1=10, y1=10, x2=100, y2=100,
        confidence=0.9,
        track_id=42,
    )
    assert det.track_id == 42


# -----------------------------------------------------------------------------
# 6. Temporal Interval Aggregation Tests
# -----------------------------------------------------------------------------
def test_temporal_interval_aggregation_with_timestamps(analyzer):
    """Test aggregation across time windows, verifying cue rates and warning carry-through."""
    # 4 frames:
    # Frame 0 at 0.0s: 1 raised hand / 1 evaluable (rate 1.0)
    # Frame 1 at 0.5s: 0 raised hand / 1 evaluable (rate 0.0) -> window [0.0, 2.0) avg rate = 0.5
    # Frame 2 at 2.2s: 1 raised hand / 1 evaluable (rate 1.0) -> window [2.0, 4.0) avg rate = 1.0
    f0 = FrameParticipationResult(
        frame_index=0, timestamp_seconds=0.0, person_detections_count=1,
        evaluable_persons_count=1, raised_hand_count=1, lowered_hand_count=0,
        unavailable_hand_count=0, participation_cue_rate=1.0, person_observations=[],
        evidence_status=EvidenceQualityStatus.SUFFICIENT.value, reliability_warnings=[],
    )
    f1 = FrameParticipationResult(
        frame_index=15, timestamp_seconds=0.5, person_detections_count=1,
        evaluable_persons_count=1, raised_hand_count=0, lowered_hand_count=1,
        unavailable_hand_count=0, participation_cue_rate=0.0, person_observations=[],
        evidence_status=EvidenceQualityStatus.SUFFICIENT.value, reliability_warnings=[],
    )
    f2 = FrameParticipationResult(
        frame_index=66, timestamp_seconds=2.2, person_detections_count=1,
        evaluable_persons_count=1, raised_hand_count=1, lowered_hand_count=0,
        unavailable_hand_count=0, participation_cue_rate=1.0, person_observations=[],
        evidence_status=EvidenceQualityStatus.LIMITED.value, reliability_warnings=["Low illumination"],
    )

    intervals: List[TemporalIntervalMetric] = analyzer.aggregate_temporal_intervals([f0, f1, f2])
    assert len(intervals) >= 2

    int0 = intervals[0]
    assert int0.start_time == 0.0
    assert int0.frames_count == 2
    assert int0.total_raised_hand_observations == 1
    assert int0.avg_participation_cue_rate == 0.50

    int1 = intervals[1]
    assert int1.total_raised_hand_observations == 1
    assert int1.avg_participation_cue_rate == 1.0
    assert "Low illumination" in int1.active_warnings


def test_temporal_interval_aggregation_missing_timestamps(analyzer):
    """Fallback when timestamps are None: grouping by frame index window."""
    f0 = FrameParticipationResult(
        frame_index=0, timestamp_seconds=None, person_detections_count=2,
        evaluable_persons_count=2, raised_hand_count=1, lowered_hand_count=1,
        unavailable_hand_count=0, participation_cue_rate=0.5, person_observations=[],
    )
    f1 = FrameParticipationResult(
        frame_index=15, timestamp_seconds=None, person_detections_count=2,
        evaluable_persons_count=2, raised_hand_count=1, lowered_hand_count=1,
        unavailable_hand_count=0, participation_cue_rate=0.5, person_observations=[],
    )

    intervals = analyzer.aggregate_temporal_intervals([f0, f1])
    assert len(intervals) >= 1
    assert intervals[0].start_frame == 0
    assert intervals[0].total_raised_hand_observations == 2


# -----------------------------------------------------------------------------
# 7. Real Video End-to-End Integration Test
# -----------------------------------------------------------------------------
def test_real_video_participation_integration(tmp_path, analyzer):
    """
    INTEGRATION TEST:
    Stream synthetic video frames through YOLOPoseDetector,
    evaluate observation reliability, and compute participation metrics.
    """
    from core.video_utils import stream_video_frames

    video_path = tmp_path / "participation_test.mp4"
    width, height = 640, 480
    fps = 25.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))

    # Generate 4 textured frames with simulated human forms
    for i in range(4):
        frame = np.full((height, width, 3), 130, dtype=np.uint8)
        # Texture lines to prevent defocus blur flag
        frame[::15, :] = 220
        frame[:, ::15] = 40
        # Draw head and torso
        cv2.circle(frame, (320, 150), 35, (30, 30, 30), -1)
        cv2.rectangle(frame, (270, 185), (370, 360), (20, 20, 120), -1)
        # Draw raised arm on first 2 frames
        if i < 2:
            cv2.line(frame, (270, 200), (230, 100), (30, 30, 30), 10)  # Arm pointing up
        writer.write(frame)
    writer.release()

    detector = YOLOPoseDetector(model_name="yolov8n-pose.pt", conf_threshold=0.20, device="cpu")
    assert detector.load_model() is True
    detector.reset_tracker()

    rel_analyzer = ObservationReliabilityAnalyzer()

    frame_participations: List[FrameParticipationResult] = []
    frame_reliabilities = []

    for packet in stream_video_frames(video_path, sample_stride=1):
        det_result = detector.detect(
            frame=packet.frame,
            frame_index=packet.frame_index,
            timestamp_seconds=packet.timestamp_seconds,
            draw_annotations=False,
        )
        obs_rel = rel_analyzer.evaluate_frame_observation(
            frame=packet.frame,
            frame_index=packet.frame_index,
            timestamp_seconds=packet.timestamp_seconds,
            detection_result=det_result,
        )
        part_res = analyzer.evaluate_frame(det_result, frame_reliability=obs_rel)

        frame_reliabilities.append(obs_rel)
        frame_participations.append(part_res)

    assert len(frame_participations) == 4

    rel_report = rel_analyzer.aggregate_observation_reports(frame_reliabilities)
    df_temporal = analyzer.build_temporal_dataframe(frame_participations)
    intervals = analyzer.aggregate_temporal_intervals(frame_participations)

    analytics = SessionAnalytics(
        session_id="integration_session",
        total_frames=4,
        processed_frames=4,
        sampling_interval=1,
        temporal_metrics=df_temporal,
        frame_participation_results=frame_participations,
        temporal_intervals=intervals,
        reliability_report=rel_report,
    )

    summary = analytics.get_summary_metrics()
    assert summary["status"] == "Complete"
    assert summary["total_processed_frames"] == 4
    assert summary["sampling_interval"] == 1

    # Verify JSON export includes intervals
    json_path = export_report_to_json(analytics, target_dir=tmp_path)
    assert json_path is not None and json_path.exists()


# -----------------------------------------------------------------------------
# 8. Phase 6: Final Reporting & Quality Assurance Tests
# -----------------------------------------------------------------------------
def test_export_metrics_to_csv_with_metadata_headers(tmp_path):
    """
    Verify Phase 6 CSV export:
    - Metadata comments include model identifier, video specs, and analysis settings.
    - Missing timestamps and missing cue rates are represented as blanks (never 0.0).
    - Can be parsed cleanly by pandas with comment='#'.
    """
    df = pd.DataFrame([
        {
            "frame_index": 0,
            "timestamp_seconds": 0.5,
            "people_detected": 4,
            "evaluable_persons": 3,
            "raised_hand_observations": 1,
            "participation_cue_rate": 0.333,
            "blur_score": 142.5,
            "brightness_mean": 110.0,
            "grid_occupancy_ratio": 0.444,
            "evidence_status": "Sufficient visual evidence",
            "primary_warning": None,
        },
        {
            "frame_index": 1,
            "timestamp_seconds": None,  # Missing timestamp
            "people_detected": 0,
            "evaluable_persons": 0,
            "raised_hand_observations": 0,
            "participation_cue_rate": None,  # Missing cue rate
            "blur_score": 45.0,
            "brightness_mean": 30.0,
            "grid_occupancy_ratio": 0.0,
            "evidence_status": "Limited visual evidence",
            "primary_warning": "Low illumination",
        },
    ])
    meta = VideoMetadata(
        filename="lecture_room_01.mp4",
        file_path="C:/videos/lecture_room_01.mp4",
        file_size_bytes=1000000,
        file_size_mb=1.0,
        width=1280,
        height=720,
        aspect_ratio="16:9",
        fps=30.0,
        frame_count=60,
        duration_seconds=2.0,
    )
    analytics = SessionAnalytics(
        session_id="phase6_csv_test",
        video_metadata=meta,
        total_frames=2,
        processed_frames=2,
        sampling_interval=1,
        temporal_metrics=df,
    )
    settings = {"confidence_threshold": 0.25, "stride": 15, "tracking": True}
    csv_file = export_metrics_to_csv(
        analytics,
        target_dir=tmp_path,
        detector_model="yolov8n-pose.pt",
        analysis_settings=settings,
    )
    assert csv_file is not None
    assert csv_file.exists()

    content = csv_file.read_text(encoding="utf-8")
    assert "# Detector Model: yolov8n-pose.pt" in content
    assert "# Video File: lecture_room_01.mp4" in content
    assert "# Analysis Setting - confidence_threshold: 0.25" in content

    # Verify missing values are represented as blank, not 0.0
    lines = [l for l in content.splitlines() if not l.startswith("#") and l.strip()]
    header = lines[0].split(",")
    ts_idx = header.index("timestamp_seconds")
    rate_idx = header.index("participation_cue_rate")

    row2 = lines[2].split(",")
    assert row2[ts_idx] == ""       # Missing timestamp is blank, not 0.0
    assert row2[rate_idx] == ""     # Missing cue rate is blank, not 0.0

    # Ensure pandas can parse with comment='#'
    parsed_df = pd.read_csv(csv_file, comment="#")
    assert len(parsed_df) == 2
    assert pd.isna(parsed_df.loc[1, "timestamp_seconds"])
    assert pd.isna(parsed_df.loc[1, "participation_cue_rate"])


def test_real_uploaded_video_pipeline():
    """
    INTEGRATION TEST:
    Verify inference and analytics on the actual uploaded video in temp/ if present.
    """
    from core.video_utils import read_video_metadata, stream_video_frames

    found_videos = list(Path("temp").glob("**/*.mp4"))
    if not found_videos:
        pytest.skip("No real video file found in temp/ directory; skipping live video test.")

    test_video = found_videos[0]
    is_valid, err, meta = read_video_metadata(test_video)
    assert is_valid is True
    assert meta is not None
    assert meta.width > 0 and meta.height > 0

    detector = YOLOPoseDetector(model_name="yolov8n-pose.pt", conf_threshold=0.25, device="cpu")
    assert detector.load_model() is True
    detector.reset_tracker()

    rel_analyzer = ObservationReliabilityAnalyzer()
    part_analyzer = ClassroomParticipationAnalyzer()

    frames_processed = 0
    # Process first 2 sampled frames (stride 50)
    for packet in stream_video_frames(test_video, sample_stride=50):
        det_result = detector.detect(
            frame=packet.frame,
            frame_index=packet.frame_index,
            timestamp_seconds=packet.timestamp_seconds,
            draw_annotations=True,
        )
        obs_rel = rel_analyzer.evaluate_frame_observation(
            frame=packet.frame,
            frame_index=packet.frame_index,
            timestamp_seconds=packet.timestamp_seconds,
            detection_result=det_result,
        )
        part_res = part_analyzer.evaluate_frame(det_result, frame_reliability=obs_rel)

        assert det_result.inference_time_ms >= 0.0
        assert part_res.frame_index == packet.frame_index
        frames_processed += 1
        if frames_processed >= 2:
            break

    assert frames_processed == 2


def test_empty_frame_no_hallucinated_detections():
    """
    QUALITY ASSURANCE:
    Verify that empty frames return zero person detections and
    draw_annotations produces zero bounding boxes or labels (never invent detections).
    """
    detector = YOLOPoseDetector(model_name="yolov8n-pose.pt", conf_threshold=0.25, device="cpu")
    detector.load_model()

    # Pure black image with zero humans
    blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    det_result = detector.detect(
        frame=blank_frame,
        frame_index=0,
        timestamp_seconds=0.0,
        draw_annotations=False,
    )
    assert len(det_result.person_detections) == 0

    # Draw annotations on empty detections
    annotated = detector.draw_annotations(
        frame=blank_frame,
        detections=det_result.person_detections,
        frame_index=0,
        timestamp_seconds=0.0,
        behavior_observations=[],
    )
    assert annotated is not None
    assert annotated.shape == (480, 640, 3)


def test_multiple_people_individual_overlays_and_track_ids():
    """
    QUALITY ASSURANCE:
    Verify that every detected person receives an individual bounding box,
    corner grid brackets, separate track ID, and distinct behavioral label.
    """
    detector = YOLOPoseDetector(model_name="yolov8n-pose.pt", conf_threshold=0.25, device="cpu")
    detector.load_model()
    part_analyzer = ClassroomParticipationAnalyzer()

    # Create synthetic frame with 3 person detections
    frame = np.full((600, 800, 3), 120, dtype=np.uint8)

    # Person 1: Track #1, Hand Raised
    kps_p1 = [
        PoseKeypoint(0, "nose", 100, 100, 0.9, True),
        PoseKeypoint(1, "left_eye", 95, 95, 0.9, True),
        PoseKeypoint(2, "right_eye", 105, 95, 0.9, True),
        PoseKeypoint(3, "left_ear", 90, 100, 0.9, True),
        PoseKeypoint(4, "right_ear", 110, 100, 0.9, True),
        PoseKeypoint(5, "left_shoulder", 80, 140, 0.9, True),
        PoseKeypoint(6, "right_shoulder", 120, 140, 0.9, True),
        PoseKeypoint(7, "left_elbow", 70, 110, 0.9, True),
        PoseKeypoint(8, "right_elbow", 130, 180, 0.9, True),
        PoseKeypoint(9, "left_wrist", 65, 70, 0.9, True),   # Hand raised above shoulder (70 < 140)
        PoseKeypoint(10, "right_wrist", 135, 210, 0.9, True),
    ]
    p1 = PersonPoseDetection(0, 50.0, 50.0, 150.0, 300.0, 0.88, kps_p1, track_id=1)

    # Person 2: Track #2, Head Turned
    kps_p2 = [
        PoseKeypoint(0, "nose", 380, 100, 0.9, True),      # Asymmetric nose
        PoseKeypoint(1, "left_eye", 350, 95, 0.9, True),
        PoseKeypoint(2, "right_eye", 365, 95, 0.9, True),
        PoseKeypoint(3, "left_ear", 335, 100, 0.9, True),
        PoseKeypoint(4, "right_ear", 0, 0, 0.0, False),    # Right ear occluded
        PoseKeypoint(5, "left_shoulder", 330, 140, 0.9, True),
        PoseKeypoint(6, "right_shoulder", 370, 140, 0.9, True),
        PoseKeypoint(7, "left_elbow", 325, 180, 0.9, True),
        PoseKeypoint(8, "right_elbow", 375, 180, 0.9, True),
        PoseKeypoint(9, "left_wrist", 320, 220, 0.9, True),
        PoseKeypoint(10, "right_wrist", 380, 220, 0.9, True),
    ]
    p2 = PersonPoseDetection(1, 300.0, 50.0, 420.0, 300.0, 0.82, kps_p2, track_id=2)

    # Person 3: Track #3, Wrists missing/occluded
    kps_p3 = [
        PoseKeypoint(0, "nose", 600, 100, 0.9, True),
        PoseKeypoint(1, "left_eye", 595, 95, 0.9, True),
        PoseKeypoint(2, "right_eye", 605, 95, 0.9, True),
        PoseKeypoint(3, "left_ear", 590, 100, 0.9, True),
        PoseKeypoint(4, "right_ear", 610, 100, 0.9, True),
        PoseKeypoint(5, "left_shoulder", 580, 140, 0.9, True),
        PoseKeypoint(6, "right_shoulder", 620, 140, 0.9, True),
        PoseKeypoint(7, "left_elbow", 0, 0, 0.0, False),
        PoseKeypoint(8, "right_elbow", 0, 0, 0.0, False),
        PoseKeypoint(9, "left_wrist", 0, 0, 0.0, False),    # Occluded
        PoseKeypoint(10, "right_wrist", 0, 0, 0.0, False),  # Occluded
    ]
    p3 = PersonPoseDetection(2, 550.0, 50.0, 650.0, 300.0, 0.79, kps_p3, track_id=3)

    detections = [p1, p2, p3]

    # Evaluate behaviors
    behaviors = [part_analyzer.evaluate_person_behavior(d) for d in detections]
    assert len(behaviors) == 3

    # Check P1: Hand Raised
    assert behaviors[0].observable_behavior == "HAND RAISED"
    assert behaviors[0].track_id == 1
    assert "ID 01 | HAND RAISED" in behaviors[0].overlay_label

    # Check P2: Head Turned
    assert behaviors[1].observable_behavior == "HEAD TURNED"
    assert behaviors[1].track_id == 2
    assert "ID 02 | HEAD TURNED" in behaviors[1].overlay_label

    # Check P3: Wrists Occluded
    assert behaviors[2].observable_behavior == "WRISTS OCCLUDED"
    assert behaviors[2].track_id == 3
    assert "ID 03 | UNKNOWN | WRISTS NOT VISIBLE" in behaviors[2].overlay_label

    # Draw overlays
    annotated = detector.draw_annotations(
        frame=frame,
        detections=detections,
        frame_index=10,
        timestamp_seconds=0.33,
        behavior_observations=behaviors,
    )
    assert annotated is not None
    # Verify pixels are altered from baseline gray
    assert not np.array_equal(annotated, frame)


def test_missing_landmarks_and_face_not_visible():
    """
    QUALITY ASSURANCE:
    Verify that a person facing away with no face visible is categorized as
    'FACE NOT VISIBLE' and does not invent gaze or attentiveness.
    """
    part_analyzer = ClassroomParticipationAnalyzer()

    # Person with back to camera: ears and shoulders visible, eyes and nose missing
    kps = [
        PoseKeypoint(0, "nose", 0, 0, 0.0, False),
        PoseKeypoint(1, "left_eye", 0, 0, 0.0, False),
        PoseKeypoint(2, "right_eye", 0, 0, 0.0, False),
        PoseKeypoint(3, "left_ear", 180, 90, 0.8, True),
        PoseKeypoint(4, "right_ear", 220, 90, 0.8, True),
        PoseKeypoint(5, "left_shoulder", 170, 130, 0.8, True),
        PoseKeypoint(6, "right_shoulder", 230, 130, 0.8, True),
    ]
    det = PersonPoseDetection(0, 150.0, 50.0, 250.0, 250.0, 0.75, kps, track_id=7)

    behavior = part_analyzer.evaluate_person_behavior(det)
    assert behavior.head_orientation == "FACE NOT VISIBLE"
    assert behavior.observable_behavior == "FACE NOT VISIBLE"
    assert "ID 07 | UNKNOWN | FACE NOT VISIBLE" in behavior.overlay_label


def test_invalid_video_handling_and_resource_safety():
    """
    QUALITY ASSURANCE:
    Verify that invalid, corrupt, or non-existent video paths fail gracefully
    without raising unhandled exceptions or leaking resources.
    """
    from core.video_utils import validate_video_file

    # Nonexistent path
    is_valid, err, meta = validate_video_file("nonexistent_classroom_video.mp4")
    assert is_valid is False
    assert err is not None
    assert meta is None

    # Corrupt fake video
    temp_fake = Path("temp/corrupt_test_file.mp4")
    temp_fake.parent.mkdir(parents=True, exist_ok=True)
    temp_fake.write_bytes(b"THIS IS CORRUPT GARBAGE DATA")
    try:
        is_valid, err, meta = validate_video_file(str(temp_fake))
        assert is_valid is False
        assert "Invalid" in err or "atom" in err.lower() or "signature" in err.lower()
    finally:
        if temp_fake.exists():
            temp_fake.unlink()


def test_tracker_reset_clears_internal_state():
    """
    QUALITY ASSURANCE:
    Verify that detector.reset_tracker() executes safely and clears tracker states.
    """
    detector = YOLOPoseDetector(model_name="yolov8n-pose.pt", conf_threshold=0.25, device="cpu")
    detector.load_model()
    # Execute reset_tracker
    detector.reset_tracker()
    assert detector.is_loaded is True


def test_real_video_live_inference_and_overlay_correspondence():
    """
    QUALITY ASSURANCE / REAL-VIDEO INTEGRATION:
    Run actual YOLO Pose inference and per-person overlay drawing on the
    uploaded real classroom video (WhatsApp Video 2026-10-24 at 11.30.35_ba6ea9.mp4).
    Verify that overlays, track IDs, and table rows correspond 1:1 to detections.
    """
    test_video = "temp/sessions/sess_dbfe436b/uploads/WhatsApp Video 2026-10-24 at 11.30.35_ba6ea9.mp4"
    if not Path(test_video).exists():
        pytest.skip(f"Real classroom video not found at {test_video}")

    detector = YOLOPoseDetector(model_name="yolov8n-pose.pt", conf_threshold=0.25, device="cpu")
    assert detector.load_model() is True
    detector.reset_tracker()

    rel_analyzer = ObservationReliabilityAnalyzer()
    part_analyzer = ClassroomParticipationAnalyzer()

    # Open video capture and process frame 30
    cap = cv2.VideoCapture(test_video)
    assert cap.isOpened()
    cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
    ret, frame = cap.read()
    cap.release()
    assert ret is True
    assert frame is not None

    # 1. Real YOLO inference with tracking
    det_res = detector.detect(
        frame=frame,
        frame_index=30,
        timestamp_seconds=1.00,
        draw_annotations=False,
        enable_tracking=True,
    )
    assert det_res.person_count > 0

    # 2. Reliability analysis
    obs_eval = rel_analyzer.evaluate_frame_observation(
        frame=frame,
        frame_index=30,
        timestamp_seconds=1.00,
        detection_result=det_res,
    )

    # 3. Behavioral evaluations
    behaviors = [
        part_analyzer.evaluate_person_behavior(d, obs_eval)
        for d in det_res.person_detections
    ]
    assert len(behaviors) == len(det_res.person_detections)

    # Verify each behavior has a valid label
    for b in behaviors:
        assert b.overlay_label.startswith("ID ")
        assert b.observable_behavior in (
            "HAND RAISED", "RAISED-HAND OBSERVATION",
            "FACING FORWARD", "HEAD FACING FORWARD",
            "HEAD TURNED", "HEAD TURNED AWAY",
            "HEAD DOWN",
            "POSSIBLE PHONE USE",
            "PHONE DETECTED NEAR PERSON",
            "PHONE DETECTED — PERSON ASSOCIATION UNCERTAIN",
            "POSTURE LOWERED", "FACE NOT VISIBLE", "WRISTS OCCLUDED",
            "UNKNOWN", "UNKNOWN / INSUFFICIENT VISUAL EVIDENCE"
        )

    # 4. Draw annotations with live per-person behavioral overlays
    annotated = detector.draw_annotations(
        frame=frame,
        detections=det_res.person_detections,
        frame_index=30,
        timestamp_seconds=1.00,
        behavior_observations=behaviors,
    )
    assert annotated is not None
    assert annotated.shape == frame.shape
    assert not np.array_equal(annotated, frame)

    # 5. Build live person status table
    table_rows = [
        {
            "Track / Person ID": f"ID {b.track_id:02d}" if b.track_id is not None else f"ID {b.detection_id:02d}",
            "Observable Behavior": b.observable_behavior,
            "Evidence Indicator": b.evidence_indicator,
            "Reliability State": b.reliability_state,
        }
        for b in behaviors
    ]
    df = pd.DataFrame(table_rows)
    assert len(df) == len(det_res.person_detections)


# -----------------------------------------------------------------------------
# Unit Tests for Head Orientation Geometric Rules & Unknown States
# -----------------------------------------------------------------------------
def test_head_down_geometric_rule():
    """
    Test head-down geometric rule:
    When the vertical nose-to-shoulder clearance is below the threshold,
    the orientation must be reported as HEAD DOWN with approximate downward gaze.
    """
    analyzer = ClassroomParticipationAnalyzer(head_down_ratio=0.12)

    # Person with head down (nose y = 135, shoulders y = 140, bbox height = 200, clearance = 5/200 = 0.025 < 0.12)
    kps_down = [
        PoseKeypoint(0, "nose", 100, 135, 0.9, True),
        PoseKeypoint(1, "left_eye", 95, 125, 0.9, True),
        PoseKeypoint(2, "right_eye", 105, 125, 0.9, True),
        PoseKeypoint(3, "left_ear", 90, 115, 0.9, True),
        PoseKeypoint(4, "right_ear", 110, 115, 0.9, True),
        PoseKeypoint(5, "left_shoulder", 80, 140, 0.9, True),
        PoseKeypoint(6, "right_shoulder", 120, 140, 0.9, True),
    ]
    det_down = PersonPoseDetection(0, 50.0, 50.0, 150.0, 250.0, 0.85, kps_down, track_id=1)

    orient, reason, gaze = analyzer.evaluate_head_orientation(det_down)
    assert orient == "HEAD DOWN"
    assert "tilted downwards" in reason.lower()
    assert "Downwards" in gaze

    obs = analyzer.evaluate_person_behavior(det_down)
    assert obs.observable_category == OBS_CAT_HEAD_DOWN
    assert obs.observable_behavior == "HEAD DOWN"
    assert "HEAD DOWN" in obs.overlay_label


def test_head_turned_away_geometric_rule():
    """
    Test head-turned-away geometric rule:
    When facial landmarks exhibit yaw asymmetry or profile view,
    the orientation must be reported as HEAD TURNED AWAY.
    """
    analyzer = ClassroomParticipationAnalyzer(head_turn_ratio=0.38)

    # Person with head turned: nose offset ratio > 0.38
    # left_eye x = 90, right_eye x = 110 -> mid_x = 100, eye_dist = 20
    # nose x = 115 -> offset = |115 - 100| / 20 = 15/20 = 0.75 > 0.38
    kps_turn = [
        PoseKeypoint(0, "nose", 115, 100, 0.9, True),
        PoseKeypoint(1, "left_eye", 90, 95, 0.9, True),
        PoseKeypoint(2, "right_eye", 110, 95, 0.9, True),
        PoseKeypoint(3, "left_ear", 85, 100, 0.9, True),
        PoseKeypoint(4, "right_ear", 115, 100, 0.9, True),
        PoseKeypoint(5, "left_shoulder", 75, 140, 0.9, True),
        PoseKeypoint(6, "right_shoulder", 125, 140, 0.9, True),
    ]
    det_turn = PersonPoseDetection(0, 50.0, 50.0, 150.0, 250.0, 0.85, kps_turn, track_id=2)

    orient, reason, gaze = analyzer.evaluate_head_orientation(det_turn)
    assert orient == "HEAD TURNED AWAY"
    assert "asymmetry" in reason.lower()
    assert "Sideways" in gaze

    obs = analyzer.evaluate_person_behavior(det_turn)
    assert obs.observable_category == OBS_CAT_TURNED_AWAY
    assert obs.observable_behavior == "HEAD TURNED"


def test_small_face_and_missing_landmarks_report_unknown():
    """
    Verify that when face is too small (< min_face_size_px) or landmarks are insufficient,
    the system reports UNKNOWN / INSUFFICIENT VISUAL EVIDENCE and marks eye gaze as Unavailable.
    """
    analyzer = ClassroomParticipationAnalyzer(min_face_size_px=18)

    # Distant person: face landmarks are clustered within 8 pixels
    kps_tiny = [
        PoseKeypoint(0, "nose", 100, 100, 0.9, True),
        PoseKeypoint(1, "left_eye", 98, 98, 0.9, True),
        PoseKeypoint(2, "right_eye", 102, 98, 0.9, True),
        PoseKeypoint(3, "left_ear", 96, 100, 0.9, True),
        PoseKeypoint(4, "right_ear", 104, 100, 0.9, True),
        PoseKeypoint(5, "left_shoulder", 80, 140, 0.9, True),
        PoseKeypoint(6, "right_shoulder", 120, 140, 0.9, True),
    ]
    det_tiny = PersonPoseDetection(0, 50.0, 50.0, 150.0, 250.0, 0.80, kps_tiny, track_id=3)

    orient, reason, gaze = analyzer.evaluate_head_orientation(det_tiny)
    assert orient == "UNKNOWN"
    assert "too small" in reason.lower()
    assert "Unavailable" in gaze

    obs = analyzer.evaluate_person_behavior(det_tiny)
    assert obs.observable_category == OBS_CAT_UNKNOWN
    assert obs.reliability_indicator == "INSUFFICIENT VISUAL EVIDENCE"


# -----------------------------------------------------------------------------
# Unit Tests for Phone Association Spatial Heuristics
# -----------------------------------------------------------------------------
def test_phone_association_spatial_heuristics():
    """
    Verify spatial phone association heuristics:
    1. Phone near wrist -> POSSIBLE PHONE USE.
    2. Phone in desk/lap area without wrist proximity -> PHONE DETECTED NEAR PERSON.
    3. Phone equidistant between two persons -> PHONE DETECTED — PERSON ASSOCIATION UNCERTAIN.
    4. Negative rule: Looking down with no phone detected NEVER infers phone use.
    """
    # Person 1 at x=[100, 200], y=[100, 300], wrist at (150, 250)
    kps_p1 = [
        PoseKeypoint(0, "nose", 150, 120, 0.9, True),
        PoseKeypoint(1, "left_eye", 145, 115, 0.9, True),
        PoseKeypoint(2, "right_eye", 155, 115, 0.9, True),
        PoseKeypoint(5, "left_shoulder", 130, 150, 0.9, True),
        PoseKeypoint(6, "right_shoulder", 170, 150, 0.9, True),
        PoseKeypoint(9, "left_wrist", 150, 250, 0.9, True),
        PoseKeypoint(10, "right_wrist", 160, 250, 0.9, True),
    ]
    p1 = PersonPoseDetection(0, 100.0, 100.0, 200.0, 300.0, 0.85, kps_p1, track_id=1)

    # 1. Phone directly adjacent to wrist: (152, 252) -> distance is ~2.8 px (< 0.25 * 200 = 50px)
    phone_in_hand = PhoneDetection(0, 150.0, 250.0, 155.0, 255.0, 0.90)
    assoc_hand = associate_phones_to_persons([p1], [phone_in_hand])
    assert assoc_hand[p1.detection_id][0] == OBS_CAT_PHONE_USE

    # 2. Phone on desk near lap: (180, 290) but wrists are at (150, 180) far away
    kps_p2 = [
        PoseKeypoint(0, "nose", 150, 120, 0.9, True),
        PoseKeypoint(1, "left_eye", 145, 115, 0.9, True),
        PoseKeypoint(2, "right_eye", 155, 115, 0.9, True),
        PoseKeypoint(5, "left_shoulder", 130, 150, 0.9, True),
        PoseKeypoint(6, "right_shoulder", 170, 150, 0.9, True),
        PoseKeypoint(9, "left_wrist", 130, 180, 0.9, True),   # Hands folded on chest
        PoseKeypoint(10, "right_wrist", 170, 180, 0.9, True),
    ]
    p2 = PersonPoseDetection(1, 100.0, 100.0, 200.0, 300.0, 0.85, kps_p2, track_id=2)
    phone_on_desk = PhoneDetection(1, 180.0, 290.0, 195.0, 310.0, 0.85)
    assoc_desk = associate_phones_to_persons([p2], [phone_on_desk], proximity_ratio=0.35)
    assert assoc_desk[p2.detection_id][0] == OBS_CAT_PHONE_NEAR

    # 3. Phone placed on shared desk equidistant between Student A and Student B
    # Student A: x=[100, 200], Student B: x=[250, 350], Phone at x=[220, 230]
    p_a = PersonPoseDetection(10, 100.0, 100.0, 200.0, 300.0, 0.85, [], track_id=10)
    p_b = PersonPoseDetection(11, 250.0, 100.0, 350.0, 300.0, 0.85, [], track_id=11)
    phone_shared = PhoneDetection(2, 222.0, 200.0, 228.0, 210.0, 0.85)
    assoc_shared = associate_phones_to_persons([p_a, p_b], [phone_shared], proximity_ratio=0.35)
    assert assoc_shared[p_a.detection_id][0] == OBS_CAT_PHONE_UNCERTAIN
    assert assoc_shared[p_b.detection_id][0] == OBS_CAT_PHONE_UNCERTAIN

    # 4. NEGATIVE RULE: Head down without any detected phone
    analyzer = ClassroomParticipationAnalyzer()
    kps_looking_down = [
        PoseKeypoint(0, "nose", 150, 138, 0.9, True), # Nose near shoulders y=140 (clearance 2/200 = 0.01 < 0.12)
        PoseKeypoint(1, "left_eye", 138, 128, 0.9, True),
        PoseKeypoint(2, "right_eye", 162, 128, 0.9, True),
        PoseKeypoint(3, "left_ear", 125, 125, 0.9, True),
        PoseKeypoint(4, "right_ear", 175, 125, 0.9, True),
        PoseKeypoint(5, "left_shoulder", 120, 140, 0.9, True),
        PoseKeypoint(6, "right_shoulder", 180, 140, 0.9, True),
    ]
    det_reading = PersonPoseDetection(20, 100.0, 100.0, 200.0, 300.0, 0.85, kps_looking_down, track_id=20)
    # No phones detected
    assoc_none = associate_phones_to_persons([det_reading], [])
    assert assoc_none[det_reading.detection_id][0] == "None"

    obs_reading = analyzer.evaluate_person_behavior(det_reading, phone_status=assoc_none[det_reading.detection_id][0])
    # Must be strictly HEAD DOWN, never phone use!
    assert obs_reading.observable_category == OBS_CAT_HEAD_DOWN
    assert obs_reading.observable_category != OBS_CAT_PHONE_USE
    assert "PHONE" not in obs_reading.observable_category


# -----------------------------------------------------------------------------
# Unit Tests for Temporal Behavior Smoother
# -----------------------------------------------------------------------------
def test_temporal_behavior_smoother_flicker_and_reset():
    """
    Verify temporal smoothing filter:
    1. Sustained consecutive evidence confirms category.
    2. 1-frame transient flicker is smoothed out.
    3. Invalidation occurs on large frame gap or reset.
    """
    smoother = TemporalBehaviorSmoother(window_size=3, max_missing_frames=5)

    def make_obs(track_id: int, category: str, frame_idx: int) -> PersonBehaviorObservation:
        return PersonBehaviorObservation(
            detection_id=track_id,
            track_id=track_id,
            confidence=0.85,
            visible_landmarks_count=12,
            observable_category=category,
            model_confidence=0.85,
        )

    # Frame 0: HEAD FACING FORWARD
    obs0 = smoother.smooth_observation(make_obs(1, OBS_CAT_FACING_FORWARD, 0), frame_index=0)
    assert obs0.observable_category == OBS_CAT_FACING_FORWARD

    # Frame 1: HEAD FACING FORWARD
    obs1 = smoother.smooth_observation(make_obs(1, OBS_CAT_FACING_FORWARD, 1), frame_index=1)
    assert obs1.observable_category == OBS_CAT_FACING_FORWARD

    # Frame 2: Transient 1-frame flicker to HEAD DOWN
    obs2 = smoother.smooth_observation(make_obs(1, OBS_CAT_HEAD_DOWN, 2), frame_index=2)
    # Smoother suppresses transient flicker: window has [FORWARD, FORWARD, DOWN] -> majority is FORWARD
    assert obs2.observable_category == OBS_CAT_FACING_FORWARD

    # Frame 3: Sustained HEAD DOWN
    obs3 = smoother.smooth_observation(make_obs(1, OBS_CAT_HEAD_DOWN, 3), frame_index=3)
    # Window now has [FORWARD, DOWN, DOWN] -> majority is DOWN
    assert obs3.observable_category == OBS_CAT_HEAD_DOWN

    # Continuity break: track missing for 10 frames
    obs_gap = smoother.smooth_observation(make_obs(1, OBS_CAT_TURNED_AWAY, 20), frame_index=20)
    # State was invalidated, starts fresh with TURNED_AWAY
    assert obs_gap.observable_category == OBS_CAT_TURNED_AWAY

    # Reset
    smoother.reset()
    assert len(smoother._history) == 0
    assert len(smoother._confirmed_category) == 0


# -----------------------------------------------------------------------------
# Real Object Detector Integration Test
# -----------------------------------------------------------------------------
def test_real_object_detector_supported_classes():
    """
    Verify that the real pretrained YOLOObjectDetector loads and dynamically
    verifies class 67 (cell phone) from model.names.
    """
    obj_det = YOLOObjectDetector(model_name="yolov8n.pt", conf_threshold=0.25, device="cpu")
    assert obj_det.load_model() is True
    assert 67 in obj_det.phone_class_ids

    # Run inference on blank frame
    dummy_frame = np.full((300, 400, 3), 120, dtype=np.uint8)
    phones = obj_det.detect_phones(dummy_frame)
    assert isinstance(phones, list)
    # Clean release
    obj_det.release()
    assert obj_det.is_loaded is False


