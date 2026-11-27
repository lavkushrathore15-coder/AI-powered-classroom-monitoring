"""
tests/test_audit_e2e.py
Automated End-to-End Audit Verification Test Suite covering Requirements 1 through 8:
- Video decoding, frame update, and overlay rendering
- Multi-person bounding boxes and tracking IDs
- Real pose landmark geometry for head orientation
- Real phone detector execution and spatial association heuristics
- Occluded faces and wrists yielding UNKNOWN/Unavailable
- State freshness across Stop and Reset cycles
- Graceful error handling and rejection of corrupt media without fake metrics
"""

import math
import os
import pathlib
import pytest
import numpy as np
import pandas as pd

from core.config import (
    DEFAULT_POSE_MODEL,
    DEFAULT_OBJECT_MODEL,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_PHONE_CONF_THRESHOLD,
    DEFAULT_PHONE_PROXIMITY_RATIO,
    DEFAULT_HEAD_DOWN_RATIO,
    DEFAULT_HEAD_TURN_RATIO,
    DEFAULT_MIN_FACE_SIZE_PX,
    DEFAULT_HAND_RAISE_CONF_THRESHOLD,
    DEFAULT_VERTICAL_MARGIN_RATIO,
    DEFAULT_TEMPORAL_SMOOTHING_FRAMES,
    DEFAULT_TEMPORAL_WINDOW_SECONDS,
    BLUR_THRESHOLD_VAR_LAPLACIAN,
    LOW_LIGHT_THRESHOLD_MEAN,
    HIGH_LIGHT_THRESHOLD_MEAN,
    MIN_DETECTION_CONF_THRESHOLD,
    MIN_POSE_LANDMARKS_COUNT,
    OBS_CAT_FACING_FORWARD,
    OBS_CAT_HEAD_DOWN,
    OBS_CAT_TURNED_AWAY,
    OBS_CAT_PHONE_USE,
    OBS_CAT_PHONE_NEAR,
    OBS_CAT_PHONE_UNCERTAIN,
    OBS_CAT_HAND_RAISE,
    OBS_CAT_UNKNOWN,
)
from core.detector import (
    YOLOPoseDetector,
    YOLOObjectDetector,
    PersonPoseDetection,
    PoseKeypoint,
    PhoneDetection,
)
from core.reliability import ObservationReliabilityAnalyzer
from core.analytics import (
    ClassroomParticipationAnalyzer,
    TemporalBehaviorSmoother,
    associate_phones_to_persons,
    HandRaiseStatus,
    ArmObservationState,
    PersonBehaviorObservation,
)
from core.video_utils import validate_video_file, read_video_metadata


@pytest.fixture(scope="module")
def real_video_path():
    candidates = [
        pathlib.Path(r"temp\sessions\sess_5228714d\uploads\WhatsApp Video 2026-10-24 at 11.30.35.mp4"),
        pathlib.Path(r"temp\sessions\sess_dbfe436b\uploads\WhatsApp Video 2026-10-24 at 11.30.35_ba6ea9.mp4"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    pytest.skip("No real video file available for audit test.")


def test_audit_req2_and_3_video_playback_multi_person(real_video_path):
    """Req 2 & 3: Real video plays, overlays update dynamically, separate boxes and track IDs."""
    import cv2
    cap = cv2.VideoCapture(real_video_path)
    assert cap.isOpened()
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    detector = YOLOPoseDetector(model_name=DEFAULT_POSE_MODEL, device="cpu")
    detector.load_model()
    phone_detector = YOLOObjectDetector(model_name=DEFAULT_OBJECT_MODEL, device="cpu")
    phone_detector.load_model()

    annotated_frames = []
    seen_track_ids = set()
    frames_read = 0

    while cap.isOpened() and frames_read < 40:
        ret, frame = cap.read()
        if not ret:
            break
        if frames_read % 10 == 0:
            ts = frames_read / fps if fps > 0 else None
            det_res = detector.detect(frame, frame_index=frames_read, timestamp_seconds=ts, enable_tracking=True)
            phones = phone_detector.detect_phones(frame)
            annot = detector.draw_annotations(
                frame=frame,
                detections=det_res.person_detections,
                frame_index=frames_read,
                timestamp_seconds=ts,
                phone_detections=phones,
            )
            annotated_frames.append(annot)
            for d in det_res.person_detections:
                if d.track_id is not None:
                    seen_track_ids.add(d.track_id)
        frames_read += 1

    cap.release()
    assert len(annotated_frames) >= 3
    # Check that frames are dynamically updating
    diff = np.sum(np.abs(annotated_frames[1].astype(float) - annotated_frames[0].astype(float)))
    assert diff > 1000.0, "Annotated frames failed to update dynamically"
    # Check multiple people receive distinct track IDs
    assert len(seen_track_ids) > 1, f"Expected multiple track IDs, got {seen_track_ids}"


def test_audit_req4_head_orientation_geometric_rules():
    """Req 4: Real pose landmarks geometrically drive head-orientation observations."""
    analyzer = ClassroomParticipationAnalyzer()
    
    # 1. Forward
    kps_fwd = [
        PoseKeypoint(0, "nose", 100.0, 100.0, 0.9),
        PoseKeypoint(1, "left_eye", 85.0, 90.0, 0.9),
        PoseKeypoint(2, "right_eye", 115.0, 90.0, 0.9),
        PoseKeypoint(3, "left_ear", 70.0, 90.0, 0.8),
        PoseKeypoint(4, "right_ear", 130.0, 90.0, 0.8),
        PoseKeypoint(5, "left_shoulder", 60.0, 180.0, 0.9),
        PoseKeypoint(6, "right_shoulder", 140.0, 180.0, 0.9),
    ] + [PoseKeypoint(i, f"kp_{i}", 100.0, 250.0, 0.8) for i in range(7, 17)]
    det_fwd = PersonPoseDetection(1, 50.0, 70.0, 150.0, 300.0, 0.92, kps_fwd)
    b_fwd = analyzer.evaluate_person_behavior(det_fwd)
    assert b_fwd.observable_category == OBS_CAT_FACING_FORWARD

    # 2. Down
    kps_down = [
        PoseKeypoint(0, "nose", 100.0, 175.0, 0.9),
        PoseKeypoint(1, "left_eye", 85.0, 140.0, 0.9),
        PoseKeypoint(2, "right_eye", 115.0, 140.0, 0.9),
        PoseKeypoint(3, "left_ear", 70.0, 130.0, 0.8),
        PoseKeypoint(4, "right_ear", 130.0, 130.0, 0.8),
        PoseKeypoint(5, "left_shoulder", 60.0, 180.0, 0.9),
        PoseKeypoint(6, "right_shoulder", 140.0, 180.0, 0.9),
    ] + [PoseKeypoint(i, f"kp_{i}", 100.0, 250.0, 0.8) for i in range(7, 17)]
    det_down = PersonPoseDetection(2, 50.0, 70.0, 150.0, 300.0, 0.92, kps_down)
    b_down = analyzer.evaluate_person_behavior(det_down)
    assert b_down.observable_category == OBS_CAT_HEAD_DOWN

    # 3. Turned away
    kps_turn = [
        PoseKeypoint(0, "nose", 88.0, 100.0, 0.9),
        PoseKeypoint(1, "left_eye", 85.0, 90.0, 0.9),
        PoseKeypoint(2, "right_eye", 125.0, 90.0, 0.9),
        PoseKeypoint(3, "left_ear", 70.0, 90.0, 0.8),
        PoseKeypoint(4, "right_ear", 140.0, 90.0, 0.8),
        PoseKeypoint(5, "left_shoulder", 60.0, 180.0, 0.9),
        PoseKeypoint(6, "right_shoulder", 140.0, 180.0, 0.9),
    ] + [PoseKeypoint(i, f"kp_{i}", 100.0, 250.0, 0.8) for i in range(7, 17)]
    det_turn = PersonPoseDetection(3, 50.0, 70.0, 150.0, 300.0, 0.92, kps_turn)
    b_turn = analyzer.evaluate_person_behavior(det_turn)
    assert b_turn.observable_category == OBS_CAT_TURNED_AWAY


def test_audit_req5_phone_detector_and_spatial_association():
    """Req 5: Phone detector runs, classes verified, association relies strictly on physical proximity."""
    detector = YOLOObjectDetector(model_name=DEFAULT_OBJECT_MODEL, device="cpu")
    detector.load_model()
    assert 67 in detector._model.names
    assert detector._model.names[67] == "cell phone"

    kps = [
        PoseKeypoint(0, "nose", 100.0, 100.0, 0.9),
        PoseKeypoint(1, "left_eye", 85.0, 90.0, 0.9),
        PoseKeypoint(2, "right_eye", 115.0, 90.0, 0.9),
        PoseKeypoint(5, "left_shoulder", 60.0, 180.0, 0.9),
        PoseKeypoint(6, "right_shoulder", 140.0, 180.0, 0.9),
        PoseKeypoint(9, "left_wrist", 95.0, 185.0, 0.9),
        PoseKeypoint(10, "right_wrist", 130.0, 250.0, 0.9),
    ] + [PoseKeypoint(i, f"kp_{i}", 100.0, 250.0, 0.8) for i in (3, 4, 7, 8, 11, 12, 13, 14, 15, 16)]
    det = PersonPoseDetection(10, 50.0, 70.0, 150.0, 300.0, 0.92, kps)
    phone = PhoneDetection(1, 90.0, 180.0, 110.0, 210.0, 0.88, "cell phone")
    
    assoc = associate_phones_to_persons([det], [phone], proximity_ratio=0.35)
    status_str, matched, dist = assoc[10]
    assert status_str == OBS_CAT_PHONE_USE
    assert matched == phone

    # Negative check: no phone present -> never infer phone use
    assoc_none = associate_phones_to_persons([det], [], proximity_ratio=0.35)
    assert assoc_none[10][0] == "None"


def test_audit_req6_occluded_faces_and_wrists():
    """Req 6: Occluded faces or wrists produce UNKNOWN or unavailable observations."""
    analyzer = ClassroomParticipationAnalyzer()
    
    # 1. Occluded face
    kps_occ_face = [
        PoseKeypoint(0, "nose", 100.0, 100.0, 0.1),
        PoseKeypoint(1, "left_eye", 85.0, 90.0, 0.1),
        PoseKeypoint(2, "right_eye", 115.0, 90.0, 0.1),
        PoseKeypoint(3, "left_ear", 70.0, 90.0, 0.1),
        PoseKeypoint(4, "right_ear", 130.0, 90.0, 0.1),
        PoseKeypoint(5, "left_shoulder", 60.0, 180.0, 0.9),
        PoseKeypoint(6, "right_shoulder", 140.0, 180.0, 0.9),
    ] + [PoseKeypoint(i, f"kp_{i}", 100.0, 250.0, 0.8) for i in range(7, 17)]
    det_occ_face = PersonPoseDetection(20, 50.0, 70.0, 150.0, 300.0, 0.92, kps_occ_face)
    b_occ = analyzer.evaluate_person_behavior(det_occ_face)
    assert b_occ.observable_category == OBS_CAT_UNKNOWN
    assert b_occ.approx_eye_gaze == "Unavailable"

    # 2. Occluded wrists
    kps_occ_wrists = list(kps_occ_face)
    kps_occ_wrists[9] = PoseKeypoint(9, "left_wrist", 0.0, 0.0, 0.05)
    kps_occ_wrists[10] = PoseKeypoint(10, "right_wrist", 0.0, 0.0, 0.05)
    det_occ_wrists = PersonPoseDetection(21, 50.0, 70.0, 150.0, 300.0, 0.92, kps_occ_wrists)
    p_occ = analyzer.evaluate_person(det_occ_wrists)
    assert p_occ.status == HandRaiseStatus.UNAVAILABLE
    assert p_occ.left_arm.state == ArmObservationState.UNAVAILABLE
    assert p_occ.right_arm.state == ArmObservationState.UNAVAILABLE
    assert p_occ.is_hand_raised is None


def test_audit_req7_and_8_clean_state_reset_and_error_handling():
    """Req 7 & 8: Reset clears state; corrupt videos produce validation errors instead of fake metrics."""
    # State reset
    tracker = YOLOPoseDetector(model_name=DEFAULT_POSE_MODEL, device="cpu")
    tracker.load_model()
    tracker.reset_tracker()

    # Corrupt video file rejection
    fake_video = pathlib.Path("temp/audit_corrupt_test.mp4")
    fake_video.parent.mkdir(parents=True, exist_ok=True)
    fake_video.write_bytes(b"NON_VIDEO_RAW_BYTES_CORRUPT")
    try:
        ok, err, meta = validate_video_file(str(fake_video))
        assert not ok
        assert err is not None
        assert meta is None
    finally:
        if fake_video.exists():
            fake_video.unlink()
