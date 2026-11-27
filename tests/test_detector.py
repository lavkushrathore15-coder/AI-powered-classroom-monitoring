"""
tests/test_detector.py
Unit tests and real integration tests for Person and Pose Detection (Phase 3).
- Deterministic unit tests with mocked model outputs (NOT evidence of model accuracy).
- Real integration test with actual pretrained YOLOv8n-pose weights on CPU.
"""

from unittest.mock import MagicMock, patch
import numpy as np
import pytest
import torch

from core.detector import (
    COCO_KEYPOINT_NAMES,
    FrameDetectionResult,
    PersonPoseDetection,
    PoseKeypoint,
    YOLOPoseDetector,
)


# =============================================================================
# PART 1: Deterministic Unit Tests with Mocked Model Outputs
# NOTE: These unit tests verify parsing and data contract integrity only;
# they MUST NOT be presented as evidence of real model accuracy.
# =============================================================================

def test_pose_keypoint_get_by_name_and_index():
    kp_nose = PoseKeypoint(index=0, name="nose", x=100.0, y=120.0, confidence=0.88, is_visible=True)
    kp_wrist = PoseKeypoint(index=9, name="left_wrist", x=150.0, y=90.0, confidence=0.75, is_visible=True)
    kp_low = PoseKeypoint(index=16, name="right_ankle", x=0.0, y=0.0, confidence=0.10, is_visible=False)

    person = PersonPoseDetection(
        detection_id=0,
        x1=50.0,
        y1=40.0,
        x2=200.0,
        y2=300.0,
        confidence=0.85,
        keypoints=[kp_nose, kp_wrist, kp_low],
    )

    # Retrieval by name
    assert person.get_keypoint("nose") == kp_nose
    assert person.get_keypoint("left_wrist") == kp_wrist
    assert person.get_keypoint("right_ankle") == kp_low
    assert person.get_keypoint("nonexistent_landmark") is None

    # Retrieval by index
    assert person.get_keypoint(0) == kp_nose
    assert person.get_keypoint(9) == kp_wrist
    assert person.get_keypoint(99) is None

    # Visibility check
    assert person.get_keypoint("nose").is_visible is True
    assert person.get_keypoint("right_ankle").is_visible is False


def test_parse_results_with_mocked_ultralytics_output():
    """Deterministic test verifying conversion from Ultralytics Results to PersonPoseDetection."""
    detector = YOLOPoseDetector()

    # Mock Ultralytics Results object
    mock_res = MagicMock()

    # Create 2 mock boxes: [x1, y1, x2, y2]
    mock_boxes = MagicMock()
    mock_boxes.__len__.return_value = 2
    mock_boxes.xyxy = [
        torch.tensor([10.0, 20.0, 100.0, 200.0]),
        torch.tensor([150.0, 50.0, 250.0, 280.0]),
    ]
    mock_boxes.conf = [torch.tensor(0.92), torch.tensor(0.78)]
    mock_res.boxes = mock_boxes

    # Create 2 sets of 17 keypoints (x, y, conf)
    kp1_data = torch.zeros((17, 3))
    kp1_data[0] = torch.tensor([50.0, 40.0, 0.95])  # nose
    kp1_data[5] = torch.tensor([40.0, 80.0, 0.88])  # left_shoulder

    kp2_data = torch.zeros((17, 3))
    kp2_data[0] = torch.tensor([200.0, 70.0, 0.82])

    mock_keypoints = MagicMock()
    mock_keypoints.data = [kp1_data, kp2_data]
    mock_res.keypoints = mock_keypoints

    detections = detector._parse_results(mock_res)
    assert len(detections) == 2

    # Check Detection 0
    det0 = detections[0]
    assert det0.detection_id == 0
    assert det0.bbox == (10.0, 20.0, 100.0, 200.0)
    assert pytest.approx(det0.confidence, 0.01) == 0.92
    assert len(det0.keypoints) == 17
    assert det0.get_keypoint("nose").x == 50.0
    assert det0.get_keypoint("nose").is_visible is True
    assert det0.get_keypoint("left_shoulder").is_visible is True
    # An unpopulated landmark (0, 0, 0) should be marked not visible
    assert det0.get_keypoint("right_ankle").is_visible is False

    # Check Detection 1
    det1 = detections[1]
    assert det1.detection_id == 1
    assert det1.bbox == (150.0, 50.0, 250.0, 280.0)
    assert pytest.approx(det1.confidence, 0.01) == 0.78


def test_draw_annotations_with_timestamp_available():
    """Verify drawing bounding boxes, labels, and header badge on canvas."""
    detector = YOLOPoseDetector()
    frame = np.full((300, 400, 3), 100, dtype=np.uint8)

    det = PersonPoseDetection(
        detection_id=0,
        x1=50.0,
        y1=50.0,
        x2=150.0,
        y2=250.0,
        confidence=0.89,
        keypoints=[
            PoseKeypoint(0, "nose", 100.0, 70.0, 0.9, True),
            PoseKeypoint(5, "left_shoulder", 80.0, 100.0, 0.85, True),
            PoseKeypoint(6, "right_shoulder", 120.0, 100.0, 0.85, True),
        ],
    )

    annotated = detector.draw_annotations(
        frame=frame,
        detections=[det],
        frame_index=15,
        timestamp_seconds=0.5,
    )

    assert annotated is not None
    assert annotated.shape == frame.shape
    # Frame pixels should be modified by drawing
    assert not np.array_equal(annotated, frame)


def test_draw_annotations_with_timestamp_unavailable():
    """Verify header badge displays 'Unavailable' when timestamp is None."""
    detector = YOLOPoseDetector()
    frame = np.full((200, 300, 3), 100, dtype=np.uint8)

    annotated = detector.draw_annotations(
        frame=frame,
        detections=[],
        frame_index=42,
        timestamp_seconds=None,
    )
    assert annotated is not None
    assert annotated.shape == frame.shape


def test_detect_empty_frame():
    detector = YOLOPoseDetector()
    empty = np.array([])
    res = detector.detect(empty, frame_index=0)
    assert res.error_message is not None
    assert len(res.person_detections) == 0


def test_detector_load_model_failure():
    """Test handling of invalid model weights path without crashing."""
    detector = YOLOPoseDetector(model_name="nonexistent_fake_weights.pt")
    success = detector.load_model()
    assert success is False
    assert detector.is_loaded is False
    assert detector.load_error is not None

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    res = detector.detect(frame, frame_index=0)
    assert res.error_message is not None
    assert "Failed to load" in res.error_message


# =============================================================================
# PART 2: Genuine Integration Test with Real Pretrained YOLOv8n-Pose Weights
# =============================================================================

def test_real_pretrained_yolo_inference_integration():
    """
    GENUINE INTEGRATION TEST:
    Loads the real 'yolov8n-pose.pt' model on CPU, runs real inference on an
    image, and verifies output parsing, inference timing, and resource handling.
    """
    detector = YOLOPoseDetector(model_name="yolov8n-pose.pt", conf_threshold=0.20, device="cpu")
    loaded = detector.load_model()
    assert loaded is True, f"Failed to load real model weights: {detector.load_error}"
    assert detector.is_loaded is True

    # Create a realistic test image with geometric human-like silhouette
    test_img = np.full((480, 640, 3), 180, dtype=np.uint8)
    # Head
    import cv2
    cv2.circle(test_img, (320, 120), 40, (30, 30, 30), -1)
    # Torso
    cv2.rectangle(test_img, (270, 160), (370, 340), (20, 20, 120), -1)
    # Legs
    cv2.rectangle(test_img, (270, 340), (310, 460), (10, 10, 10), -1)
    cv2.rectangle(test_img, (330, 340), (370, 460), (10, 10, 10), -1)

    # Execute genuine inference
    res = detector.detect(
        frame=test_img,
        frame_index=1,
        timestamp_seconds=0.033,
        draw_annotations=True,
    )

    assert res.error_message is None
    assert res.inference_time_ms > 0.0
    assert res.annotated_frame is not None
    assert res.annotated_frame.shape == test_img.shape
    assert isinstance(res.person_detections, list)

    # Clean up detector
    detector.release()
    assert detector.is_loaded is False


def test_real_pretrained_yolo_video_pipeline_integration(tmp_path):
    """
    GENUINE VIDEO INTEGRATION TEST:
    Generates a 6-frame video using OpenCV VideoWriter, streams it sequentially
    using stream_video_frames, runs real CPU inference on each frame using
    the actual pretrained YOLOv8n-pose weights, and checks results.
    """
    import cv2
    from core.video_utils import stream_video_frames

    video_path = tmp_path / "integration_test_stream.mp4"
    width, height = 640, 480
    fps = 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))

    for i in range(6):
        frame = np.full((height, width, 3), 150, dtype=np.uint8)
        # Draw silhouette
        cv2.circle(frame, (320, 120), 40, (30, 30, 30), -1)
        cv2.rectangle(frame, (270, 160), (370, 340), (20, 20, 120), -1)
        writer.write(frame)
    writer.release()

    detector = YOLOPoseDetector(model_name="yolov8n-pose.pt", conf_threshold=0.20, device="cpu")
    assert detector.load_model() is True

    processed_frames = []
    for packet in stream_video_frames(video_path, sample_stride=2):
        res = detector.detect(
            frame=packet.frame,
            frame_index=packet.frame_index,
            timestamp_seconds=packet.timestamp_seconds,
            draw_annotations=True,
        )
        assert res.error_message is None
        assert res.annotated_frame is not None
        assert res.frame_index == packet.frame_index
        processed_frames.append(res)

    assert len(processed_frames) == 3  # 6 frames with stride 2
    detector.release()
