"""
core/detector.py
Person and Pose Detection module using Ultralytics YOLO Pose models.
Adheres strictly to Phase 3 requirements:
- Uses compatible pretrained lightweight model (yolov8n-pose.pt) optimized for CPU.
- Extracts actual person detections, bounding boxes, confidences, and 17 COCO keypoints.
- Does not invent landmarks, unique student tracking, or emotions.
- Draws annotations with frame indices, available timestamps, boxes, and skeleton lines.
- Handles model loading errors and inference exceptions gracefully without fake data.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from core.config import (
    DEFAULT_OBJECT_MODEL,
    DEFAULT_PHONE_CLASS_NAME,
    DEFAULT_PHONE_CONF_THRESHOLD,
)

# Standard COCO 17 Pose Keypoint definitions
COCO_KEYPOINT_NAMES = [
    "nose",            # 0
    "left_eye",        # 1
    "right_eye",       # 2
    "left_ear",        # 3
    "right_ear",       # 4
    "left_shoulder",   # 5
    "right_shoulder",  # 6
    "left_elbow",      # 7
    "right_elbow",     # 8
    "left_wrist",      # 9
    "right_wrist",     # 10
    "left_hip",        # 11
    "right_hip",       # 12
    "left_knee",       # 13
    "right_knee",      # 14
    "left_ankle",      # 15
    "right_ankle",     # 16
]

# COCO Pose Skeleton edge connections (pairs of keypoint indices)
COCO_SKELETON_EDGES: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (1, 3), (2, 4),          # Head & face
    (5, 6), (5, 11), (6, 12), (11, 12),      # Torso
    (5, 7), (7, 9),                           # Left arm
    (6, 8), (8, 10),                          # Right arm
    (11, 13), (13, 15),                       # Left leg
    (12, 14), (14, 16),                       # Right leg
]


@dataclass
class PoseKeypoint:
    """Represents a single anatomical landmark detected by the pose model."""
    index: int
    name: str
    x: float
    y: float
    confidence: float
    is_visible: bool = True


@dataclass
class PersonPoseDetection:
    """
    Represents an individual person detection within a single frame.
    IMPORTANT: A detection is NOT a unique student. Detections across frames
    must not be summed to count unique individuals.
    """
    detection_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    keypoints: List[PoseKeypoint] = field(default_factory=list)
    track_id: Optional[int] = None

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def get_keypoint(self, name_or_idx: Union[str, int]) -> Optional[PoseKeypoint]:
        """Retrieve keypoint by standard name or integer index."""
        if isinstance(name_or_idx, int):
            for kp in self.keypoints:
                if kp.index == name_or_idx:
                    return kp
        elif isinstance(name_or_idx, str):
            target = name_or_idx.lower().strip()
            for kp in self.keypoints:
                if kp.name == target:
                    return kp
        return None


@dataclass
class PhoneDetection:
    """Represents a single cell-phone object detected by the object model."""
    detection_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_name: str = "cell phone"

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def width(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)


@dataclass
class FrameDetectionResult:
    """Result of person pose detection on a single video frame."""
    frame_index: int
    timestamp_seconds: Optional[float]
    person_detections: List[PersonPoseDetection] = field(default_factory=list)
    phone_detections: List[PhoneDetection] = field(default_factory=list)
    annotated_frame: Optional[np.ndarray] = None
    inference_time_ms: float = 0.0
    error_message: Optional[str] = None

    @property
    def person_count(self) -> int:
        """Count of person detections in this specific frame."""
        return len(self.person_detections)


class BasePoseDetector(ABC):
    """Abstract interface for person pose detector implementations."""

    @abstractmethod
    def load_model(self) -> bool:
        """Load pretrained model weights."""
        pass

    @abstractmethod
    def detect(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_seconds: Optional[float] = None,
    ) -> FrameDetectionResult:
        """Run pose inference on a single frame."""
        pass


class YOLOPoseDetector(BasePoseDetector):
    """
    Ultralytics YOLO Pose Detector implementation for CPU inference.
    Uses 'yolov8n-pose.pt' (nano model) as the default lightweight architecture.
    """

    DEFAULT_MODEL_NAME = "yolov8n-pose.pt"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        conf_threshold: float = 0.25,
        imgsz: int = 640,
        device: str = "cpu",
        min_keypoint_conf: float = 0.30,
        enable_tracking: bool = False,
    ):
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.device = device
        self.min_keypoint_conf = min_keypoint_conf
        self.enable_tracking = enable_tracking
        self._model = None
        self._is_loaded = False
        self._load_error: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def reset_tracker(self) -> None:
        """
        Reset persistent tracking state between videos.
        Clears internal tracking IDs and Kalman filter states.
        """
        try:
            if self._model is not None and hasattr(self._model, "predictor") and self._model.predictor is not None:
                if hasattr(self._model.predictor, "trackers") and self._model.predictor.trackers:
                    for tracker in self._model.predictor.trackers:
                        if hasattr(tracker, "reset"):
                            tracker.reset()
        except Exception:
            pass

    def load_model(self) -> bool:
        """
        Load the Ultralytics YOLO pose model weights into memory.
        Safe against network errors, missing files, or corrupted checkpoints.
        """
        try:
            from ultralytics import YOLO

            # Load model (automatically downloads from official Ultralytics release if not local)
            self._model = YOLO(self.model_name)
            self._is_loaded = True
            self._load_error = None
            return True
        except Exception as exc:
            self._is_loaded = False
            self._model = None
            self._load_error = f"Failed to load YOLO model '{self.model_name}': {str(exc)}"
            return False

    def detect(
        self,
        frame: np.ndarray,
        frame_index: int = 0,
        timestamp_seconds: Optional[float] = None,
        draw_annotations: bool = True,
        enable_tracking: Optional[bool] = None,
        hand_raise_states: Optional[Dict[int, bool]] = None,
        behavior_observations: Optional[List[Any]] = None,
        phone_detections: Optional[List[PhoneDetection]] = None,
    ) -> FrameDetectionResult:
        """
        Execute person and pose detection on a single frame.
        Guarantees:
        - No fake detections if image is invalid or model fails.
        - Preserves frame index and true timestamp.
        - Only draws annotations when valid model outputs exist.
        - Supports optional persistent tracking without conflating IDs with real identities.
        """
        if frame is None or frame.size == 0:
            return FrameDetectionResult(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                error_message="Empty or invalid input frame.",
            )

        if not self._is_loaded or self._model is None:
            if not self.load_model():
                return FrameDetectionResult(
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    error_message=self._load_error or "Model is not loaded.",
                )

        import time
        start_time = time.perf_counter()

        use_tracking = self.enable_tracking if enable_tracking is None else enable_tracking

        try:
            if use_tracking:
                try:
                    results = self._model.track(
                        source=frame,
                        conf=self.conf_threshold,
                        imgsz=self.imgsz,
                        device=self.device,
                        persist=True,
                        tracker="bytetrack.yaml",
                        verbose=False,
                    )
                except Exception:
                    # Fallback safely to prediction if tracker fails
                    results = self._model.predict(
                        source=frame,
                        conf=self.conf_threshold,
                        imgsz=self.imgsz,
                        device=self.device,
                        verbose=False,
                    )
            else:
                results = self._model.predict(
                    source=frame,
                    conf=self.conf_threshold,
                    imgsz=self.imgsz,
                    device=self.device,
                    verbose=False,
                )

            inference_ms = (time.perf_counter() - start_time) * 1000.0

            if not results or len(results) == 0:
                annotated = frame.copy() if draw_annotations else None
                if annotated is not None:
                    annotated = self._draw_header_badge(annotated, frame_index, timestamp_seconds, 0)
                return FrameDetectionResult(
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    person_detections=[],
                    phone_detections=phone_detections or [],
                    annotated_frame=annotated,
                    inference_time_ms=inference_ms,
                )

            res = results[0]
            detections = self._parse_results(res)

            annotated = None
            if draw_annotations:
                annotated = self.draw_annotations(
                    frame=frame,
                    detections=detections,
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    hand_raise_states=hand_raise_states,
                    behavior_observations=behavior_observations,
                    phone_detections=phone_detections,
                )

            return FrameDetectionResult(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                person_detections=detections,
                phone_detections=phone_detections or [],
                annotated_frame=annotated,
                inference_time_ms=inference_ms,
            )

        except Exception as exc:
            return FrameDetectionResult(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                person_detections=[],
                error_message=f"Inference error on frame {frame_index}: {str(exc)}",
            )

    def _parse_results(self, res) -> List[PersonPoseDetection]:
        """
        Safely parse Ultralytics Results object into structured PersonPoseDetection instances.
        Extracts bounding boxes (xyxy), confidence, tracker ID (if available), and 17 pose keypoints.
        """
        detections: List[PersonPoseDetection] = []

        if res.boxes is None or len(res.boxes) == 0:
            return detections

        boxes = res.boxes
        has_keypoints = (
            hasattr(res, "keypoints")
            and res.keypoints is not None
            and hasattr(res.keypoints, "data")
            and res.keypoints.data is not None
        )

        num_boxes = len(boxes)
        for i in range(num_boxes):
            # Extract box coordinates
            box_tensor = boxes.xyxy[i].cpu().numpy()
            x1, y1, x2, y2 = float(box_tensor[0]), float(box_tensor[1]), float(box_tensor[2]), float(box_tensor[3])
            conf = float(boxes.conf[i].cpu().numpy())

            track_id: Optional[int] = None
            if hasattr(boxes, "id") and boxes.id is not None and i < len(boxes.id):
                try:
                    val = boxes.id[i]
                    if val is not None:
                        track_id = int(val.cpu().numpy())
                except Exception:
                    track_id = None

            # Parse keypoints for this detection
            kps_list: List[PoseKeypoint] = []
            if has_keypoints and i < len(res.keypoints.data):
                kp_tensor = res.keypoints.data[i].cpu().numpy()  # Shape: (17, 2 or 3)
                for kp_idx in range(len(kp_tensor)):
                    kx = float(kp_tensor[kp_idx][0])
                    ky = float(kp_tensor[kp_idx][1])
                    kconf = float(kp_tensor[kp_idx][2]) if kp_tensor.shape[1] >= 3 else 1.0

                    kp_name = (
                        COCO_KEYPOINT_NAMES[kp_idx]
                        if kp_idx < len(COCO_KEYPOINT_NAMES)
                        else f"point_{kp_idx}"
                    )
                    is_vis = (kconf >= self.min_keypoint_conf) and (kx > 0 or ky > 0)

                    kps_list.append(
                        PoseKeypoint(
                            index=kp_idx,
                            name=kp_name,
                            x=kx,
                            y=ky,
                            confidence=kconf,
                            is_visible=is_vis,
                        )
                    )

            detections.append(
                PersonPoseDetection(
                    detection_id=i,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=conf,
                    keypoints=kps_list,
                    track_id=track_id,
                )
            )

        return detections

    def draw_annotations(
        self,
        frame: np.ndarray,
        detections: List[PersonPoseDetection],
        frame_index: int,
        timestamp_seconds: Optional[float],
        hand_raise_states: Optional[Dict[int, bool]] = None,
        behavior_observations: Optional[List[Any]] = None,
        phone_detections: Optional[List[PhoneDetection]] = None,
    ) -> np.ndarray:
        """
        Draw individual bounding box/grid, person labels, tracker IDs,
        observable behaviors, reliability states, phone boxes, and skeleton keypoints on the image frame.
        """
        canvas = frame.copy()

        # 0. Draw separate bounding boxes around every detected phone
        if phone_detections:
            for phone in phone_detections:
                px1, py1, px2, py2 = int(phone.x1), int(phone.y1), int(phone.x2), int(phone.y2)
                phone_color = (255, 0, 255)  # Magenta
                cv2.rectangle(canvas, (px1, py1), (px2, py2), phone_color, 2)
                p_label = f"Cell Phone ({phone.confidence:.2f})"
                (ptw, pth), _ = cv2.getTextSize(p_label, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
                cv2.rectangle(canvas, (px1, max(0, py1 - pth - 6)), (px1 + ptw + 4, py1), (20, 20, 20), -1)
                cv2.rectangle(canvas, (px1, max(0, py1 - pth - 6)), (px1 + ptw + 4, py1), phone_color, 1)
                cv2.putText(
                    canvas,
                    p_label,
                    (px1 + 2, max(pth + 2, py1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        # Map behavioral observations by detection_id if provided
        behavior_map: Dict[int, Any] = {}
        if behavior_observations:
            for obs in behavior_observations:
                if hasattr(obs, "detection_id"):
                    behavior_map[obs.detection_id] = obs

        # 1. Draw each person detection
        for det in detections:
            ix1, iy1, ix2, iy2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)

            obs = behavior_map.get(det.detection_id)
            if obs is not None:
                box_color = getattr(obs, "box_color_bgr", (40, 200, 40))
                label = getattr(obs, "overlay_label", "")
                if not label:
                    label = f"ID {det.track_id or det.detection_id:02d} | ({det.confidence:.2f})"
            else:
                is_raised = bool(hand_raise_states and hand_raise_states.get(det.detection_id, False))
                box_color = (0, 180, 255) if is_raised else (40, 200, 40)
                track_prefix = f"Track #{det.track_id} " if det.track_id is not None else ""
                label = f"Person {track_prefix}({det.confidence:.2f})"
                if is_raised:
                    label += " [Hand Raised]"

            # Draw bounding box rectangle
            cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), box_color, 2)

            # Draw high-visibility corner grid brackets around the bounding box
            corner_len = max(6, min(18, (ix2 - ix1) // 4, (iy2 - iy1) // 4))
            # top-left
            cv2.line(canvas, (ix1, iy1), (ix1 + corner_len, iy1), box_color, 3)
            cv2.line(canvas, (ix1, iy1), (ix1, iy1 + corner_len), box_color, 3)
            # top-right
            cv2.line(canvas, (ix2, iy1), (ix2 - corner_len, iy1), box_color, 3)
            cv2.line(canvas, (ix2, iy1), (ix2, iy1 + corner_len), box_color, 3)
            # bottom-left
            cv2.line(canvas, (ix1, iy2), (ix1 + corner_len, iy2), box_color, 3)
            cv2.line(canvas, (ix1, iy2), (ix1, iy2 - corner_len), box_color, 3)
            # bottom-right
            cv2.line(canvas, (ix2, iy2), (ix2 - corner_len, iy2), box_color, 3)
            cv2.line(canvas, (ix2, iy2), (ix2, iy2 - corner_len), box_color, 3)

            # Draw label banner above the bounding box
            font_scale = 0.42
            thickness = 1
            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

            badge_y1 = max(0, iy1 - text_h - 8)
            badge_y2 = iy1
            badge_x1 = ix1
            badge_x2 = min(canvas.shape[1] - 1, ix1 + text_w + 8)

            # High-contrast label background badge (dark slate with border matching box_color)
            cv2.rectangle(canvas, (badge_x1, badge_y1), (badge_x2, badge_y2), (15, 23, 42), -1)
            cv2.rectangle(canvas, (badge_x1, badge_y1), (badge_x2, badge_y2), box_color, 1)

            # Badge text
            cv2.putText(
                canvas,
                label,
                (badge_x1 + 4, badge_y2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (241, 245, 249),
                thickness,
                cv2.LINE_AA,
            )

            # Draw skeleton lines
            kp_dict: Dict[int, PoseKeypoint] = {kp.index: kp for kp in det.keypoints}
            for p1_idx, p2_idx in COCO_SKELETON_EDGES:
                if p1_idx in kp_dict and p2_idx in kp_dict:
                    kp1 = kp_dict[p1_idx]
                    kp2 = kp_dict[p2_idx]
                    if kp1.is_visible and kp2.is_visible:
                        cv2.line(
                            canvas,
                            (int(kp1.x), int(kp1.y)),
                            (int(kp2.x), int(kp2.y)),
                            (255, 140, 0),
                            2,
                            cv2.LINE_AA,
                        )

            # Draw keypoint circles
            for kp in det.keypoints:
                if kp.is_visible:
                    cv2.circle(
                        canvas,
                        (int(kp.x), int(kp.y)),
                        radius=3,
                        color=(0, 230, 255),
                        thickness=-1,
                        lineType=cv2.LINE_AA,
                    )

        # 2. Draw standard metadata header banner on frame
        canvas = self._draw_header_badge(canvas, frame_index, timestamp_seconds, len(detections))
        return canvas

    def _draw_header_badge(
        self,
        canvas: np.ndarray,
        frame_index: int,
        timestamp_seconds: Optional[float],
        person_count: int,
    ) -> np.ndarray:
        """Render standard status banner on top-left of annotated frame."""
        time_text = f"{timestamp_seconds:.2f}s" if timestamp_seconds is not None else "Unavailable"
        header_text = f"Frame: {frame_index} | Time: {time_text} | Detected Persons: {person_count}"

        (tw, th), _ = cv2.getTextSize(header_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        # Background box
        cv2.rectangle(canvas, (10, 10), (20 + tw, 22 + th), (15, 23, 42), -1)
        # Border
        cv2.rectangle(canvas, (10, 10), (20 + tw, 22 + th), (51, 65, 85), 1)
        # Text
        cv2.putText(
            canvas,
            header_text,
            (15, 14 + th),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (241, 245, 249),
            1,
            cv2.LINE_AA,
        )
        return canvas

    def release(self) -> None:
        """Release detector resources and PyTorch caches."""
        self._model = None
        self._is_loaded = False
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


# Compatibility placeholder for BaseDetector from earlier phases
ClassroomDetector = YOLOPoseDetector


class YOLOObjectDetector:
    """
    Real pretrained YOLO object detector used for detecting cell phones.
    Dynamically verifies supported classes against model.names.
    """
    def __init__(
        self,
        model_name: str = DEFAULT_OBJECT_MODEL,
        conf_threshold: float = DEFAULT_PHONE_CONF_THRESHOLD,
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.device = device
        self._model = None
        self._is_loaded = False
        self._load_error: Optional[str] = None
        self._phone_class_ids: List[int] = []

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    @property
    def phone_class_ids(self) -> List[int]:
        return self._phone_class_ids

    def load_model(self) -> bool:
        try:
            from ultralytics import YOLO
            self._model = YOLO(self.model_name)
            self._is_loaded = True
            self._load_error = None
            # Dynamically verify supported classes
            self._phone_class_ids = [
                int(k) for k, v in self._model.names.items()
                if "cell phone" in v.lower() or "phone" in v.lower()
            ]
            return True
        except Exception as exc:
            self._is_loaded = False
            self._model = None
            self._load_error = f"Failed to load object model '{self.model_name}': {str(exc)}"
            return False

    def detect_phones(self, frame: np.ndarray) -> List[PhoneDetection]:
        if frame is None or frame.size == 0:
            return []
        if not self._is_loaded or self._model is None:
            if not self.load_model():
                return []
        try:
            classes_to_detect = self._phone_class_ids if self._phone_class_ids else [67]
            results = self._model.predict(
                source=frame,
                classes=classes_to_detect,
                conf=self.conf_threshold,
                device=self.device,
                verbose=False,
            )
            phones: List[PhoneDetection] = []
            if results and len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                for i in range(len(boxes)):
                    b = boxes.xyxy[i].cpu().numpy()
                    conf = float(boxes.conf[i].cpu().numpy())
                    cls_id = int(boxes.cls[i].cpu().numpy())
                    cls_name = self._model.names.get(cls_id, "cell phone")
                    phones.append(
                        PhoneDetection(
                            detection_id=i,
                            x1=float(b[0]),
                            y1=float(b[1]),
                            x2=float(b[2]),
                            y2=float(b[3]),
                            confidence=conf,
                            class_name=cls_name,
                        )
                    )
            return phones
        except Exception:
            return []

    def release(self) -> None:
        self._model = None
        self._is_loaded = False

