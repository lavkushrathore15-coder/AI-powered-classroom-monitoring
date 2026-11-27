"""
core/analytics.py
Classroom participation observation and temporal analytics module.

Adheres strictly to Phase 5 requirements:
- Measures observable visual participation cues without claiming to read minds or infer comprehension.
- Evaluates raised-hand observations using actual shoulder, elbow, and wrist landmarks.
- Requires verified landmark quality (confidence threshold and valid coordinates).
- Avoids interpreting missing wrists as lowered hands; marks them strictly as unavailable.
- Calculates participation-cue rates only when the denominator is valid (never replaces unavailable with 0.0).
- Aggregates results by temporal intervals with active reliability warnings alongside measurements.
- Handles persistent tracking IDs as temporal trajectory tokens, never as unique student identities.
- Does not interpret facing forward as proof of attention.
"""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from core.config import (
    DEFAULT_HAND_RAISE_CONF_THRESHOLD,
    DEFAULT_HEAD_DOWN_RATIO,
    DEFAULT_HEAD_TURN_RATIO,
    DEFAULT_MIN_FACE_SIZE_PX,
    DEFAULT_PHONE_PROXIMITY_RATIO,
    DEFAULT_TEMPORAL_SMOOTHING_FRAMES,
    DEFAULT_TEMPORAL_WINDOW_SECONDS,
    DEFAULT_VERTICAL_MARGIN_RATIO,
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
from core.detector import FrameDetectionResult, PersonPoseDetection, PhoneDetection, PoseKeypoint
from core.reliability import EvidenceQualityStatus, FrameObservationReliability, VideoReliabilityReport


# -----------------------------------------------------------------------------
# Enums, Color Maps, and Observation Data Structures
# -----------------------------------------------------------------------------
class ArmObservationState(str, Enum):
    """Observable state of an individual arm."""
    RAISED = "Raised"
    LOWERED = "Lowered"
    UNAVAILABLE = "Unavailable"


class HandRaiseStatus(str, Enum):
    """Observable raised-hand status for an individual person detection."""
    HAND_RAISED = "Hand Raised"
    NO_HAND_RAISED = "No Hand Raised"
    UNAVAILABLE = "Observation Unavailable"


# Accessible, distinct BGR colors for OpenCV rendering
BEHAVIOR_COLOR_MAP: Dict[str, Tuple[int, int, int]] = {
    OBS_CAT_HAND_RAISE: (0, 180, 255),       # Amber / Gold
    OBS_CAT_PHONE_USE: (255, 0, 255),        # Bright Magenta
    OBS_CAT_PHONE_NEAR: (0, 140, 255),       # Coral / Orange
    OBS_CAT_PHONE_UNCERTAIN: (0, 165, 255),  # Orange-Yellow
    OBS_CAT_HEAD_DOWN: (200, 180, 0),        # Teal / Cyan
    OBS_CAT_TURNED_AWAY: (220, 120, 40),     # Slate Blue
    OBS_CAT_FACING_FORWARD: (50, 180, 50),   # Emerald Green
    OBS_CAT_UNKNOWN: (128, 128, 128),        # Slate Gray
}


@dataclass
class ArmKeypoints:
    """Detailed observation of a single arm (left or right)."""
    side: str                                      # 'left' or 'right'
    wrist: Optional[PoseKeypoint]
    elbow: Optional[PoseKeypoint]
    shoulder: Optional[PoseKeypoint]
    is_valid: bool                                 # Both wrist and shoulder meet quality requirements
    state: ArmObservationState                     # RAISED, LOWERED, or UNAVAILABLE
    reason: str                                    # Diagnostic explanation


@dataclass
class PersonParticipationObservation:
    """
    Observable participation cue for a single person detection in a single frame.
    IMPORTANT: This represents an observable visual cue (a raised hand),
    NOT confirmed verbal participation, agreement, or student attentiveness.
    """
    detection_id: int
    track_id: Optional[int]
    left_arm: ArmKeypoints
    right_arm: ArmKeypoints
    status: HandRaiseStatus
    is_hand_raised: Optional[bool]                 # True = raised, False = lowered, None = unavailable
    diagnostic_reason: str
    wrist_shoulder_diff_norm: Optional[float] = None  # Normalized vertical distance (shoulder.y - wrist.y) / height


@dataclass
class PersonBehaviorObservation:
    """
    Live per-person observable status combining track ID, postural cues,
    head orientation, evidence quality, phone association, and reliability state.
    Adheres strictly to empirical observations: no inferred thoughts or attention.
    """
    detection_id: int
    track_id: Optional[int]
    confidence: float
    visible_landmarks_count: int
    total_landmarks_count: int = 17
    is_hand_raised: Optional[bool] = None          # True = raised, False = lowered, None = unavailable
    arm_status_desc: str = "Unavailable"
    head_orientation: str = "UNKNOWN"              # "HEAD FACING FORWARD", "HEAD TURNED AWAY", "HEAD DOWN", "UNKNOWN"
    head_orientation_reason: str = ""
    approx_eye_gaze: str = "Unavailable"           # Approximate estimate; not definitive eye tracking
    associated_phone: Optional[PhoneDetection] = None
    phone_association_status: str = "None"         # "POSSIBLE PHONE USE", "PHONE DETECTED NEAR PERSON", "PHONE DETECTED — PERSON ASSOCIATION UNCERTAIN", "None"
    phone_distance_norm: Optional[float] = None
    observable_category: str = OBS_CAT_UNKNOWN     # Standardized category
    model_confidence: float = 0.0                  # Explicitly model confidence, NOT probability of attention
    reliability_indicator: str = "SUFFICIENT EVIDENCE" # "SUFFICIENT EVIDENCE", "LIMITED EVIDENCE", "INSUFFICIENT VISUAL EVIDENCE"
    reliability_reason: str = ""
    overlay_label: str = ""                        # e.g. "ID 01 | HEAD FACING FORWARD | Model Conf: 0.85"
    box_color_bgr: Tuple[int, int, int] = (128, 128, 128)
    observable_behavior: str = ""                  # For backward compatibility
    evidence_indicator: str = ""                   # For backward compatibility
    reliability_state: str = ""                    # For backward compatibility


def associate_phones_to_persons(
    persons: List[PersonPoseDetection],
    phones: List[PhoneDetection],
    proximity_ratio: float = DEFAULT_PHONE_PROXIMITY_RATIO,
    min_wrist_conf: float = 0.25,
) -> Dict[int, Tuple[str, Optional[PhoneDetection], Optional[float]]]:
    """
    Associate detected phones with tracked persons using a documented spatial heuristic.
    Documented Spatial Heuristic:
    1. Check distance between phone center and person's wrist keypoints (landmarks 9 and 10).
       If D_wrist <= 0.25 * bbox_height -> 'POSSIBLE PHONE USE' (phone in or immediately near hand).
    2. Check distance between phone center and person's bounding box (desk/lap zone).
       If D_bbox <= proximity_ratio * bbox_height -> 'PHONE DETECTED NEAR PERSON'.
    3. Ambiguity check: If 2 or more persons are within candidate proximity and difference in
       effective distance is < 0.10 * bbox_height -> 'PHONE DETECTED — PERSON ASSOCIATION UNCERTAIN'.
    4. Negative rule: Never infer phone use merely because someone is looking down.
    Returns:
        Dict[detection_id, (association_status, associated_phone, norm_distance)]
    """
    if not persons:
        return {}

    associations: Dict[int, Tuple[str, Optional[PhoneDetection], Optional[float]]] = {
        p.detection_id: ("None", None, None) for p in persons
    }

    if not phones:
        return associations

    for phone in phones:
        candidates = []
        for person in persons:
            h = max(1.0, person.y2 - person.y1)

            # Distance to person bbox (0 if phone center inside bbox)
            dx = max(0.0, person.x1 - phone.center_x, phone.center_x - person.x2)
            dy = max(0.0, person.y1 - phone.center_y, phone.center_y - person.y2)
            dist_bbox_norm = math.sqrt(dx * dx + dy * dy) / h

            # Distance to wrists (if visible)
            l_wrist = person.get_keypoint(9)
            r_wrist = person.get_keypoint(10)
            valid_wrists = [
                w for w in (l_wrist, r_wrist)
                if w is not None and w.is_visible and w.confidence >= min_wrist_conf
            ]
            wrist_dists = [
                math.sqrt((phone.center_x - w.x) ** 2 + (phone.center_y - w.y) ** 2) / h
                for w in valid_wrists
            ]
            min_wrist_norm = min(wrist_dists) if wrist_dists else None

            # Hand proximity flag: phone is within 0.25 bbox height of visible wrist
            is_hand_proximity = min_wrist_norm is not None and min_wrist_norm <= 0.25

            # Candidate qualification
            is_candidate = (
                is_hand_proximity
                or (min_wrist_norm is not None and min_wrist_norm <= 0.35)
                or (dist_bbox_norm <= proximity_ratio)
            )

            if is_candidate:
                eff_dist = min_wrist_norm if min_wrist_norm is not None else dist_bbox_norm
                candidates.append((person, eff_dist, is_hand_proximity, dist_bbox_norm))

        if not candidates:
            continue

        # Sort candidates by effective distance (closest first)
        candidates.sort(key=lambda c: c[1])

        if len(candidates) == 1:
            p, eff_dist, is_hand_prox, bbox_dist = candidates[0]
            status = OBS_CAT_PHONE_USE if is_hand_prox else OBS_CAT_PHONE_NEAR
            curr_status, _, _ = associations[p.detection_id]
            if curr_status != OBS_CAT_PHONE_USE:
                associations[p.detection_id] = (status, phone, eff_dist)
        else:
            p1, d1, hand1, _ = candidates[0]
            p2, d2, hand2, _ = candidates[1]

            # Ambiguous check: if top two candidates are within 0.10 distance of each other
            if abs(d2 - d1) < 0.10:
                for cand_p, cand_d, _, _ in candidates[:2]:
                    curr_status, _, _ = associations[cand_p.detection_id]
                    if curr_status != OBS_CAT_PHONE_USE:
                        associations[cand_p.detection_id] = (
                            OBS_CAT_PHONE_UNCERTAIN,
                            phone,
                            cand_d,
                        )
            else:
                status = OBS_CAT_PHONE_USE if hand1 else OBS_CAT_PHONE_NEAR
                curr_status, _, _ = associations[p1.detection_id]
                if curr_status != OBS_CAT_PHONE_USE:
                    associations[p1.detection_id] = (status, phone, d1)

    return associations


class TemporalBehaviorSmoother:
    """
    Applies sliding-window temporal smoothing across consecutive frames for each tracked person.
    Reduces transient label flickering while requiring consecutive evidence before confirming transitions.
    Invalidates state when a track is lost or continuity is broken.
    Never converts missing observations into negative observations.
    """
    def __init__(
        self,
        window_size: int = DEFAULT_TEMPORAL_SMOOTHING_FRAMES,
        max_missing_frames: int = 5,
    ):
        self.window_size = max(1, window_size)
        self.max_missing_frames = max_missing_frames
        self._history: Dict[int, deque] = {}
        self._last_frame_seen: Dict[int, int] = {}
        self._confirmed_category: Dict[int, str] = {}

    def reset(self) -> None:
        """Clear all temporal smoothing states."""
        self._history.clear()
        self._last_frame_seen.clear()
        self._confirmed_category.clear()

    def invalidate_track(self, track_id: int) -> None:
        """Invalidate history for a specific track ID."""
        self._history.pop(track_id, None)
        self._last_frame_seen.pop(track_id, None)
        self._confirmed_category.pop(track_id, None)

    def smooth_observation(
        self,
        observation: PersonBehaviorObservation,
        frame_index: int,
    ) -> PersonBehaviorObservation:
        """Apply smoothing to a single observation based on track_id history."""
        track_id = observation.track_id
        if track_id is None:
            # Without tracking ID continuity, cannot smooth temporally across frames
            return observation

        # Check track continuity: if gap is too large, invalidate prior state
        last_frame = self._last_frame_seen.get(track_id)
        if last_frame is not None and (frame_index - last_frame > self.max_missing_frames):
            self.invalidate_track(track_id)

        self._last_frame_seen[track_id] = frame_index

        if track_id not in self._history:
            self._history[track_id] = deque(maxlen=self.window_size)

        hist = self._history[track_id]
        cur_cat = observation.observable_category
        hist.append(cur_cat)

        # Count frequencies in recent window
        counts: Dict[str, int] = {}
        for c in hist:
            counts[c] = counts.get(c, 0) + 1

        required_votes = math.ceil(len(hist) / 2.0)
        majority_cat, majority_count = max(counts.items(), key=lambda item: item[1])

        confirmed = self._confirmed_category.get(track_id)

        if majority_count >= required_votes:
            self._confirmed_category[track_id] = majority_cat
            smoothed_cat = majority_cat
        elif confirmed is not None and counts.get(confirmed, 0) > 0:
            smoothed_cat = confirmed
        else:
            smoothed_cat = cur_cat

        # If smoothed_cat differs from raw observation, update category & styling
        if smoothed_cat != cur_cat:
            observation.observable_category = smoothed_cat
            observation.observable_behavior = smoothed_cat
            observation.box_color_bgr = BEHAVIOR_COLOR_MAP.get(smoothed_cat, (128, 128, 128))
            track_num = observation.track_id if observation.track_id is not None else observation.detection_id
            observation.overlay_label = f"ID {track_num:02d} | {smoothed_cat} | Model Conf: {observation.model_confidence:.2f}"

        return observation

    def smooth_observations(
        self,
        observations: List[PersonBehaviorObservation],
        frame_index: int,
    ) -> List[PersonBehaviorObservation]:
        """Smooth a list of observations for the current frame."""
        return [self.smooth_observation(obs, frame_index) for obs in observations]


@dataclass
class FrameParticipationResult:
    """Frame-level participation observations and quality context."""
    frame_index: int
    timestamp_seconds: Optional[float]
    person_detections_count: int
    evaluable_persons_count: int                   # Persons where hand-raise observation is not UNAVAILABLE
    raised_hand_count: int                         # Persons with is_hand_raised is True
    lowered_hand_count: int                        # Persons with is_hand_raised is False
    unavailable_hand_count: int                    # Persons with is_hand_raised is None
    participation_cue_rate: Optional[float]        # raised_hand_count / evaluable_persons_count (None if 0 evaluable)
    person_observations: List[PersonParticipationObservation]
    evidence_status: Optional[str] = None          # 'Sufficient visual evidence', etc.
    reliability_warnings: List[str] = field(default_factory=list)


@dataclass
class TemporalIntervalMetric:
    """Temporal aggregation of participation and quality observations over a time window."""
    interval_index: int
    start_time: Optional[float]
    end_time: Optional[float]
    start_frame: int
    end_frame: int
    frames_count: int
    avg_people_detected: Optional[float]
    total_raised_hand_observations: int
    avg_participation_cue_rate: Optional[float]    # Averaged ONLY over frames with valid evaluable rates
    evaluable_frames_count: int
    evidence_quality_distribution: Dict[str, int] = field(default_factory=dict)
    active_warnings: List[str] = field(default_factory=list)


# -----------------------------------------------------------------------------
# Participation Analyzer
# -----------------------------------------------------------------------------
class ClassroomParticipationAnalyzer:
    """
    Evaluates observable classroom participation cues (raised-hand observations)
    and aggregates temporal metrics.
    """

    def __init__(
        self,
        min_landmark_conf: float = DEFAULT_HAND_RAISE_CONF_THRESHOLD,
        vertical_margin_ratio: float = DEFAULT_VERTICAL_MARGIN_RATIO,
        require_elbow_consistency: bool = False,
        window_seconds: float = DEFAULT_TEMPORAL_WINDOW_SECONDS,
        head_down_ratio: float = DEFAULT_HEAD_DOWN_RATIO,
        head_turn_ratio: float = DEFAULT_HEAD_TURN_RATIO,
        min_face_size_px: int = DEFAULT_MIN_FACE_SIZE_PX,
        phone_proximity_ratio: float = DEFAULT_PHONE_PROXIMITY_RATIO,
    ):
        self.min_landmark_conf = float(min_landmark_conf)
        self.vertical_margin_ratio = float(vertical_margin_ratio)
        self.require_elbow_consistency = bool(require_elbow_consistency)
        self.window_seconds = float(window_seconds)
        self.head_down_ratio = float(head_down_ratio)
        self.head_turn_ratio = float(head_turn_ratio)
        self.min_face_size_px = int(min_face_size_px)
        self.phone_proximity_ratio = float(phone_proximity_ratio)

    def evaluate_arm(
        self,
        side: str,
        wrist: Optional[PoseKeypoint],
        elbow: Optional[PoseKeypoint],
        shoulder: Optional[PoseKeypoint],
        bbox_height: float,
    ) -> ArmKeypoints:
        """
        Evaluate geometric raised-hand criteria for a single arm.

        Geometric Rule (Image Coordinates, origin top-left, y pointing down):
        - A wrist is vertically higher than the shoulder if:
            y_wrist < y_shoulder - delta_y
          where delta_y = vertical_margin_ratio * bbox_height.
        - Landmark Quality Requirements:
            Both wrist and shoulder must exist with confidence >= min_landmark_conf.
        - Missing Wrist Guardrail:
            If wrist is missing or low-confidence, state is UNAVAILABLE.
            A missing wrist is NEVER interpreted as a lowered hand.
        """
        # 1. Quality validation of required landmarks
        wrist_valid = (
            wrist is not None
            and wrist.is_visible
            and wrist.confidence >= self.min_landmark_conf
            and (wrist.x > 0 or wrist.y > 0)
        )
        shoulder_valid = (
            shoulder is not None
            and shoulder.is_visible
            and shoulder.confidence >= self.min_landmark_conf
            and (shoulder.x > 0 or shoulder.y > 0)
        )

        if not wrist_valid or not shoulder_valid:
            reasons = []
            if not wrist_valid:
                reasons.append(f"wrist landmark missing or low confidence (<{self.min_landmark_conf:.2f})")
            if not shoulder_valid:
                reasons.append(f"shoulder landmark missing or low confidence (<{self.min_landmark_conf:.2f})")
            return ArmKeypoints(
                side=side,
                wrist=wrist,
                elbow=elbow,
                shoulder=shoulder,
                is_valid=False,
                state=ArmObservationState.UNAVAILABLE,
                reason=f"{side.capitalize()} arm observation unavailable: {', '.join(reasons)}.",
            )

        # 2. Geometric evaluation
        # In image coordinates, smaller y means higher in the vertical plane.
        margin_px = self.vertical_margin_ratio * max(1.0, bbox_height)
        is_above_shoulder = wrist.y < (shoulder.y - margin_px)

        # Optional elbow consistency check: if elbow is valid and required, wrist should also be <= elbow.y + margin
        elbow_valid = (
            elbow is not None
            and elbow.is_visible
            and elbow.confidence >= self.min_landmark_conf
            and (elbow.x > 0 or elbow.y > 0)
        )
        if self.require_elbow_consistency and elbow_valid:
            elbow_consistent = wrist.y <= (elbow.y + 0.10 * max(1.0, bbox_height))
            is_above_shoulder = is_above_shoulder and elbow_consistent

        if is_above_shoulder:
            diff_px = shoulder.y - wrist.y
            return ArmKeypoints(
                side=side,
                wrist=wrist,
                elbow=elbow,
                shoulder=shoulder,
                is_valid=True,
                state=ArmObservationState.RAISED,
                reason=f"{side.capitalize()} wrist is vertically higher than shoulder by {diff_px:.1f}px.",
            )
        else:
            diff_px = wrist.y - shoulder.y
            return ArmKeypoints(
                side=side,
                wrist=wrist,
                elbow=elbow,
                shoulder=shoulder,
                is_valid=True,
                state=ArmObservationState.LOWERED,
                reason=f"{side.capitalize()} wrist is at or below shoulder level (below by {diff_px:.1f}px).",
            )

    def evaluate_person(self, detection: PersonPoseDetection) -> PersonParticipationObservation:
        """
        Evaluate raised-hand observation for a detected person by combining both arms.
        """
        bbox_h = max(1.0, detection.y2 - detection.y1)

        # Left arm: shoulder 5, elbow 7, wrist 9
        l_shoulder = detection.get_keypoint(5)
        l_elbow = detection.get_keypoint(7)
        l_wrist = detection.get_keypoint(9)
        left_arm = self.evaluate_arm("left", l_wrist, l_elbow, l_shoulder, bbox_h)

        # Right arm: shoulder 6, elbow 8, wrist 10
        r_shoulder = detection.get_keypoint(6)
        r_elbow = detection.get_keypoint(8)
        r_wrist = detection.get_keypoint(10)
        right_arm = self.evaluate_arm("right", r_wrist, r_elbow, r_shoulder, bbox_h)

        # Person-level aggregation:
        # 1. If at least one arm is RAISED -> HAND_RAISED (True)
        # 2. If neither arm is RAISED, and at least one arm is validly LOWERED -> NO_HAND_RAISED (False)
        # 3. If both arms are UNAVAILABLE -> UNAVAILABLE (None)
        if left_arm.state == ArmObservationState.RAISED or right_arm.state == ArmObservationState.RAISED:
            raised_side = "left" if left_arm.state == ArmObservationState.RAISED else "right"
            if left_arm.state == ArmObservationState.RAISED and right_arm.state == ArmObservationState.RAISED:
                raised_side = "both"
            status = HandRaiseStatus.HAND_RAISED
            is_raised = True
            reason = f"Raised hand observed on {raised_side} arm."
        elif left_arm.state == ArmObservationState.LOWERED or right_arm.state == ArmObservationState.LOWERED:
            status = HandRaiseStatus.NO_HAND_RAISED
            is_raised = False
            reason = "No raised hand observed; observed arm landmarks are in lowered position."
        else:
            status = HandRaiseStatus.UNAVAILABLE
            is_raised = None
            reason = "Hand-raise observation unavailable: keypoints for both arms missing or below quality threshold."

        # Compute normalized vertical diff for highest wrist
        norm_diff: Optional[float] = None
        valid_diffs = []
        if left_arm.is_valid and left_arm.wrist and left_arm.shoulder:
            valid_diffs.append((left_arm.shoulder.y - left_arm.wrist.y) / bbox_h)
        if right_arm.is_valid and right_arm.wrist and right_arm.shoulder:
            valid_diffs.append((right_arm.shoulder.y - right_arm.wrist.y) / bbox_h)
        if valid_diffs:
            norm_diff = float(max(valid_diffs))

        return PersonParticipationObservation(
            detection_id=detection.detection_id,
            track_id=detection.track_id,
            left_arm=left_arm,
            right_arm=right_arm,
            status=status,
            is_hand_raised=is_raised,
            diagnostic_reason=reason,
            wrist_shoulder_diff_norm=norm_diff,
        )

    def evaluate_head_orientation(
        self,
        detection: PersonPoseDetection,
        min_conf: Optional[float] = None,
        head_down_ratio: Optional[float] = None,
        head_turn_ratio: Optional[float] = None,
        min_face_size_px: Optional[int] = None,
    ) -> Tuple[str, str, str]:
        """
        Estimate head orientation from valid pose facial landmarks (nose, eyes, ears, shoulders).
        Returns:
            (head_orientation, diagnostic_reason, approx_eye_gaze)
            
        Categories:
            - 'HEAD FACING FORWARD'
            - 'HEAD TURNED AWAY'
            - 'HEAD DOWN'
            - 'UNKNOWN'
            
        Eye-Gaze:
            Exposed as a separate approximate estimate and marked unavailable when face landmarks are unreliable:
            - 'Approx. Forward (aligned with head; not direct eye tracking)'
            - 'Approx. Downwards (desk/lap direction)'
            - 'Approx. Sideways'
            - 'Unavailable (insufficient facial landmarks / occluded)'
        """
        conf_thresh = min_conf if min_conf is not None else self.min_landmark_conf
        down_ratio = head_down_ratio if head_down_ratio is not None else self.head_down_ratio
        turn_ratio = head_turn_ratio if head_turn_ratio is not None else self.head_turn_ratio
        min_face_px = min_face_size_px if min_face_size_px is not None else self.min_face_size_px

        nose = detection.get_keypoint(0)
        l_eye = detection.get_keypoint(1)
        r_eye = detection.get_keypoint(2)
        l_ear = detection.get_keypoint(3)
        r_ear = detection.get_keypoint(4)
        l_sh = detection.get_keypoint(5)
        r_sh = detection.get_keypoint(6)

        nose_vis = nose is not None and nose.is_visible and nose.confidence >= conf_thresh
        l_eye_vis = l_eye is not None and l_eye.is_visible and l_eye.confidence >= conf_thresh
        r_eye_vis = r_eye is not None and r_eye.is_visible and r_eye.confidence >= conf_thresh
        l_ear_vis = l_ear is not None and l_ear.is_visible and l_ear.confidence >= conf_thresh
        r_ear_vis = r_ear is not None and r_ear.is_visible and r_ear.confidence >= conf_thresh
        l_sh_vis = l_sh is not None and l_sh.is_visible and l_sh.confidence >= conf_thresh
        r_sh_vis = r_sh is not None and r_sh.is_visible and r_sh.confidence >= conf_thresh

        # Check: Neither eye nor nose visible
        if not nose_vis and not l_eye_vis and not r_eye_vis:
            if l_ear_vis and r_ear_vis:
                return (
                    "FACE NOT VISIBLE",
                    "Facing away from camera (back of head visible)",
                    "Unavailable (face directed away from camera)",
                )
            return (
                "UNKNOWN",
                "Face landmarks occluded or missing",
                "Unavailable",
            )

        face_kps = [
            kp for kp in (nose, l_eye, r_eye, l_ear, r_ear)
            if kp is not None and kp.is_visible and kp.confidence >= conf_thresh
        ]

        # Check: insufficient facial landmarks visible (< 2)
        if len(face_kps) < 2:
            return (
                "UNKNOWN",
                f"Insufficient facial landmarks visible ({len(face_kps)}/5)",
                "Unavailable (face landmarks unreliable/insufficient)",
            )

        # Check face scale: if face bounding box is too small, resolution is insufficient to estimate orientation
        face_xs = [kp.x for kp in face_kps]
        face_ys = [kp.y for kp in face_kps]
        face_w = max(face_xs) - min(face_xs)
        face_h = max(face_ys) - min(face_ys)
        face_size = max(face_w, face_h)

        if face_size < min_face_px:
            return (
                "UNKNOWN",
                f"Face too small or distant ({face_size:.1f}px < {min_face_px}px)",
                "Unavailable (face too small / low resolution)",
            )

        bbox_h = max(1.0, detection.y2 - detection.y1)

        # 1. Evaluate HEAD DOWN
        # Geometric check: When head is tilted down towards desk/lap:
        # Vertical clearance between mid-shoulders and nose is significantly compressed
        mid_sh_y = None
        if l_sh_vis and r_sh_vis:
            mid_sh_y = (l_sh.y + r_sh.y) / 2.0
        elif l_sh_vis:
            mid_sh_y = l_sh.y
        elif r_sh_vis:
            mid_sh_y = r_sh.y

        if nose_vis and mid_sh_y is not None:
            clearance_ratio = (mid_sh_y - nose.y) / bbox_h
            if clearance_ratio < down_ratio:
                return (
                    "HEAD DOWN",
                    f"Head tilted downwards (clearance {clearance_ratio:.2f} < {down_ratio:.2f})",
                    "Approx. Downwards (desk/lap direction)",
                )

        # Also check nose vs ears: in an upright forward face, ears are near eye level
        # When pitching down, ears appear higher relative to nose
        if nose_vis and (l_ear_vis and r_ear_vis):
            mid_ears_y = (l_ear.y + r_ear.y) / 2.0
            if (nose.y - mid_ears_y) / bbox_h > 0.14:
                return (
                    "HEAD DOWN",
                    f"Head pitched downwards relative to ears (ratio {((nose.y - mid_ears_y)/bbox_h):.2f})",
                    "Approx. Downwards (desk/lap direction)",
                )

        # 2. Evaluate HEAD TURNED AWAY
        # A) Both eyes and nose visible: check horizontal alignment / asymmetry
        if nose_vis and l_eye_vis and r_eye_vis:
            mid_eyes_x = (l_eye.x + r_eye.x) / 2.0
            eye_dist = abs(r_eye.x - l_eye.x)
            if eye_dist > 3.0:
                offset_ratio = abs(nose.x - mid_eyes_x) / eye_dist
                if offset_ratio > turn_ratio:
                    return (
                        "HEAD TURNED AWAY",
                        f"Horizontal yaw asymmetry (offset ratio {offset_ratio:.2f} > {turn_ratio:.2f})",
                        "Approx. Sideways",
                    )
                else:
                    return (
                        "HEAD FACING FORWARD",
                        "Facial landmarks symmetric and upright",
                        "Approx. Forward (aligned with head; not direct eye tracking)",
                    )
            return (
                "HEAD FACING FORWARD",
                "Facial landmarks upright",
                "Approx. Forward (aligned with head; not direct eye tracking)",
            )

        # B) One eye and nose visible, or one eye and one ear (profile view)
        if (l_eye_vis and not r_eye_vis) or (r_eye_vis and not l_eye_vis):
            return (
                "HEAD TURNED AWAY",
                "Unilateral facial landmarks visible (profile view)",
                "Approx. Sideways",
            )

        # C) Neither eye visible, but nose and ear visible
        if nose_vis and (l_ear_vis or r_ear_vis):
            return (
                "HEAD TURNED AWAY",
                "Partial profile view (nose and ear visible without eye symmetry)",
                "Approx. Sideways",
            )

        return (
            "UNKNOWN",
            "Insufficient geometric evidence for head orientation",
            "Unavailable",
        )

    def evaluate_person_behavior(
        self,
        detection: PersonPoseDetection,
        frame_reliability: Optional[FrameObservationReliability] = None,
        phone_status: str = "None",
        associated_phone: Optional[PhoneDetection] = None,
        phone_dist_norm: Optional[float] = None,
    ) -> PersonBehaviorObservation:
        """
        Evaluate full per-person observable status:
        - Track ID
        - Standardized observable category (supported by detector or landmark geometry)
        - Model confidence (clearly identified as model confidence, not probability of attention)
        - Reliability indicator and short reason if evidence is insufficient
        - Approximate eye gaze (separate estimate, marked unavailable when landmarks unreliable)
        - Phone association status and proximity
        """
        # 1. Evaluate hand raise
        part_obs = self.evaluate_person(detection)
        is_raised = part_obs.is_hand_raised

        if is_raised is True:
            arm_desc = "Raised"
        elif is_raised is False:
            arm_desc = "Lowered"
        else:
            arm_desc = "Wrists Occluded"

        # 2. Evaluate head orientation
        head_orient, head_reason, approx_gaze = self.evaluate_head_orientation(
            detection,
            min_conf=self.min_landmark_conf,
            head_down_ratio=self.head_down_ratio,
            head_turn_ratio=self.head_turn_ratio,
            min_face_size_px=self.min_face_size_px,
        )

        # 3. Count visible landmarks
        vis_landmarks = [kp for kp in detection.keypoints if kp.is_visible]
        num_vis = len(vis_landmarks)

        # 4. Map to standardized category and backward-compatible observable_behavior
        # Note: Never infer phone use merely because someone is looking down!
        if is_raised is True:
            category = OBS_CAT_HAND_RAISE
            observable_behavior = "HAND RAISED"
        elif phone_status == OBS_CAT_PHONE_USE:
            category = OBS_CAT_PHONE_USE
            observable_behavior = "POSSIBLE PHONE USE"
        elif phone_status == OBS_CAT_PHONE_NEAR:
            category = OBS_CAT_PHONE_NEAR
            observable_behavior = "PHONE DETECTED NEAR PERSON"
        elif phone_status == OBS_CAT_PHONE_UNCERTAIN:
            category = OBS_CAT_PHONE_UNCERTAIN
            observable_behavior = "PHONE DETECTED — PERSON ASSOCIATION UNCERTAIN"
        elif head_orient == "HEAD DOWN":
            category = OBS_CAT_HEAD_DOWN
            observable_behavior = "HEAD DOWN"
        elif head_orient == "HEAD TURNED AWAY":
            category = OBS_CAT_TURNED_AWAY
            observable_behavior = "HEAD TURNED"
        elif head_orient == "FACE NOT VISIBLE":
            category = OBS_CAT_TURNED_AWAY
            observable_behavior = "FACE NOT VISIBLE"
        elif head_orient == "UNKNOWN":
            category = OBS_CAT_UNKNOWN
            observable_behavior = "UNKNOWN"
        elif is_raised is None:
            category = OBS_CAT_UNKNOWN
            observable_behavior = "WRISTS OCCLUDED"
        elif head_orient in ("HEAD FACING FORWARD", "FACING FORWARD"):
            category = OBS_CAT_FACING_FORWARD
            observable_behavior = "FACING FORWARD"
        elif is_raised is False:
            category = OBS_CAT_FACING_FORWARD
            observable_behavior = "POSTURE LOWERED"
        else:
            category = OBS_CAT_UNKNOWN
            observable_behavior = "UNKNOWN"

        # 5. Reliability indicator & short diagnostic reason
        frame_has_warnings = False
        if frame_reliability is not None and getattr(frame_reliability, "warnings", []):
            frame_has_warnings = True

        if category == OBS_CAT_UNKNOWN:
            reliability_indicator = "INSUFFICIENT VISUAL EVIDENCE"
            reliability_reason = head_reason if head_reason else "Landmarks occluded or insufficient"
        elif num_vis >= 7 and detection.confidence >= 0.50 and not frame_has_warnings:
            reliability_indicator = "SUFFICIENT EVIDENCE"
            reliability_reason = "Adequate landmarks and detection confidence"
        elif num_vis >= 4:
            reliability_indicator = "LIMITED EVIDENCE"
            reliability_reason = "Partial landmark visibility or frame quality warning"
        else:
            reliability_indicator = "INSUFFICIENT VISUAL EVIDENCE"
            reliability_reason = f"Low landmark count ({num_vis}/17 visible)"

        # 6. Format Overlay Label (incorporates ID, category/behavior, and model confidence)
        track_num = detection.track_id if detection.track_id is not None else detection.detection_id
        id_label = f"ID {track_num:02d}"
        model_conf_label = f"Model Conf: {detection.confidence:.2f}"

        if observable_behavior == "FACE NOT VISIBLE":
            overlay_label = f"{id_label} | UNKNOWN | FACE NOT VISIBLE | {model_conf_label}"
        elif observable_behavior == "WRISTS OCCLUDED":
            overlay_label = f"{id_label} | UNKNOWN | WRISTS NOT VISIBLE | {model_conf_label}"
        elif observable_behavior == "HAND RAISED":
            overlay_label = f"{id_label} | HAND RAISED | {model_conf_label}"
        elif observable_behavior == "HEAD TURNED":
            overlay_label = f"{id_label} | HEAD TURNED | {model_conf_label}"
        elif reliability_indicator == "INSUFFICIENT VISUAL EVIDENCE":
            overlay_label = f"{id_label} | {category} | {reliability_reason} | {model_conf_label}"
        else:
            overlay_label = f"{id_label} | {category} | {model_conf_label}"

        box_color = BEHAVIOR_COLOR_MAP.get(category, (128, 128, 128))

        return PersonBehaviorObservation(
            detection_id=detection.detection_id,
            track_id=detection.track_id,
            confidence=detection.confidence,
            visible_landmarks_count=num_vis,
            total_landmarks_count=len(detection.keypoints),
            is_hand_raised=is_raised,
            arm_status_desc=arm_desc,
            head_orientation=head_orient,
            head_orientation_reason=head_reason,
            approx_eye_gaze=approx_gaze,
            associated_phone=associated_phone,
            phone_association_status=phone_status,
            phone_distance_norm=phone_dist_norm,
            observable_category=category,
            model_confidence=detection.confidence,
            reliability_indicator=reliability_indicator,
            reliability_reason=reliability_reason,
            overlay_label=overlay_label,
            box_color_bgr=box_color,
            observable_behavior=observable_behavior,
            evidence_indicator=model_conf_label,
            reliability_state=reliability_indicator,
        )

    def evaluate_frame(
        self,
        detection_result: FrameDetectionResult,
        frame_reliability: Optional[FrameObservationReliability] = None,
    ) -> FrameParticipationResult:
        """
        Evaluate all person detections in a single frame, reporting counts,
        participation-cue rate, and associated observation reliability context.
        """
        frame_idx = detection_result.frame_index
        timestamp = detection_result.timestamp_seconds

        person_observations = [
            self.evaluate_person(det) for det in detection_result.person_detections
        ]

        person_count = len(person_observations)
        raised_count = sum(1 for obs in person_observations if obs.is_hand_raised is True)
        lowered_count = sum(1 for obs in person_observations if obs.is_hand_raised is False)
        unavailable_count = sum(1 for obs in person_observations if obs.is_hand_raised is None)
        evaluable_count = raised_count + lowered_count

        # Participation-cue rate: strictly defined only when evaluable persons > 0
        cue_rate: Optional[float] = None
        if evaluable_count > 0:
            cue_rate = float(raised_count / evaluable_count)

        evidence_status = None
        warnings = []
        if frame_reliability is not None:
            evidence_status = (
                frame_reliability.status.value
                if hasattr(frame_reliability.status, "value")
                else str(frame_reliability.status)
            )
            warnings = list(frame_reliability.warnings)

        return FrameParticipationResult(
            frame_index=frame_idx,
            timestamp_seconds=timestamp,
            person_detections_count=person_count,
            evaluable_persons_count=evaluable_count,
            raised_hand_count=raised_count,
            lowered_hand_count=lowered_count,
            unavailable_hand_count=unavailable_count,
            participation_cue_rate=cue_rate,
            person_observations=person_observations,
            evidence_status=evidence_status,
            reliability_warnings=warnings,
        )

    def aggregate_temporal_intervals(
        self,
        frame_results: List[FrameParticipationResult],
        sampling_interval: int = 1,
    ) -> List[TemporalIntervalMetric]:
        """
        Aggregate frame-level participation measurements into uniform temporal intervals.
        Preserves missing values without coercing unavailable rates to 0.0.
        """
        if not frame_results:
            return []

        # Determine if timestamps are available
        has_timestamps = any(f.timestamp_seconds is not None for f in frame_results)
        intervals: List[TemporalIntervalMetric] = []

        if has_timestamps:
            # Group by time window (seconds)
            valid_times = [f.timestamp_seconds for f in frame_results if f.timestamp_seconds is not None]
            min_t = min(valid_times) if valid_times else 0.0
            max_t = max(valid_times) if valid_times else 0.0

            cur_start = min_t
            interval_idx = 0
            while cur_start <= max_t or (cur_start == min_t and cur_start == max_t):
                cur_end = cur_start + self.window_seconds
                bucket = [
                    f
                    for f in frame_results
                    if f.timestamp_seconds is not None and cur_start <= f.timestamp_seconds < cur_end
                ]

                # If last window, include the upper edge exactly
                if cur_end >= max_t:
                    bucket = [
                        f
                        for f in frame_results
                        if f.timestamp_seconds is not None and cur_start <= f.timestamp_seconds <= max_t
                    ]

                if bucket:
                    intervals.append(self._summarize_bucket(bucket, interval_idx, cur_start, cur_end))
                    interval_idx += 1

                cur_start = cur_end
                if cur_start > max_t:
                    break
        else:
            # Fallback: group by frame count window (assuming nominal 30 fps window equivalent)
            frame_window = max(5, int(self.window_seconds * 30 / max(1, sampling_interval)))
            total_frames = len(frame_results)
            interval_idx = 0

            for i in range(0, total_frames, frame_window):
                bucket = frame_results[i : i + frame_window]
                if bucket:
                    intervals.append(self._summarize_bucket(bucket, interval_idx, None, None))
                    interval_idx += 1

        return intervals

    def _summarize_bucket(
        self,
        bucket: List[FrameParticipationResult],
        interval_idx: int,
        start_time: Optional[float],
        end_time: Optional[float],
    ) -> TemporalIntervalMetric:
        """Summarize a slice of FrameParticipationResult instances into one interval."""
        frames_count = len(bucket)
        start_frame = bucket[0].frame_index
        end_frame = bucket[-1].frame_index

        people_counts = [f.person_detections_count for f in bucket]
        avg_people = float(np.mean(people_counts)) if people_counts else 0.0
        total_raised = sum(f.raised_hand_count for f in bucket)

        # Average participation cue rate ONLY over frames where rate is valid (not None)
        valid_rates = [f.participation_cue_rate for f in bucket if f.participation_cue_rate is not None]
        avg_rate = float(np.mean(valid_rates)) if valid_rates else None

        # Evidence quality distribution
        quality_dist: Dict[str, int] = {}
        all_warnings: List[str] = []
        for f in bucket:
            if f.evidence_status:
                quality_dist[f.evidence_status] = quality_dist.get(f.evidence_status, 0) + 1
            for w in f.reliability_warnings:
                if w not in all_warnings:
                    all_warnings.append(w)

        return TemporalIntervalMetric(
            interval_index=interval_idx,
            start_time=start_time,
            end_time=end_time,
            start_frame=start_frame,
            end_frame=end_frame,
            frames_count=frames_count,
            avg_people_detected=round(avg_people, 1),
            total_raised_hand_observations=total_raised,
            avg_participation_cue_rate=avg_rate,
            evaluable_frames_count=len(valid_rates),
            evidence_quality_distribution=quality_dist,
            active_warnings=all_warnings,
        )

    def build_temporal_dataframe(self, frame_results: List[FrameParticipationResult]) -> pd.DataFrame:
        """
        Build complete temporal DataFrame for session analytics, Plotly charts,
        and backward-compatible exports.
        """
        rows = []
        for f in frame_results:
            is_rel = (
                f.evidence_status == EvidenceQualityStatus.SUFFICIENT.value
                if f.evidence_status is not None
                else True
            )
            rows.append({
                "frame_index": f.frame_index,
                "timestamp_seconds": f.timestamp_seconds,  # None if missing, never 0.0
                "students_detected": f.person_detections_count,  # Backward compatibility
                "people_detected": f.person_detections_count,
                "hand_raises": f.raised_hand_count,            # Backward compatibility
                "raised_hand_observations": f.raised_hand_count,
                "raised_hands_count": f.raised_hand_count,     # Direct alias
                "evaluable_persons": f.evaluable_persons_count,
                "lowered_hand_count": f.lowered_hand_count,
                "unavailable_hand_count": f.unavailable_hand_count,
                "participation_cue_rate": f.participation_cue_rate,
                "evidence_status": f.evidence_status or "Unknown",
                "is_reliable": is_rel,
                "warning_count": len(f.reliability_warnings),
                "primary_warning": f.reliability_warnings[0] if f.reliability_warnings else None,
            })
        return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Session Analytics Container
# -----------------------------------------------------------------------------
@dataclass
class SessionAnalytics:
    """
    Session-level analytics store encompassing detection counts,
    raised-hand observations, and observation reliability assessments.
    """
    session_id: str
    video_metadata: Optional[VideoMetadata] = None
    total_frames: int = 0
    processed_frames: int = 0
    sampling_interval: int = 1
    temporal_metrics: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(
            columns=[
                "frame_index",
                "timestamp_seconds",
                "students_detected",
                "people_detected",
                "hand_raises",
                "raised_hand_observations",
                "evaluable_persons",
                "participation_cue_rate",
                "evidence_status",
                "is_reliable",
                "primary_warning",
            ]
        )
    )
    frame_participation_results: List[FrameParticipationResult] = field(default_factory=list)
    temporal_intervals: List[TemporalIntervalMetric] = field(default_factory=list)
    reliability_report: Optional[VideoReliabilityReport] = None

    @property
    def has_results(self) -> bool:
        """Indicates whether real processing results are available."""
        return self.processed_frames > 0 and not self.temporal_metrics.empty

    @property
    def progress_percentage(self) -> float:
        """Returns processing progress ratio (0.0 to 100.0)."""
        if self.total_frames <= 0:
            return 0.0
        return min(100.0, (self.processed_frames / self.total_frames) * 100.0)

    def get_summary_metrics(self) -> Dict[str, Any]:
        """
        Returns structured summary metrics.
        Returns unavailable indicators if no results exist.
        """
        if not self.has_results:
            return {
                "status": "Unavailable (Pending Analysis)",
                "detected_students_avg": None,
                "detected_students_max": None,
                "total_hand_raises": None,
                "peak_hand_raises": None,
                "participation_rate": None,
                "evaluable_persons_avg": None,
                "participation_cue_rate_avg": None,
                "overall_reliability": None,
                "sampling_interval": self.sampling_interval,
                "total_processed_frames": 0,
                "unique_tracks_observed": None,
            }

        df = self.temporal_metrics
        avg_students = float(df["students_detected"].mean()) if "students_detected" in df else 0.0
        max_students = int(df["students_detected"].max()) if "students_detected" in df else 0
        total_hands = int(df["hand_raises"].sum()) if "hand_raises" in df else 0
        peak_hands = int(df["hand_raises"].max()) if "hand_raises" in df else 0

        # Evaluable persons average
        evaluable_avg = None
        if "evaluable_persons" in df and not df["evaluable_persons"].isna().all():
            evaluable_avg = round(float(df["evaluable_persons"].mean()), 1)

        # Participation cue rate average over valid rows
        cue_rate_avg = None
        if "participation_cue_rate" in df:
            valid_rates = df["participation_cue_rate"].dropna()
            if not valid_rates.empty:
                cue_rate_avg = round(float(valid_rates.mean()), 3)

        # Unique tracks
        unique_tracks = None
        if self.frame_participation_results:
            track_ids = set()
            for f in self.frame_participation_results:
                for obs in f.person_observations:
                    if obs.track_id is not None:
                        track_ids.add(obs.track_id)
            unique_tracks = len(track_ids) if track_ids else None

        reliability_score = None
        if self.reliability_report and self.reliability_report.reliability_percentage is not None:
            reliability_score = f"{self.reliability_report.reliability_percentage:.1f}%"

        # Legacy participation rate ratio for test compatibility
        part_rate_str = (
            f"{(total_hands / max_students):.2f}"
            if max_students > 0
            else "0.0"
        )

        return {
            "status": "Complete",
            "detected_students_avg": round(avg_students, 1),
            "detected_students_max": max_students,
            "total_hand_raises": total_hands,
            "peak_hand_raises": peak_hands,
            "participation_rate": part_rate_str,
            "evaluable_persons_avg": evaluable_avg,
            "participation_cue_rate_avg": cue_rate_avg,
            "overall_reliability": reliability_score,
            "sampling_interval": self.sampling_interval,
            "total_processed_frames": self.processed_frames,
            "unique_tracks_observed": unique_tracks,
        }


def create_empty_session_analytics(
    session_id: str,
    metadata: Optional[VideoMetadata] = None,
    sampling_interval: int = 1,
) -> SessionAnalytics:
    """Factory creating an empty, unpopulated session analytics container."""
    total_frames = (metadata.frame_count or 0) if metadata else 0
    return SessionAnalytics(
        session_id=session_id,
        video_metadata=metadata,
        total_frames=total_frames,
        processed_frames=0,
        sampling_interval=sampling_interval,
    )
