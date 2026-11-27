"""
core/reliability.py
Reliability-Aware Classroom Observation Analysis (Phase 4).
Evaluates visual observation evidence, detection quality, spatial occupancy heuristics,
and image quality indicators.

CRITICAL METHODOLOGICAL DEFINITIONS & LIMITATIONS:
1. Image Quality Heuristics:
   - Blur score (variance of Laplacian) and brightness (mean grayscale luminance) are
     heuristic indicators of optical sharpness and illumination; they are NOT direct
     mathematical proof of student visibility.
2. Spatial Detection Occupancy:
   - Measures "Grid cells containing detections": the fraction of spatial grid cells
     containing at least one valid person detection center.
   - DO NOT call this the percentage of the room visible.
   - An empty cell does NOT imply occlusion or absence of students.
3. Evidence Quality Status:
   - Categorizes visual input into 'Sufficient visual evidence', 'Limited visual evidence',
     or 'Analysis unavailable'.
   - This status is a deterministic rule-based heuristic and is NOT a statistically
     calibrated probability of correctness.
4. Missing Data Handling:
   - Unavailable values are preserved as missing (None / NaN), never coerced to zeros.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import pandas as pd

from core.config import (
    BLUR_THRESHOLD_VAR_LAPLACIAN,
    DEFAULT_GRID_COLS,
    DEFAULT_GRID_ROWS,
    HIGH_LIGHT_THRESHOLD_MEAN,
    LOW_LIGHT_THRESHOLD_MEAN,
    MIN_DETECTION_CONF_THRESHOLD,
    MIN_POSE_LANDMARKS_COUNT,
    OCCLUSION_PIXEL_RATIO,
)
from core.detector import FrameDetectionResult, PersonPoseDetection


class EvidenceQualityStatus(str, Enum):
    """Categorical evidence quality status based on explicit visual heuristics."""
    SUFFICIENT = "Sufficient visual evidence"
    LIMITED = "Limited visual evidence"
    UNAVAILABLE = "Analysis unavailable"


@dataclass
class SpatialOccupancyResult:
    """
    Spatial occupancy breakdown for a single video frame.
    Explicitly labeled 'Grid cells containing detections'.
    DO NOT interpret as room visibility percentage.
    """
    grid_rows: int
    grid_cols: int
    occupied_cells_count: int
    total_cells_count: int
    occupancy_ratio: Optional[float]           # Fraction: occupied / total, or None if frame invalid
    occupied_mask: Optional[np.ndarray] = None # Boolean matrix of shape (rows, cols)

    @property
    def label(self) -> str:
        return "Grid cells containing detections"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "grid_dimensions": f"{self.grid_rows}x{self.grid_cols}",
            "occupied_cells": self.occupied_cells_count,
            "total_cells": self.total_cells_count,
            "occupancy_ratio": self.occupancy_ratio,
            "label": self.label,
        }


@dataclass
class FrameObservationReliability:
    """
    Frame-level observation quality assessment combining:
    - Person detection quality
    - Pose landmark completeness
    - Image quality heuristics (blur, brightness)
    - Spatial detection occupancy
    - Evidence quality status and transparent reasons
    """
    frame_index: int
    timestamp_seconds: Optional[float]
    is_valid_frame: bool
    is_processing_failure: bool                # Distinguishes model/read error from clean 0 detections

    # Detection Quality
    person_detection_count: int
    valid_pose_count: int                      # Detections with >= min_landmarks visible
    mean_detection_confidence: Optional[float] # Mean confidence or None if no detections
    detection_confidences: List[float] = field(default_factory=list)

    # Image Quality Heuristics
    blur_score: Optional[float] = None         # Variance of Laplacian
    is_blurry: bool = False
    brightness_mean: Optional[float] = None    # Mean luminance
    is_extreme_lighting: bool = False

    # Spatial Occupancy
    spatial_occupancy: Optional[SpatialOccupancyResult] = None

    # Evidence Quality Status & Warnings
    status: EvidenceQualityStatus = EvidenceQualityStatus.UNAVAILABLE
    warnings: List[str] = field(default_factory=list)
    heuristic_score: Optional[float] = None    # Transparent 0-100 heuristic index

    @property
    def is_reliable(self) -> bool:
        """Convenience property for backward compatibility."""
        return self.status == EvidenceQualityStatus.SUFFICIENT


# Backward compatibility alias
FrameReliability = FrameObservationReliability


@dataclass
class VideoObservationReliabilityReport:
    """
    Aggregated observation reliability assessment across all sampled frames.
    Preserves true timestamps/indices and marks unavailable values as missing.
    """
    total_frames_checked: int = 0
    valid_frames_count: int = 0
    failed_frames_count: int = 0
    frames_with_detections: int = 0
    frames_with_no_detections: int = 0

    # Categorical Status Counts
    sufficient_evidence_count: int = 0
    limited_evidence_count: int = 0
    unavailable_count: int = 0

    # Image Quality Averages (Only computed across valid measurements)
    average_blur_score: Optional[float] = None
    average_brightness: Optional[float] = None
    average_detection_confidence: Optional[float] = None
    average_grid_occupancy: Optional[float] = None

    # Transparent Heuristic Score (Percentage of valid frames with sufficient evidence)
    # NOTE: This is a descriptive heuristic ratio, NOT a calibrated probability.
    reliability_percentage: Optional[float] = None

    # Warnings and Diagnostics
    warning_summary: List[str] = field(default_factory=list)
    low_quality_intervals: List[Dict[str, Any]] = field(default_factory=list)
    aggregated_occupancy_matrix: Optional[np.ndarray] = None
    temporal_dataframe: Optional[pd.DataFrame] = None

    @property
    def has_data(self) -> bool:
        return self.total_frames_checked > 0

    @property
    def overall_status(self) -> EvidenceQualityStatus:
        if self.total_frames_checked == 0 or self.valid_frames_count == 0:
            return EvidenceQualityStatus.UNAVAILABLE
        if self.sufficient_evidence_count >= self.limited_evidence_count:
            return EvidenceQualityStatus.SUFFICIENT
        return EvidenceQualityStatus.LIMITED


# Backward compatibility alias
VideoReliabilityReport = VideoObservationReliabilityReport


class ObservationReliabilityAnalyzer:
    """
    Computes deterministic observation quality and reliability metrics:
    - Bounding box detection confidence and pose completeness.
    - Variance of Laplacian blur heuristic.
    - Grayscale luminance brightness heuristic.
    - Spatial detection occupancy across a configurable grid.
    - Rule-based evidence quality categorization with transparent reasons.
    """

    def __init__(
        self,
        blur_threshold: float = BLUR_THRESHOLD_VAR_LAPLACIAN,
        low_light_threshold: float = LOW_LIGHT_THRESHOLD_MEAN,
        high_light_threshold: float = HIGH_LIGHT_THRESHOLD_MEAN,
        min_detection_conf: float = MIN_DETECTION_CONF_THRESHOLD,
        min_pose_landmarks: int = MIN_POSE_LANDMARKS_COUNT,
        grid_rows: int = DEFAULT_GRID_ROWS,
        grid_cols: int = DEFAULT_GRID_COLS,
    ):
        self.blur_threshold = blur_threshold
        self.low_light_threshold = low_light_threshold
        self.high_light_threshold = high_light_threshold
        self.min_detection_conf = min_detection_conf
        self.min_pose_landmarks = min_pose_landmarks
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols

    def calculate_blur_indicator(self, gray: np.ndarray) -> float:
        """
        Calculate defocus blur heuristic using the Variance of Laplacian.
        Higher value denotes sharper high-frequency edges.
        """
        if gray is None or gray.size == 0:
            return 0.0
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        return float(lap.var())

    def calculate_brightness(self, gray: np.ndarray) -> float:
        """Calculate frame mean luminance (0.0 to 255.0)."""
        if gray is None or gray.size == 0:
            return 0.0
        return float(np.mean(gray))

    def calculate_spatial_occupancy(
        self,
        frame_shape: Tuple[int, int],
        detections: List[PersonPoseDetection],
    ) -> SpatialOccupancyResult:
        """
        Divide the frame into a grid_rows x grid_cols spatial grid and compute
        which cells contain at least one person detection center.

        METHODOLOGICAL RULES:
        - Labeled 'Grid cells containing detections'.
        - NOT a measure of classroom visibility.
        - Empty cells do NOT prove absence or occlusion.
        """
        height, width = frame_shape[:2]
        total_cells = self.grid_rows * self.grid_cols

        if height <= 0 or width <= 0 or total_cells <= 0:
            return SpatialOccupancyResult(
                grid_rows=self.grid_rows,
                grid_cols=self.grid_cols,
                occupied_cells_count=0,
                total_cells_count=total_cells,
                occupancy_ratio=None,
                occupied_mask=None,
            )

        mask = np.zeros((self.grid_rows, self.grid_cols), dtype=bool)

        for det in detections:
            # Use detection center point
            cx = (det.x1 + det.x2) / 2.0
            cy = (det.y1 + det.y2) / 2.0

            # Clamp to image boundaries
            cx = max(0.0, min(float(width - 1), cx))
            cy = max(0.0, min(float(height - 1), cy))

            col_idx = int(cx / (width / self.grid_cols))
            row_idx = int(cy / (height / self.grid_rows))

            col_idx = min(self.grid_cols - 1, max(0, col_idx))
            row_idx = min(self.grid_rows - 1, max(0, row_idx))

            mask[row_idx, col_idx] = True

        occupied_count = int(np.count_nonzero(mask))
        ratio = occupied_count / float(total_cells) if total_cells > 0 else 0.0

        return SpatialOccupancyResult(
            grid_rows=self.grid_rows,
            grid_cols=self.grid_cols,
            occupied_cells_count=occupied_count,
            total_cells_count=total_cells,
            occupancy_ratio=ratio,
            occupied_mask=mask,
        )

    def evaluate_frame_observation(
        self,
        frame: Optional[np.ndarray],
        frame_index: int,
        timestamp_seconds: Optional[float] = None,
        detection_result: Optional[FrameDetectionResult] = None,
        is_processing_failure: bool = False,
        failure_reason: Optional[str] = None,
    ) -> FrameObservationReliability:
        """
        Comprehensive frame-level observation quality assessment.
        Applies transparent deterministic rules and generates explicit warnings.
        """
        warnings: List[str] = []

        # 1. Check for processing failure or unreadable frame
        if frame is None or frame.size == 0 or is_processing_failure:
            err_msg = failure_reason or "Frame decode or model execution failure."
            warnings.append(f"Analysis unavailable: {err_msg}")
            return FrameObservationReliability(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                is_valid_frame=False,
                is_processing_failure=True,
                person_detection_count=0,
                valid_pose_count=0,
                mean_detection_confidence=None,
                detection_confidences=[],
                blur_score=None,
                is_blurry=True,
                brightness_mean=None,
                is_extreme_lighting=True,
                spatial_occupancy=None,
                status=EvidenceQualityStatus.UNAVAILABLE,
                warnings=warnings,
                heuristic_score=None,
            )

        # 2. Image Quality Heuristics
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY if frame.shape[2] == 3 else cv2.COLOR_RGB2GRAY)
        else:
            gray = frame

        blur_score = self.calculate_blur_indicator(gray)
        is_blurry = blur_score < self.blur_threshold
        if is_blurry:
            warnings.append(
                f"Defocus blur heuristic: Variance of Laplacian ({blur_score:.1f}) is below threshold ({self.blur_threshold:.1f})."
            )

        brightness_mean = self.calculate_brightness(gray)
        is_extreme_lighting = False
        if brightness_mean < self.low_light_threshold:
            is_extreme_lighting = True
            warnings.append(
                f"Sub-optimal illumination: Mean luminance ({brightness_mean:.1f}) is below threshold ({self.low_light_threshold:.1f})."
            )
        elif brightness_mean > self.high_light_threshold:
            is_extreme_lighting = True
            warnings.append(
                f"Severe glare or overexposure: Mean luminance ({brightness_mean:.1f}) exceeds threshold ({self.high_light_threshold:.1f})."
            )

        # 3. Detection Quality & Pose Completeness
        detections = detection_result.person_detections if detection_result is not None else []
        person_count = len(detections)

        confs = [d.confidence for d in detections]
        mean_conf = float(np.mean(confs)) if confs else None

        # Check pose landmarks
        valid_pose_count = 0
        total_visible_kps = 0
        for det in detections:
            visible_kps = sum(1 for kp in det.keypoints if kp.is_visible)
            total_visible_kps += visible_kps
            if visible_kps >= self.min_pose_landmarks:
                valid_pose_count += 1

        if person_count == 0:
            warnings.append("Insufficient detections: No person detections in this frame.")
        else:
            if mean_conf is not None and mean_conf < self.min_detection_conf:
                warnings.append(
                    f"Low detection confidence: Mean confidence ({mean_conf:.2f}) is below threshold ({self.min_detection_conf:.2f})."
                )
            avg_kps = total_visible_kps / float(person_count) if person_count > 0 else 0.0
            if avg_kps < float(self.min_pose_landmarks):
                warnings.append(
                    f"Insufficient pose landmarks: Detections average {avg_kps:.1f} visible keypoints (threshold: {self.min_pose_landmarks})."
                )

        # 4. Spatial Detection Occupancy
        spatial_occ = self.calculate_spatial_occupancy(frame.shape, detections)

        # 5. Determine Overall Evidence Quality Status
        if len(warnings) == 0:
            status = EvidenceQualityStatus.SUFFICIENT
            heuristic_score = 100.0
        else:
            status = EvidenceQualityStatus.LIMITED
            # Transparent heuristic penalty deduction for inspection purposes
            # (Explicitly documented as non-calibrated)
            penalty = len(warnings) * 20.0
            heuristic_score = max(10.0, 100.0 - penalty)

        return FrameObservationReliability(
            frame_index=frame_index,
            timestamp_seconds=timestamp_seconds,
            is_valid_frame=True,
            is_processing_failure=False,
            person_detection_count=person_count,
            valid_pose_count=valid_pose_count,
            mean_detection_confidence=mean_conf,
            detection_confidences=confs,
            blur_score=blur_score,
            is_blurry=is_blurry,
            brightness_mean=brightness_mean,
            is_extreme_lighting=is_extreme_lighting,
            spatial_occupancy=spatial_occ,
            status=status,
            warnings=warnings,
            heuristic_score=heuristic_score,
        )

    def evaluate_frame(
        self,
        frame: Optional[np.ndarray],
        frame_index: int = 0,
        timestamp_seconds: Optional[float] = None,
    ) -> FrameObservationReliability:
        """Backward-compatible evaluation interface from Phases 1 & 2."""
        return self.evaluate_frame_observation(
            frame=frame,
            frame_index=frame_index,
            timestamp_seconds=timestamp_seconds,
        )

    def aggregate_observation_reports(
        self,
        evaluations: List[FrameObservationReliability],
    ) -> VideoObservationReliabilityReport:
        """
        Aggregate frame-level observations into a structured time series report.
        Preserves timestamps/indices and keeps unavailable values as missing values (None/NaN).
        """
        if not evaluations:
            return VideoObservationReliabilityReport()

        total = len(evaluations)
        valid_evals = [e for e in evaluations if e.is_valid_frame and not e.is_processing_failure]
        failed_count = total - len(valid_evals)

        frames_with_dets = sum(1 for e in valid_evals if e.person_detection_count > 0)
        frames_no_dets = len(valid_evals) - frames_with_dets

        sufficient_count = sum(1 for e in evaluations if e.status == EvidenceQualityStatus.SUFFICIENT)
        limited_count = sum(1 for e in evaluations if e.status == EvidenceQualityStatus.LIMITED)
        unavailable_count = sum(1 for e in evaluations if e.status == EvidenceQualityStatus.UNAVAILABLE)

        # Calculate averages exclusively over valid, available values
        blur_values = [e.blur_score for e in valid_evals if e.blur_score is not None]
        avg_blur = float(np.mean(blur_values)) if blur_values else None

        bright_values = [e.brightness_mean for e in valid_evals if e.brightness_mean is not None]
        avg_bright = float(np.mean(bright_values)) if bright_values else None

        conf_values = [e.mean_detection_confidence for e in valid_evals if e.mean_detection_confidence is not None]
        avg_conf = float(np.mean(conf_values)) if conf_values else None

        occ_values = [
            e.spatial_occupancy.occupancy_ratio
            for e in valid_evals
            if e.spatial_occupancy is not None and e.spatial_occupancy.occupancy_ratio is not None
        ]
        avg_occ = float(np.mean(occ_values)) if occ_values else None

        # Transparent heuristic reliability score:
        # Percentage of valid frames demonstrating sufficient visual evidence
        reliability_pct = (sufficient_count / float(total)) * 100.0 if total > 0 else None

        # Build temporal time-series DataFrame
        rows = []
        for e in evaluations:
            rows.append({
                "frame_index": e.frame_index,
                "timestamp_seconds": e.timestamp_seconds,  # None if missing, never 0
                "person_count": e.person_detection_count if e.is_valid_frame else None,
                "valid_pose_count": e.valid_pose_count if e.is_valid_frame else None,
                "mean_detection_conf": e.mean_detection_confidence,
                "blur_score": e.blur_score,
                "brightness_mean": e.brightness_mean,
                "grid_occupancy_ratio": e.spatial_occupancy.occupancy_ratio if e.spatial_occupancy else None,
                "evidence_status": e.status.value,
                "warning_count": len(e.warnings),
                "primary_warning": e.warnings[0] if e.warnings else None,
            })
        df_temporal = pd.DataFrame(rows)

        # Aggregate spatial occupancy grid
        agg_grid = np.zeros((self.grid_rows, self.grid_cols), dtype=float)
        grid_valid_count = 0
        for e in valid_evals:
            if e.spatial_occupancy is not None and e.spatial_occupancy.occupied_mask is not None:
                agg_grid += e.spatial_occupancy.occupied_mask.astype(float)
                grid_valid_count += 1
        if grid_valid_count > 0:
            agg_grid /= float(grid_valid_count)

        # Identify low-quality intervals
        low_quality_intervals = self._identify_low_quality_intervals(evaluations)

        # Summarize warnings
        summary_warnings = []
        blurry_count = sum(1 for e in valid_evals if e.is_blurry)
        if blurry_count > 0:
            summary_warnings.append(
                f"{blurry_count}/{total} frames exhibited optical defocus or motion blur."
            )
        lighting_count = sum(1 for e in valid_evals if e.is_extreme_lighting)
        if lighting_count > 0:
            summary_warnings.append(
                f"{lighting_count}/{total} frames suffered from poor illumination (extreme low-light or glare conditions)."
            )
        if frames_no_dets > 0:
            summary_warnings.append(
                f"{frames_no_dets}/{total} frames had zero person detections."
            )
        if failed_count > 0:
            summary_warnings.append(
                f"{failed_count}/{total} frames encountered decoding or model execution failures."
            )

        return VideoObservationReliabilityReport(
            total_frames_checked=total,
            valid_frames_count=len(valid_evals),
            failed_frames_count=failed_count,
            frames_with_detections=frames_with_dets,
            frames_with_no_detections=frames_no_dets,
            sufficient_evidence_count=sufficient_count,
            limited_evidence_count=limited_count,
            unavailable_count=unavailable_count,
            average_blur_score=avg_blur,
            average_brightness=avg_bright,
            average_detection_confidence=avg_conf,
            average_grid_occupancy=avg_occ,
            reliability_percentage=reliability_pct,
            warning_summary=summary_warnings,
            low_quality_intervals=low_quality_intervals,
            aggregated_occupancy_matrix=agg_grid,
            temporal_dataframe=df_temporal,
        )

    def _identify_low_quality_intervals(
        self,
        evaluations: List[FrameObservationReliability],
    ) -> List[Dict[str, Any]]:
        """Identify intervals of consecutive frames exhibiting limited or unavailable evidence."""
        intervals: List[Dict[str, Any]] = []
        in_interval = False
        start_idx = 0
        start_ts = None
        reasons: set = set()

        for e in evaluations:
            if e.status != EvidenceQualityStatus.SUFFICIENT:
                if not in_interval:
                    in_interval = True
                    start_idx = e.frame_index
                    start_ts = e.timestamp_seconds
                    reasons = set(e.warnings)
                else:
                    reasons.update(e.warnings)
            else:
                if in_interval:
                    in_interval = False
                    end_idx = e.frame_index - 1
                    end_ts = e.timestamp_seconds
                    intervals.append({
                        "start_frame": start_idx,
                        "end_frame": end_idx,
                        "start_time": start_ts,
                        "end_time": end_ts,
                        "reasons": sorted(list(reasons)),
                    })
                    reasons = set()

        if in_interval and evaluations:
            last = evaluations[-1]
            intervals.append({
                "start_frame": start_idx,
                "end_frame": last.frame_index,
                "start_time": start_ts,
                "end_time": last.timestamp_seconds,
                "reasons": sorted(list(reasons)),
            })

        return intervals

    def aggregate_reports(
        self,
        frame_evaluations: List[Any],
    ) -> VideoObservationReliabilityReport:
        """Backward-compatible aggregation method from Phases 1 & 2."""
        return self.aggregate_observation_reports(frame_evaluations)


# Backward compatibility alias
ReliabilityAnalyzer = ObservationReliabilityAnalyzer
