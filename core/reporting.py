"""
core/reporting.py
Session reporting, CSV/JSON export generation, and audit logging.

Adheres strictly to Phase 6 requirements:
- Exports frame-level analytics to CSV with true frame indices and timestamps.
- Includes actual detection counts, raised-hand observations, image-quality indicators,
  spatial detection occupancy ratio, and reliability warnings.
- Documents model identifier, analysis settings, and available video metadata in export headers.
- Represents missing and unavailable values strictly as missing (empty string/NaN), never fabricated zeros.
- Prohibits fabricated attendance identities or unsupported engagement scores.
- Handles empty or failed sessions gracefully without generating misleading reports.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from core.analytics import SessionAnalytics
from core.config import DEFAULT_POSE_MODEL, OUTPUTS_DIR


def generate_session_summary_dict(
    analytics: SessionAnalytics,
    detector_model: str = DEFAULT_POSE_MODEL,
    analysis_settings: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Generate a comprehensive dictionary summary for JSON export or dashboard display.
    Safely returns an explicit unavailable status if no video has been processed.
    """
    if not analytics or not analytics.has_results:
        return {
            "session_id": analytics.session_id if analytics else "unknown",
            "status": "Unavailable",
            "message": "No video analysis has been executed. No data to report.",
            "detector_model": detector_model,
            "video_metadata": {},
            "metrics": {},
            "reliability": {},
        }

    metrics = analytics.get_summary_metrics()
    rel_data = {}
    if analytics.reliability_report:
        rep = analytics.reliability_report
        status_val = rep.overall_status.value if hasattr(rep.overall_status, "value") else str(rep.overall_status)
        rel_data = {
            "evidence_quality_status": status_val,
            "sufficient_evidence_frames": getattr(rep, "sufficient_evidence_count", getattr(rep, "reliable_frames_count", 0)),
            "limited_evidence_frames": getattr(rep, "limited_evidence_count", 0),
            "unavailable_frames": getattr(rep, "unavailable_count", getattr(rep, "failed_frames_count", 0)),
            "total_frames_checked": rep.total_frames_checked,
            "heuristic_reliability_percentage": rep.reliability_percentage,
            "average_blur_score": rep.average_blur_score,
            "average_brightness": rep.average_brightness,
            "average_detection_confidence": getattr(rep, "average_detection_confidence", None),
            "average_grid_occupancy": getattr(rep, "average_grid_occupancy", None),
            "warnings": rep.warning_summary,
            "low_quality_intervals_count": len(getattr(rep, "low_quality_intervals", [])),
        }

    meta_dict = analytics.video_metadata.to_dict() if analytics.video_metadata else {}

    intervals_data = []
    if hasattr(analytics, "temporal_intervals") and analytics.temporal_intervals:
        for it in analytics.temporal_intervals:
            intervals_data.append({
                "interval_index": it.interval_index,
                "start_time": it.start_time,
                "end_time": it.end_time,
                "start_frame": it.start_frame,
                "end_frame": it.end_frame,
                "frames_count": it.frames_count,
                "avg_people_detected": it.avg_people_detected,
                "total_raised_hand_observations": it.total_raised_hand_observations,
                "avg_participation_cue_rate": it.avg_participation_cue_rate,
                "evidence_quality_distribution": it.evidence_quality_distribution,
                "active_warnings": it.active_warnings,
            })

    return {
        "session_id": analytics.session_id,
        "status": "Complete",
        "detector_model": detector_model,
        "analysis_settings": analysis_settings or {},
        "video_metadata": meta_dict,
        "metrics_summary": metrics,
        "reliability_assessment": rel_data,
        "temporal_intervals": intervals_data,
        "total_processed_frames": analytics.processed_frames,
        "methodological_disclaimer": (
            "Metrics represent observable visual cues and heuristics, not verified student attendance, "
            "comprehension, or engagement. Facing forward does not prove attention; raised-hand observations "
            "do not confirm verbal participation."
        ),
    }


def export_metrics_to_csv(
    analytics: SessionAnalytics,
    target_dir: Optional[Path] = None,
    detector_model: str = DEFAULT_POSE_MODEL,
    analysis_settings: Optional[Dict[str, Any]] = None,
) -> Optional[Path]:
    """
    Export frame-level observation analytics to CSV adhering strictly to Phase 6 requirements:
    - Frame index and timestamp when available (missing preserved as empty string, never 0.0).
    - Actual detection counts, evaluable persons, raised-hand observations, and participation cue rates.
    - Image quality indicators: Variance of Laplacian blur score, grayscale mean luminance.
    - Spatial detection occupancy ratio and evidence quality status.
    - Reliability warnings for each frame.
    - Header comments documenting model identifier, analysis settings, and video metadata.
    - Missing values are exported as missing (empty string), never converted to 0.0.
    - Returns None safely if session is empty or analysis has not been executed.
    """
    if not analytics or not analytics.has_results or analytics.temporal_metrics.empty:
        return None

    if target_dir is None:
        target_dir = OUTPUTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    csv_path = target_dir / f"session_{analytics.session_id}_metrics.csv"

    # Prepare DataFrame with clean standardized column names
    df = analytics.temporal_metrics.copy()

    # Map legacy column aliases if needed
    if "people_detected" not in df and "students_detected" in df:
        df["people_detected"] = df["students_detected"]
    if "raised_hand_observations" not in df and "hand_raises" in df:
        df["raised_hand_observations"] = df["hand_raises"]

    export_cols = [
        "frame_index",
        "timestamp_seconds",
        "people_detected",
        "evaluable_persons",
        "raised_hand_observations",
        "participation_cue_rate",
        "blur_score",
        "brightness_mean",
        "grid_occupancy_ratio",
        "evidence_status",
        "primary_warning",
    ]

    # Filter to available columns while maintaining clean sequence
    available_cols = [c for c in export_cols if c in df.columns]
    for c in df.columns:
        if c not in available_cols and c not in ("students_detected", "hand_raises", "is_reliable"):
            available_cols.append(c)

    df_out = df[available_cols]

    # Build metadata header comments
    meta = analytics.video_metadata
    dur_str = f"{meta.duration_seconds:.2f}s" if (meta and meta.duration_seconds) else "Unavailable"
    fps_str = f"{meta.fps:.2f}" if (meta and meta.fps) else "Unavailable"
    res_str = f"{meta.width}x{meta.height} ({meta.aspect_ratio})" if meta else "Unknown"

    meta_lines = [
        f"# Session ID: {analytics.session_id}",
        f"# Detector Model: {detector_model}",
        f"# Video File: {meta.filename if meta else 'Unknown'}",
        f"# Video Resolution: {res_str}",
        f"# Video Container FPS: {fps_str}",
        f"# Video Duration: {dur_str}",
        f"# Processed Frames: {analytics.processed_frames} (Sampling Interval: {analytics.sampling_interval})",
    ]
    if analysis_settings:
        for k, v in analysis_settings.items():
            meta_lines.append(f"# Analysis Setting - {k}: {v}")
    meta_lines.append(
        "# Methodological Guardrail: Metrics represent observable visual cues, not verified student attendance, "
        "comprehension, or engagement. Missing values are preserved as blank."
    )

    header_block = "\n".join(meta_lines) + "\n"
    csv_body = df_out.to_csv(index=False, na_rep="")  # Missing values as empty string, never 0.0

    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(header_block)
        f.write(csv_body)

    return csv_path


def export_report_to_json(
    analytics: SessionAnalytics,
    target_dir: Optional[Path] = None,
    detector_model: str = DEFAULT_POSE_MODEL,
    analysis_settings: Optional[Dict[str, Any]] = None,
) -> Optional[Path]:
    """
    Export session summary report as structured JSON with complete metadata and settings.
    Returns None safely if session has no real results.
    """
    if not analytics or not analytics.has_results:
        return None

    if target_dir is None:
        target_dir = OUTPUTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    json_path = target_dir / f"session_{analytics.session_id}_report.json"
    data = generate_session_summary_dict(
        analytics=analytics,
        detector_model=detector_model,
        analysis_settings=analysis_settings,
    )
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return json_path
