
import json
import math
from pathlib import Path
from uuid import UUID

project_root = Path(__file__).resolve().parents[3]
FACE_TRACKING_REPORT_DIR = (
    project_root / "storage" / "face_tracking_report_dirs"
)


class FaceTrackingReportError(Exception):
    """Raised when confidence and tracking reporting fails."""


def _read_json(path, description):
    path = Path(path)

    if not path.is_file():
        raise FaceTrackingReportError(
            f"{description} not found: {path}"
        )

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise FaceTrackingReportError(
            f"Could not read {description}: {exc}"
        ) from exc


def _number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(result):
        return None

    return result


def _valid_confidence(value):
    number = _number(value)

    if number is None or not 0.0 <= number <= 1.0:
        return None

    return number


def _frame_index(frame, fallback):
    value = frame.get("frame_index", fallback)

    if isinstance(value, int) and value >= 0:
        return value

    number = _number(value)

    if number is not None and number >= 0 and number.is_integer():
        return int(number)

    return fallback


def _track_key(frame_index, face):
    track_id = face.get("track_id")

    if not isinstance(track_id, str) or not track_id.strip():
        return None

    return frame_index, track_id


def _index_visibility(visibility_data):
    frames = visibility_data.get("frames")

    if not isinstance(frames, list):
        raise FaceTrackingReportError(
            "Face visibility manifest must contain a frames list."
        )

    indexed = {}

    for position, frame in enumerate(frames):
        if not isinstance(frame, dict):
            continue

        index = _frame_index(frame, position)
        faces = frame.get("faces", [])

        if not isinstance(faces, list):
            continue

        for face in faces:
            if not isinstance(face, dict):
                continue

            key = _track_key(index, face)

            if key is not None:
                indexed[key] = face

    return indexed


def _average(values):
    if not values:
        return None

    return round(sum(values) / len(values), 6)


def build_face_tracking_report(
    face_tracking_manifest,
    face_occlusion_manifest,
    video_id,
):
    """Combine detector confidence, track associations and visibility data."""

    try:
        UUID(str(video_id))
    except (TypeError, ValueError):
        raise FaceTrackingReportError("Invalid video ID.")

    tracking_data = _read_json(
        face_tracking_manifest,
        "Face tracking manifest",
    )

    visibility_data = _read_json(
        face_occlusion_manifest,
        "Face visibility manifest",
    )

    tracking_frames = tracking_data.get("frames")

    if not isinstance(tracking_frames, list):
        raise FaceTrackingReportError(
            "Face tracking manifest must contain a frames list."
        )

    visibility_index = _index_visibility(visibility_data)

    output_frames = []
    track_summaries = {}

    total_detections = 0
    missing_detector_confidence = 0
    missing_tracking_score = 0
    visibility_records_matched = 0

    for position, frame in enumerate(tracking_frames):
        if not isinstance(frame, dict):
            continue

        index = _frame_index(frame, position)
        timestamp = frame.get("timestamp_seconds")

        if timestamp is None:
            timestamp = frame.get("timestamp")

        timestamp = _number(timestamp)

        detections = frame.get("tracks", [])

        if not isinstance(detections, list):
            detections = []

        output_faces = []

        for detection in detections:
            if not isinstance(detection, dict):
                continue

            track_id = detection.get("track_id")

            if not isinstance(track_id, str) or not track_id.strip():
                continue

            confidence = _valid_confidence(
                detection.get("confidence")
            )
            match_score = _number(detection.get("match_score"))

            if confidence is None:
                missing_detector_confidence += 1

            if match_score is None:
                missing_tracking_score += 1

            visibility_face = visibility_index.get(
                (index, track_id)
            )

            if visibility_face is not None:
                visibility_records_matched += 1

            visibility_fields = {}

            if visibility_face is not None:
                for key in (
                    "visibility_status",
                    "obstruction_assessment",
                    "obstruction_indicators",
                    "landmark_visibility",
                    "landmarks_inside_image",
                    "landmarks_outside_image",
                    "landmarks_unknown_or_missing",
                ):
                    if key in visibility_face:
                        visibility_fields[key] = visibility_face[key]

            face_output = {
                "track_id": track_id,
                "frame_index": index,
                "timestamp_seconds": timestamp,
                "face_index": detection.get("face_index"),
                "bbox_xywh": detection.get("bbox_xywh"),
                "detector_confidence": confidence,
                "tracking_match_score": match_score,
                "tracking_match_score_available": (
                    match_score is not None
                ),
                "detector_confidence_available": (
                    confidence is not None
                ),
                "visibility_data_available": (
                    visibility_face is not None
                ),
                **visibility_fields,
            }

            output_faces.append(face_output)
            total_detections += 1

            if track_id not in track_summaries:
                track_summaries[track_id] = {
                    "track_id": track_id,
                    "first_frame_index": index,
                    "last_frame_index": index,
                    "detection_count": 0,
                    "detector_confidences": [],
                    "tracking_match_scores": [],
                    "frames": [],
                }

            summary = track_summaries[track_id]

            summary["first_frame_index"] = min(
                summary["first_frame_index"],
                index,
            )
            summary["last_frame_index"] = max(
                summary["last_frame_index"],
                index,
            )
            summary["detection_count"] += 1
            summary["frames"].append(index)

            if confidence is not None:
                summary["detector_confidences"].append(confidence)

            if match_score is not None:
                summary["tracking_match_scores"].append(match_score)

        output_frames.append({
            "frame_index": index,
            "timestamp_seconds": timestamp,
            "face_count": len(output_faces),
            "faces": output_faces,
        })

    summaries = []

    for track_id, summary in track_summaries.items():
        confidences = summary.pop("detector_confidences")
        match_scores = summary.pop("tracking_match_scores")
        observed_frames = summary.pop("frames")

        summaries.append({
            **summary,
            "observed_frames": observed_frames,
            "average_detector_confidence": _average(confidences),
            "minimum_detector_confidence": (
                round(min(confidences), 6)
                if confidences else None
            ),
            "maximum_detector_confidence": (
                round(max(confidences), 6)
                if confidences else None
            ),
            "average_tracking_match_score": _average(match_scores),
            "detector_confidence_samples": len(confidences),
            "tracking_match_score_samples": len(match_scores),
        })

    output_dir = FACE_TRACKING_REPORT_DIR / str(video_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "face_tracking_report.json"

    result = {
        "video_id": str(video_id),
        "report_method": "detector_confidence_and_track_association",
        "frames_analyzed": len(output_frames),
        "total_detections": total_detections,
        "total_unique_tracks": len(summaries),
        "missing_detector_confidence": missing_detector_confidence,
        "missing_tracking_match_score": missing_tracking_score,
        "visibility_records_matched": visibility_records_matched,
        "tracks": summaries,
        "frames": output_frames,
        "interpretation_notes": [
            "Detector confidence is the confidence supplied by the face detector.",
            "Tracking match score is an association score, not a probability.",
            "Neither value is a calibrated deepfake probability.",
            "Missing values are preserved as null rather than estimated.",
        ],
    }

    try:
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
    except OSError as exc:
        raise FaceTrackingReportError(
            f"Could not write face tracking report: {exc}"
        ) from exc

    try:
        relative_path = str(
            output_path.relative_to(project_root)
        ).replace("\\", "/")
    except ValueError:
        relative_path = str(output_path)

    return {
        "face_tracking_report_file": relative_path,
        "face_tracking_report_frames_analyzed": len(output_frames),
        "face_tracking_report_total_detections": total_detections,
        "face_tracking_report_total_tracks": len(summaries),
        "face_tracking_report_missing_confidence": (
            missing_detector_confidence
        ),
        "face_tracking_report_missing_match_score": (
            missing_tracking_score
        ),
        "face_tracking_report_status": "completed",
    }
