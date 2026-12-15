
import json
import math
from pathlib import Path
from uuid import UUID

project_root = Path(__file__).resolve().parents[3]
FACE_TIMESTAMP_OUTPUT_DIR = project_root / "storage" / "face_timestamps"


class FaceTimestampError(Exception):
    """Raised when face timestamp association cannot be completed."""


def _number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(result):
        return None

    return result


def _extract_timestamp(record):
    """Return timestamp in seconds, preserving explicit units."""

    if isinstance(record, (int, float)):
        value = _number(record)
        return value

    if not isinstance(record, dict):
        return None

    for key in ("timestamp_seconds", "time_seconds"):
        value = _number(record.get(key))
        if value is not None:
            return value

    for key in ("timestamp_ms", "time_ms"):
        value = _number(record.get(key))
        if value is not None:
            return value / 1000.0

    for key in ("timestamp", "time"):
        value = _number(record.get(key))
        if value is not None:
            return value

    return None


def _extract_frame_index(record, fallback_index):
    if isinstance(record, dict):
        for key in ("frame_index", "frame_number", "index"):
            value = record.get(key)

            if isinstance(value, int) and value >= 0:
                return value

            numeric = _number(value)
            if numeric is not None and numeric >= 0 and numeric.is_integer():
                return int(numeric)

    return fallback_index


def _load_json(path, description):
    path = Path(path)

    if not path.is_file():
        raise FaceTimestampError(
            f"{description} not found: {path}"
        )

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise FaceTimestampError(
            f"Could not read {description}: {exc}"
        ) from exc


def _build_timestamp_map(timestamp_data):
    """Build a mapping of frame index to timestamp in seconds."""

    if isinstance(timestamp_data, dict):
        records = timestamp_data.get("frames")

        if records is None:
            records = timestamp_data.get("timestamps")

        if records is None:
            records = timestamp_data.get("frame_timestamps")

        if records is None:
            raise FaceTimestampError(
                "Timestamp manifest must contain frames, timestamps "
                "or frame_timestamps."
            )
    elif isinstance(timestamp_data, list):
        records = timestamp_data
    else:
        raise FaceTimestampError(
            "Unsupported timestamp manifest format."
        )

    if not isinstance(records, list):
        raise FaceTimestampError(
            "Timestamp records must be stored in a list."
        )

    timestamp_map = {}
    invalid_records = 0

    for position, record in enumerate(records):
        frame_index = _extract_frame_index(record, position)
        timestamp = _extract_timestamp(record)

        if timestamp is None or timestamp < 0:
            invalid_records += 1
            continue

        timestamp_map[frame_index] = timestamp

    return timestamp_map, invalid_records


def associate_face_timestamps(
    face_tracking_manifest,
    frame_timestamps_manifest,
    video_id,
):
    """Attach source-frame timestamps to tracked face detections."""

    try:
        UUID(str(video_id))
    except (TypeError, ValueError):
        raise FaceTimestampError("Invalid video ID.")

    tracking_data = _load_json(
        face_tracking_manifest,
        "Face tracking manifest",
    )

    timestamp_data = _load_json(
        frame_timestamps_manifest,
        "Frame timestamp manifest",
    )

    tracking_frames = tracking_data.get("frames")

    if not isinstance(tracking_frames, list):
        raise FaceTimestampError(
            "Face tracking manifest must contain a frames list."
        )

    timestamp_map, invalid_timestamp_records = (
        _build_timestamp_map(timestamp_data)
    )

    output_frames = []
    associated_detections = 0
    missing_timestamps = 0
    total_detections = 0

    for frame_position, frame in enumerate(tracking_frames):
        if not isinstance(frame, dict):
            continue

        frame_index = _extract_frame_index(frame, frame_position)

        timestamp = _extract_timestamp(frame)

        if timestamp is None:
            timestamp = timestamp_map.get(frame_index)

        frame_output = {
            "frame_index": frame_index,
            "timestamp_seconds": timestamp,
            "tracks": [],
        }

        if timestamp is None:
            missing_timestamps += 1

        tracks = frame.get("tracks", [])

        if not isinstance(tracks, list):
            tracks = []

        for detection in tracks:
            if not isinstance(detection, dict):
                continue

            total_detections += 1

            detection_output = dict(detection)
            detection_output["frame_index"] = frame_index
            detection_output["timestamp_seconds"] = timestamp

            if timestamp is None:
                detection_output["timestamp_status"] = "missing"
            else:
                detection_output["timestamp_status"] = "associated"
                associated_detections += 1

            frame_output["tracks"].append(detection_output)

        output_frames.append(frame_output)

    output_dir = FACE_TIMESTAMP_OUTPUT_DIR / str(video_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "face_timestamps.json"

    result = {
        "video_id": str(video_id),
        "source_tracking_manifest": str(
            Path(face_tracking_manifest)
        ),
        "source_timestamp_manifest": str(
            Path(frame_timestamps_manifest)
        ),
        "frames_analyzed": len(output_frames),
        "total_detections": total_detections,
        "associated_detections": associated_detections,
        "missing_timestamp_detections": (
            total_detections - associated_detections
        ),
        "frames_missing_timestamps": missing_timestamps,
        "invalid_timestamp_records": invalid_timestamp_records,
        "timestamp_unit": "seconds",
        "frames": output_frames,
    }

    try:
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
    except OSError as exc:
        raise FaceTimestampError(
            f"Could not write face timestamp manifest: {exc}"
        ) from exc

    try:
        relative_path = str(output_path.relative_to(project_root))
    except ValueError:
        relative_path = str(output_path)

    return {
        "face_timestamps_file": relative_path.replace("\\", "/"),
        "face_timestamps_frames_analyzed": len(output_frames),
        "face_timestamps_total_detections": total_detections,
        "face_timestamps_associated": associated_detections,
        "face_timestamps_missing": (
            total_detections - associated_detections
        ),
        "face_timestamps_status": (
            "completed"
            if associated_detections == total_detections
            else "completed_with_missing_timestamps"
        ),
    }
