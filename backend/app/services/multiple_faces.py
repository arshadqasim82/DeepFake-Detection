
import json
import math
from pathlib import Path
from uuid import UUID
project_root = Path(__file__).resolve().parents[3]
MULTIPLE_FACES_OUTPUT_DIR = project_root / "storage" / "multiple_faces"
class MultipleFacesError(Exception):
    """Raised when multi-face processing cannot be completed."""

def _valid_bbox(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None

    numbers = []

    for item in value:
        try:
            number = float(item)
        except (TypeError, ValueError):
            return None

        if not math.isfinite(number):
            return None

        numbers.append(number)

    x, y, width, height = numbers

    if width <= 0 or height <= 0:
        return None

    return [x, y, width, height]


def _read_manifest(path):
    path = Path(path)

    if not path.is_file():
        raise MultipleFacesError(
            f"Face timestamp manifest not found: {path}"
        )

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise MultipleFacesError(
            f"Could not read face timestamp manifest: {exc}"
        ) from exc


def process_multiple_faces(face_timestamp_manifest, video_id):

    try:
        UUID(str(video_id))
    except (TypeError, ValueError):
        raise MultipleFacesError("Invalid video ID.")

    manifest = _read_manifest(face_timestamp_manifest)
    frames = manifest.get("frames")

    if not isinstance(frames, list):
        raise MultipleFacesError(
            "Face timestamp manifest must contain a frames list."
        )

    output_frames = []
    track_summary = {}

    total_detections = 0
    invalid_detections = 0
    frames_with_faces = 0
    frames_with_multiple_faces = 0
    frames_without_faces = 0
    duplicate_track_assignments = 0
    maximum_faces_in_frame = 0

    for position, frame in enumerate(frames):
        if not isinstance(frame, dict):
            invalid_detections += 1
            continue

        frame_index = frame.get("frame_index", position)

        if not isinstance(frame_index, int) or frame_index < 0:
            frame_index = position

        timestamp = frame.get("timestamp_seconds")
        if timestamp is not None:
            try:
                timestamp = float(timestamp)
            except (TypeError, ValueError):
                timestamp = None

            if timestamp is not None and (
                not math.isfinite(timestamp) or timestamp < 0
            ):
                timestamp = None

        detections = frame.get("tracks", [])
        if not isinstance(detections, list):
            detections = []

        frame_faces = []
        frame_track_ids = set()

        for detection in detections:
            if not isinstance(detection, dict):
                invalid_detections += 1
                continue

            track_id = detection.get("track_id")
            bbox = _valid_bbox(detection.get("bbox_xywh"))

            if not isinstance(track_id, str) or not track_id.strip():
                invalid_detections += 1
                continue

            if bbox is None:
                invalid_detections += 1
                continue

            if track_id in frame_track_ids:
                duplicate_track_assignments += 1
                continue

            frame_track_ids.add(track_id)

            confidence = detection.get("confidence")
            if confidence is not None:
                try:
                    confidence = float(confidence)
                except (TypeError, ValueError):
                    confidence = None

                if confidence is not None and not math.isfinite(confidence):
                    confidence = None

            face_record = {
                "track_id": track_id,
                "face_index": detection.get("face_index"),
                "bbox_xywh": bbox,
                "confidence": confidence,
                "timestamp_seconds": timestamp,
            }

            frame_faces.append(face_record)
            total_detections += 1

            if track_id not in track_summary:
                track_summary[track_id] = {
                    "track_id": track_id,
                    "first_frame_index": frame_index,
                    "last_frame_index": frame_index,
                    "detection_count": 0,
                    "frames": [],
                }

            summary = track_summary[track_id]
            summary["first_frame_index"] = min(
                summary["first_frame_index"],
                frame_index,
            )
            summary["last_frame_index"] = max(
                summary["last_frame_index"],
                frame_index,
            )
            summary["detection_count"] += 1
            summary["frames"].append(frame_index)

        face_count = len(frame_faces)

        if face_count == 0:
            frames_without_faces += 1
        else:
            frames_with_faces += 1

        if face_count > 1:
            frames_with_multiple_faces += 1

        maximum_faces_in_frame = max(
            maximum_faces_in_frame,
            face_count,
        )

        output_frames.append({
            "frame_index": frame_index,
            "timestamp_seconds": timestamp,
            "face_count": face_count,
            "has_multiple_faces": face_count > 1,
            "faces": frame_faces,
        })

    output = {
        "video_id": str(video_id),
        "processing_method": "tracked_face_grouping",
        "frames_analyzed": len(output_frames),
        "total_face_detections": total_detections,
        "total_unique_tracks": len(track_summary),
        "frames_with_faces": frames_with_faces,
        "frames_without_faces": frames_without_faces,
        "frames_with_multiple_faces": frames_with_multiple_faces,
        "maximum_faces_in_frame": maximum_faces_in_frame,
        "duplicate_track_assignments": duplicate_track_assignments,
        "invalid_detections": invalid_detections,
        "tracks": list(track_summary.values()),
        "frames": output_frames,
    }

    output_dir = MULTIPLE_FACES_OUTPUT_DIR / str(video_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "multiple_faces.json"

    try:
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(output, file, indent=2)
    except OSError as exc:
        raise MultipleFacesError(
            f"Could not write multi-face manifest: {exc}"
        ) from exc

    try:
        relative_path = str(output_path.relative_to(project_root))
    except ValueError:
        relative_path = str(output_path)

    return {
        "multiple_faces_file": relative_path.replace("\\", "/"),
        "multiple_faces_frames_analyzed": len(output_frames),
        "multiple_faces_total_detections": total_detections,
        "multiple_faces_unique_tracks": len(track_summary),
        "multiple_faces_frames_with_multiple": (
            frames_with_multiple_faces
        ),
        "multiple_faces_maximum_in_frame": maximum_faces_in_frame,
        "multiple_faces_invalid": invalid_detections,
        "multiple_faces_status": "completed",
    }
