import json
import math
from pathlib import Path
from uuid import UUID

project_root = Path(__file__).resolve().parents[3]
face_tracking_output_dir = project_root / "storage" / "face_tracking"

DEFAULT_MAX_MISSED_FRAMES = 10
DEFAULT_MIN_IOU = 0.05
DEFAULT_MAX_CENTER_DISTANCE_RATIO = 0.08


class FaceTrackingError(Exception):
    """Raised when face tracking cannot process its input manifest."""


def _finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    return number if math.isfinite(number) else None


def _get_bbox(face_record):
    for key in ("clipped_bbox_xywh", "bbox_xywh"):
        values = face_record.get(key)

        if isinstance(values, (list, tuple)) and len(values) == 4:
            numbers = [_finite_number(value) for value in values]

            if all(value is not None for value in numbers):
                x, y, width, height = numbers

                if width > 0 and height > 0:
                    return x, y, width, height

    values = face_record.get("bbox_xyxy")

    if isinstance(values, (list, tuple)) and len(values) == 4:
        numbers = [_finite_number(value) for value in values]

        if all(value is not None for value in numbers):
            x1, y1, x2, y2 = numbers
            width = x2 - x1
            height = y2 - y1

            if width > 0 and height > 0:
                return x1, y1, width, height

    return None


def _get_face_records(frame_record):
    for key in ("detections", "faces", "bounding_boxes"):
        records = frame_record.get(key)

        if isinstance(records, list):
            return records

    return []


def _iou(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    x_left = max(ax, bx)
    y_top = max(ay, by)
    x_right = min(ax + aw, bx + bw)
    y_bottom = min(ay + ah, by + bh)

    intersection_width = max(0.0, x_right - x_left)
    intersection_height = max(0.0, y_bottom - y_top)
    intersection = intersection_width * intersection_height

    union = aw * ah + bw * bh - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def _center_distance(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    center_a = (ax + aw / 2, ay + ah / 2)
    center_b = (bx + bw / 2, by + bh / 2)

    return math.hypot(
        center_a[0] - center_b[0],
        center_a[1] - center_b[1],
    )


def _match_score(
    track_box,
    detection_box,
    frame_width,
    frame_height,
    min_iou,
    max_center_distance_ratio,
):
    overlap = _iou(track_box, detection_box)

    frame_diagonal = math.hypot(frame_width, frame_height)
    if frame_diagonal <= 0:
        return None

    distance = _center_distance(track_box, detection_box)
    distance_ratio = distance / frame_diagonal

    if (
        overlap < min_iou
        and distance_ratio > max_center_distance_ratio
    ):
        return None

    proximity = max(
        0.0,
        1.0 - distance_ratio / max_center_distance_ratio,
    ) if max_center_distance_ratio > 0 else 0.0

    return overlap + (0.25 * proximity)


def track_faces(
    face_bounding_boxes_manifest,
    video_id,
    max_missed_frames=DEFAULT_MAX_MISSED_FRAMES,
    min_iou=DEFAULT_MIN_IOU,
    max_center_distance_ratio=DEFAULT_MAX_CENTER_DISTANCE_RATIO,
):

    try:
        UUID(str(video_id))
    except (TypeError, ValueError):
        raise FaceTrackingError("Invalid video ID.")

    manifest_path = Path(face_bounding_boxes_manifest)

    if not manifest_path.is_file():
        raise FaceTrackingError(
            f"Bounding-box manifest not found: {manifest_path}"
        )

    if not isinstance(max_missed_frames, int) or max_missed_frames < 0:
        raise FaceTrackingError(
            "max_missed_frames must be a non-negative integer."
        )

    if not 0 <= min_iou <= 1:
        raise FaceTrackingError("min_iou must be between 0 and 1.")

    if (
        not math.isfinite(max_center_distance_ratio)
        or max_center_distance_ratio <= 0
    ):
        raise FaceTrackingError(
            "max_center_distance_ratio must be greater than zero."
        )

    try:
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise FaceTrackingError(
            f"Could not read bounding-box manifest: {exc}"
        ) from exc

    frames = manifest.get("frames")

    if not isinstance(frames, list):
        raise FaceTrackingError(
            "Bounding-box manifest must contain a frames list."
        )

    active_tracks = {}
    completed_tracks = []
    output_frames = []

    next_track_id = 1
    invalid_detections = 0
    total_detections = 0

    for frame_position, frame_record in enumerate(frames):
        if not isinstance(frame_record, dict):
            output_frames.append({
                "frame_index": frame_position,
                "tracks": [],
            })
            continue

        frame_index = frame_record.get("frame_index", frame_position)

        if not isinstance(frame_index, int) or frame_index < 0:
            frame_index = frame_position

        frame_width = _finite_number(frame_record.get("frame_width"))
        frame_height = _finite_number(frame_record.get("frame_height"))

        dimensions = frame_record.get("dimensions")
        if isinstance(dimensions, dict):
            frame_width = frame_width or _finite_number(
                dimensions.get("width")
            )
            frame_height = frame_height or _finite_number(
                dimensions.get("height")
            )

        frame_width = frame_width or 1.0
        frame_height = frame_height or 1.0

        detections = []
        for face_index, face_record in enumerate(
            _get_face_records(frame_record)
        ):
            if not isinstance(face_record, dict):
                invalid_detections += 1
                continue

            bbox = _get_bbox(face_record)

            if bbox is None:
                invalid_detections += 1
                continue

            detections.append({
                "face_index": face_index,
                "bbox_xywh": [float(value) for value in bbox],
                "confidence": _finite_number(
                    face_record.get("confidence")
                ),
            })

        total_detections += len(detections)

        expired_ids = [
            track_id
            for track_id, track in active_tracks.items()
            if frame_index - track["last_frame_index"]
            > max_missed_frames + 1
        ]

        for track_id in expired_ids:
            completed_tracks.append(active_tracks.pop(track_id))

        candidates = []

        for track_id, track in active_tracks.items():
            for detection_index, detection in enumerate(detections):
                score = _match_score(
                    track["last_bbox"],
                    detection["bbox_xywh"],
                    frame_width,
                    frame_height,
                    min_iou,
                    max_center_distance_ratio,
                )

                if score is not None:
                    candidates.append(
                        (score, track_id, detection_index)
                    )

        candidates.sort(reverse=True)

        assigned_tracks = set()
        assigned_detections = set()
        frame_tracks = [None] * len(detections)

        for score, track_id, detection_index in candidates:
            if track_id in assigned_tracks:
                continue

            if detection_index in assigned_detections:
                continue

            track = active_tracks[track_id]
            detection = detections[detection_index]

            track["last_bbox"] = detection["bbox_xywh"]
            track["last_frame_index"] = frame_index
            track["detection_count"] += 1

            if detection["confidence"] is not None:
                track["confidences"].append(detection["confidence"])

            assigned_tracks.add(track_id)
            assigned_detections.add(detection_index)

            frame_tracks[detection_index] = {
                "track_id": track_id,
                "face_index": detection["face_index"],
                "bbox_xywh": detection["bbox_xywh"],
                "confidence": detection["confidence"],
                "match_score": round(score, 6),
            }

        for detection_index, detection in enumerate(detections):
            if detection_index in assigned_detections:
                continue

            track_id = f"face_{next_track_id:04d}"
            next_track_id += 1

            track = {
                "track_id": track_id,
                "first_frame_index": frame_index,
                "last_frame_index": frame_index,
                "last_bbox": detection["bbox_xywh"],
                "detection_count": 1,
                "confidences": (
                    [detection["confidence"]]
                    if detection["confidence"] is not None
                    else []
                ),
            }

            active_tracks[track_id] = track

            frame_tracks[detection_index] = {
                "track_id": track_id,
                "face_index": detection["face_index"],
                "bbox_xywh": detection["bbox_xywh"],
                "confidence": detection["confidence"],
                "match_score": None,
            }

        frame_output = {
            "frame_index": frame_index,
            "tracks": [
                record for record in frame_tracks if record is not None
            ],
        }

        for timestamp_key in ("timestamp", "timestamp_seconds"):
            if timestamp_key in frame_record:
                frame_output[timestamp_key] = frame_record[timestamp_key]

        output_frames.append(frame_output)

    completed_tracks.extend(active_tracks.values())

    track_summaries = []
    for track in completed_tracks:
        confidences = track["confidences"]

        track_summaries.append({
            "track_id": track["track_id"],
            "first_frame_index": track["first_frame_index"],
            "last_frame_index": track["last_frame_index"],
            "detection_count": track["detection_count"],
            "average_detection_confidence": (
                round(sum(confidences) / len(confidences), 6)
                if confidences else None
            ),
        })

    output_dir = face_tracking_output_dir / str(video_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "face_tracking.json"

    result = {
        "video_id": str(video_id),
        "tracker": "iou_centroid_greedy",
        "configuration": {
            "max_missed_frames": max_missed_frames,
            "min_iou": min_iou,
            "max_center_distance_ratio": max_center_distance_ratio,
        },
        "frames_analyzed": len(frames),
        "total_detections": total_detections,
        "invalid_detections": invalid_detections,
        "total_tracks": len(track_summaries),
        "tracks": track_summaries,
        "frames": output_frames,
    }

    try:
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
    except OSError as exc:
        raise FaceTrackingError(
            f"Could not write tracking manifest: {exc}"
        ) from exc

    return {
        "face_tracking_file": str(
            output_path.relative_to(project_root)
        ).replace("\\", "/"),
        "face_tracking_frames_analyzed": len(frames),
        "face_tracking_total_detections": total_detections,
        "face_tracking_total_tracks": len(track_summaries),
        "face_tracking_invalid_detections": invalid_detections,
        "face_tracking_status": "completed",
    }
