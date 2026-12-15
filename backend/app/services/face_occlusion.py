
import json
import math
from pathlib import Path
from uuid import UUID

project_root = Path(__file__).resolve().parents[3]
FACE_OCCLUSION_OUTPUT_DIR = project_root / "storage" / "face_occlusion"

EXPECTED_LANDMARKS = (
    "right_eye",
    "left_eye",
    "nose_tip",
    "right_mouth_corner",
    "left_mouth_corner",
)


class FaceOcclusionError(Exception):
    """Raised when face visibility analysis cannot be completed."""


def _read_json(path, description):
    path = Path(path)

    if not path.is_file():
        raise FaceOcclusionError(
            f"{description} not found: {path}"
        )

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise FaceOcclusionError(
            f"Could not read {description}: {exc}"
        ) from exc


def _finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    return number if math.isfinite(number) else None


def _get_landmark_records(frame):
    for key in ("faces", "detections", "landmarks"):
        records = frame.get(key)

        if isinstance(records, list):
            return records

    return []


def _get_landmark_map(landmark_record):
    points = landmark_record.get("landmarks")

    if not isinstance(points, dict):
        points = landmark_record.get("points")

    if not isinstance(points, dict):
        return {}

    return points


def _landmark_is_inside(point):
    if not isinstance(point, dict):
        return None

     Use the explicit flag produced by Phase 3.3 when available.
    if isinstance(point.get("inside_image"), bool):
        return point["inside_image"]

    x = _finite_number(
        point.get("pixel_x", point.get("x"))
    )
    y = _finite_number(
        point.get("pixel_y", point.get("y"))
    )

    width = _finite_number(point.get("image_width"))
    height = _finite_number(point.get("image_height"))

    if None in (x, y, width, height):
        return None

    return 0 <= x < width and 0 <= y < height


def _index_landmarks(landmark_manifest):
    frames = landmark_manifest.get("frames")

    if not isinstance(frames, list):
        raise FaceOcclusionError(
            "Landmark manifest must contain a frames list."
        )

    indexed = {}

    for position, frame in enumerate(frames):
        if not isinstance(frame, dict):
            continue

        frame_index = frame.get("frame_index", position)

        if not isinstance(frame_index, int):
            continue

        for face_position, record in enumerate(
            _get_landmark_records(frame)
        ):
            if not isinstance(record, dict):
                continue

            face_index = record.get("face_index", face_position)

            if not isinstance(face_index, int):
                continue

            indexed[(frame_index, face_index)] = record

    return indexed


def _bbox_clipped(face):
    # Phase 3.2 records whether the original bounding box was clipped.
    for key in ("was_clipped", "bbox_was_clipped"):
        value = face.get(key)

        if isinstance(value, bool):
            return value

    return None


def _analyse_face(face, landmark_record):
    indicators = []
    landmark_results = {}

    clipped = _bbox_clipped(face)

    if clipped is True:
        indicators.append("bounding_box_clipped_at_image_boundary")

    points = (
        _get_landmark_map(landmark_record)
        if landmark_record is not None
        else {}
    )

    inside_count = 0
    outside_count = 0
    unknown_count = 0

    for name in EXPECTED_LANDMARKS:
        point = points.get(name)

        if point is None:
            landmark_results[name] = "missing"
            unknown_count += 1
            continue

        inside = _landmark_is_inside(point)

        if inside is True:
            landmark_results[name] = "inside_image"
            inside_count += 1
        elif inside is False:
            landmark_results[name] = "outside_image"
            outside_count += 1
        else:
            landmark_results[name] = "visibility_unknown"
            unknown_count += 1

    if outside_count:
        indicators.append("landmarks_outside_image")

    if unknown_count and landmark_record is not None:
        indicators.append("incomplete_landmark_information")

    if landmark_record is None:
        visibility_status = "unknown"
        assessment = "insufficient_landmark_information"
    elif clipped or outside_count:
        visibility_status = "possible_partial_obstruction"
        assessment = "possible"
    elif inside_count == len(EXPECTED_LANDMARKS):
        visibility_status = "no_obstruction_indicator"
        assessment = "no_indicator_detected"
    else:
        visibility_status = "uncertain"
        assessment = "uncertain"

    return {
        "visibility_status": visibility_status,
        "obstruction_assessment": assessment,
        "obstruction_indicators": indicators,
        "landmark_visibility": landmark_results,
        "landmarks_inside_image": inside_count,
        "landmarks_outside_image": outside_count,
        "landmarks_unknown_or_missing": unknown_count,
        "landmark_record_available": landmark_record is not None,
        "bbox_clipped": clipped,
    }


def process_face_occlusion(
    multiple_faces_manifest,
    face_landmarks_manifest,
    video_id,
):
    """Annotate tracked faces with observable visibility indicators."""

    try:
        UUID(str(video_id))
    except (TypeError, ValueError):
        raise FaceOcclusionError("Invalid video ID.")

    multiple_data = _read_json(
        multiple_faces_manifest,
        "Multiple-faces manifest",
    )

    landmark_data = _read_json(
        face_landmarks_manifest,
        "Facial-landmarks manifest",
    )

    frames = multiple_data.get("frames")

    if not isinstance(frames, list):
        raise FaceOcclusionError(
            "Multiple-faces manifest must contain a frames list."
        )

    landmark_index = _index_landmarks(landmark_data)

    output_frames = []
    total_faces = 0
    possible_obstructions = 0
    unknown_visibility = 0
    missing_landmark_records = 0

    for position, frame in enumerate(frames):
        if not isinstance(frame, dict):
            continue

        frame_index = frame.get("frame_index", position)

        if not isinstance(frame_index, int):
            frame_index = position

        faces = frame.get("faces", [])

        if not isinstance(faces, list):
            faces = []

        output_faces = []

        for face_position, face in enumerate(faces):
            if not isinstance(face, dict):
                continue

            face_index = face.get("face_index", face_position)

            if not isinstance(face_index, int):
                face_index = face_position

            landmark_record = landmark_index.get(
                (frame_index, face_index)
            )

            analysis = _analyse_face(face, landmark_record)

            if landmark_record is None:
                missing_landmark_records += 1

            if analysis["visibility_status"] == (
                "possible_partial_obstruction"
            ):
                possible_obstructions += 1

            if analysis["visibility_status"] in ("unknown", "uncertain"):
                unknown_visibility += 1

            output_faces.append({
                **face,
                **analysis,
            })

            total_faces += 1

        output_frames.append({
            "frame_index": frame_index,
            "timestamp_seconds": frame.get("timestamp_seconds"),
            "face_count": len(output_faces),
            "faces": output_faces,
        })

    output_dir = FACE_OCCLUSION_OUTPUT_DIR / str(video_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "face_occlusion.json"

    result = {
        "video_id": str(video_id),
        "method": "bounding_box_and_five_point_landmark_indicators",
        "frames_analyzed": len(output_frames),
        "total_faces_analyzed": total_faces,
        "possible_partial_obstructions": possible_obstructions,
        "unknown_or_uncertain_visibility": unknown_visibility,
        "missing_landmark_records": missing_landmark_records,
        "frames": output_frames,
        "limitation": (
            "These indicators do not confirm physical occlusion. "
            "Five-point landmarks cannot reliably identify every "
            "object or region obscuring a face."
        ),
    }

    try:
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=2)
    except OSError as exc:
        raise FaceOcclusionError(
            f"Could not write face visibility manifest: {exc}"
        ) from exc

    try:
        relative_path = str(
            output_path.relative_to(project_root)
        ).replace("\\", "/")
    except ValueError:
        relative_path = str(output_path)

    return {
        "face_occlusion_file": relative_path,
        "face_occlusion_frames_analyzed": len(output_frames),
        "face_occlusion_faces_analyzed": total_faces,
        "face_occlusion_possible_obstructions": possible_obstructions,
        "face_occlusion_unknown": unknown_visibility,
        "face_occlusion_status": "completed",
    }
