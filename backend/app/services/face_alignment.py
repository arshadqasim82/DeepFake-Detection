
import json
import math
from pathlib import Path
from uuid import UUID
import cv2
import numpy as np


project_root = Path(__file__).resolve().parents[3]
face_alignment_output_dir = project_root / "storage" / "face_alignments"

OUTPUT_SIZE = 112
REFERENCE_POINTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

LANDMARK_NAMES = [
    "right_eye",
    "left_eye",
    "nose_tip",
    "right_mouth_corner",
    "left_mouth_corner",
]


class FaceAlignmentError(Exception):
    pass


def _point_xy(point, name):
    if isinstance(point, (list, tuple)) and len(point) >= 2:
        x, y = point[0], point[1]
    elif isinstance(point, dict):
        if "x" in point and "y" in point:
            x, y = point["x"], point["y"]
        elif "pixel_x" in point and "pixel_y" in point:
            x, y = point["pixel_x"], point["pixel_y"]
        elif "pixel" in point:
            coordinates = point["pixel"]
            if not isinstance(coordinates, (list, tuple)) or len(coordinates) < 2:
                raise FaceAlignmentError(
                    f"Landmark '{name}' has invalid pixel coordinates."
                )
            x, y = coordinates[:2]
        elif "pixel_coordinates" in point:
            coords = point["pixel_coordinates"]
            x, y = coords[0], coords[1]
        else:
            raise FaceAlignmentError(
                f"Landmark '{name}' has no supported pixel coordinates."
            )
    else:
        raise FaceAlignmentError(
            f"Landmark '{name}' has an unsupported format."
        )

    try:
        x, y = float(x), float(y)
    except (TypeError, ValueError):
        raise FaceAlignmentError(
            f"Landmark '{name}' coordinates must be numeric."
        )

    if not math.isfinite(x) or not math.isfinite(y):
        raise FaceAlignmentError(
            f"Landmark '{name}' coordinates must be finite."
        )

    return [x, y]


def get_landmark_array(landmarks):
    if not isinstance(landmarks, dict):
        raise FaceAlignmentError("Face landmarks must be an object.")

    points = []
    for name in LANDMARK_NAMES:
        if name not in landmarks:
            raise FaceAlignmentError(f"Missing landmark: {name}")
        points.append(_point_xy(landmarks[name], name))

    points = np.asarray(points, dtype=np.float32)

    if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
        raise FaceAlignmentError("Landmark points are degenerate.")

    return points


def _output_path(path):
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path)


def align_face(image, landmarks):
    if image is None or image.size == 0:
        raise FaceAlignmentError("Source frame is empty.")

    source_points = get_landmark_array(landmarks)

    matrix, inliers = cv2.estimateAffinePartial2D(
        source_points,
        REFERENCE_POINTS,
        method=cv2.LMEDS,
    )

    if matrix is None or not np.isfinite(matrix).all():
        raise FaceAlignmentError("Could not calculate a valid alignment.")

    aligned = cv2.warpAffine(
        image,
        matrix,
        (OUTPUT_SIZE, OUTPUT_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    if aligned is None or aligned.size == 0:
        raise FaceAlignmentError("OpenCV failed to produce an aligned face.")

    return aligned, matrix


def align_faces_from_manifest(
    face_landmarks_manifest,
    frames_directory,
    video_id,
):
    try:
        video_id = str(UUID(str(video_id)))
    except ValueError as exc:
        raise FaceAlignmentError("Invalid video ID.") from exc

    manifest_path = Path(face_landmarks_manifest)
    frames_directory = Path(frames_directory)

    if not manifest_path.is_file():
        raise FaceAlignmentError(
            f"Landmark manifest not found: {manifest_path}"
        )

    if not frames_directory.is_dir():
        raise FaceAlignmentError(
            f"Frames directory not found: {frames_directory}"
        )

    try:
        with manifest_path.open("r", encoding="utf-8") as file:
            source_manifest = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise FaceAlignmentError(
            "Could not read the facial landmarks manifest."
        ) from exc

    frames = source_manifest.get("frames")
    if not isinstance(frames, list):
        raise FaceAlignmentError("Manifest must contain a frames list.")

    output_directory = face_alignment_output_dir / video_id
    output_directory.mkdir(parents=True, exist_ok=True)

    aligned_records = []
    frames_analyzed = 0
    total_faces = 0
    aligned_faces = 0
    invalid_faces = 0

    for frame_index, frame_record in enumerate(frames):
        if not isinstance(frame_record, dict):
            continue

        frame_filename = frame_record.get("frame_filename")
        if not isinstance(frame_filename, str) or not frame_filename:
            continue

        safe_filename = Path(frame_filename).name
        if safe_filename != frame_filename:
            continue

        frame_path = frames_directory / safe_filename
        image = cv2.imread(str(frame_path))

        if image is None:
            continue

        frames_analyzed += 1
        face_records = frame_record.get(
            "faces",
            frame_record.get("detections", []),
        )

        if not isinstance(face_records, list):
            continue

        for face_index, face_record in enumerate(face_records):
            total_faces += 1

            if not isinstance(face_record, dict):
                invalid_faces += 1
                continue

            landmarks = face_record.get("landmarks")

            try:
                aligned_image, matrix = align_face(image, landmarks)
            except (FaceAlignmentError, cv2.error):
                invalid_faces += 1
                continue

            output_filename = (
                f"frame_{frame_index:06d}_face_{face_index:03d}.jpg"
            )
            output_path = output_directory / output_filename

            if not cv2.imwrite(str(output_path), aligned_image):
                invalid_faces += 1
                continue

            aligned_faces += 1

            record = {
                "frame_filename": safe_filename,
                "frame_index": frame_index,
                "face_index": face_index,
                "aligned_face_filename": output_filename,
                "aligned_face_path": _output_path(output_path),
                "output_width": OUTPUT_SIZE,
                "output_height": OUTPUT_SIZE,
                "confidence": face_record.get("confidence"),
                "alignment_matrix": [
                    [round(float(value), 8) for value in row]
                    for row in matrix
                ],
            }

            for timestamp_key in (
                "timestamp_seconds",
                "timestamp",
                "time_seconds",
            ):
                if timestamp_key in frame_record:
                    record["timestamp_seconds"] = frame_record[
                        timestamp_key
                    ]
                    break

            aligned_records.append(record)

    output_manifest = {
        "video_id": video_id,
        "method": "five_point_similarity_transform",
        "output_size": [OUTPUT_SIZE, OUTPUT_SIZE],
        "source_landmarks_manifest": str(manifest_path),
        "frames_analyzed": frames_analyzed,
        "total_faces": total_faces,
        "aligned_faces": aligned_faces,
        "invalid_faces": invalid_faces,
        "aligned_faces_manifest": aligned_records,
    }

    output_manifest_path = output_directory / "face_alignment.json"

    with output_manifest_path.open("w", encoding="utf-8") as file:
        json.dump(output_manifest, file, indent=2)

    return {
        "face_alignment_file": _output_path(output_manifest_path),
        "face_alignment_frames_analyzed": frames_analyzed,
        "face_alignment_total_faces": total_faces,
        "face_alignment_aligned_faces": aligned_faces,
        "face_alignment_invalid": invalid_faces,
        "face_alignment_status": (
            "completed" if aligned_faces > 0 else "no_valid_faces"
        ),
    }
