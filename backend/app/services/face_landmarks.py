
import json
import math
from pathlib import Path
from uuid import UUID
import cv2


project_root = Path(__file__).resolve().parents[3]

face_landmark_output_dir = (
    project_root / "storage" / "face_landmarks"
)

landmark_names = [
    "right_eye",
    "left_eye",
    "nose_tip",
    "right_mouth_corner",
    "left_mouth_corner",
]


class FaceLandmarkError(Exception):
    """Raised when facial landmark processing fails."""

def _valid_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def process_landmark_points(
    landmarks,
    image_width,
    image_height,
):

    if not isinstance(landmarks, dict):
        return None

    if image_width <= 0 or image_height <= 0:
        return None

    processed = {}

    for name in landmark_names:
        point = landmarks.get(name)

        if not isinstance(point, (list, tuple)) or len(point) != 2:
            return None

        x, y = point

        if not _valid_number(x) or not _valid_number(y):
            return None

        x = float(x)
        y = float(y)

        processed[name] = {
            "pixel": [
                round(x, 3),
                round(y, 3),
            ],
            "normalized": [
                round(x / image_width, 6),
                round(y / image_height, 6),
            ],
            "inside_image": (
                0 <= x < image_width
                and 0 <= y < image_height
            ),
        }

    return processed


def extract_face_landmarks(
    face_detection_manifest: Path,
    frames_directory: Path,
    video_id: UUID,
):

    face_detection_manifest = Path(face_detection_manifest)
    frames_directory = Path(frames_directory)

    if not face_detection_manifest.is_file():
        raise FaceLandmarkError(
            "Face detection manifest does not exist."
        )

    if not frames_directory.is_dir():
        raise FaceLandmarkError(
            "Extracted frames directory does not exist."
        )

    try:
        with face_detection_manifest.open(
            "r",
            encoding="utf-8",
        ) as file:
            source_manifest = json.load(file)

    except (OSError, json.JSONDecodeError) as exc:
        raise FaceLandmarkError(
            f"Could not read face detection manifest: {exc}"
        ) from exc

    frames = source_manifest.get("frames")

    if not isinstance(frames, list):
        raise FaceLandmarkError(
            "Face detection manifest has no valid frames list."
        )

    output_dir = face_landmark_output_dir / str(video_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "facial_landmarks.json"

    output_frames = []
    total_faces = 0
    invalid_landmarks = 0
    outside_image_points = 0

    try:
        for frame_record in frames:
            filename = frame_record.get("frame_filename")

            if (
                not isinstance(filename, str)
                or Path(filename).name != filename
            ):
                raise FaceLandmarkError(
                    "Invalid frame filename in detection manifest."
                )

            frame_path = frames_directory / filename
            image = cv2.imread(str(frame_path))

            if image is None:
                raise FaceLandmarkError(
                    f"Could not read frame: {filename}"
                )

            image_height, image_width = image.shape[:2]
            del image

            detections = frame_record.get("detections", [])

            if not isinstance(detections, list):
                raise FaceLandmarkError(
                    f"Invalid detections list in {filename}."
                )

            frame_faces = []

            for detection_index, detection in enumerate(detections):
                if not isinstance(detection, dict):
                    invalid_landmarks += 1
                    continue

                landmarks = process_landmark_points(
                    detection.get("landmarks"),
                    image_width,
                    image_height,
                )

                if landmarks is None:
                    invalid_landmarks += 1
                    continue

                for point in landmarks.values():
                    if not point["inside_image"]:
                        outside_image_points += 1

                frame_faces.append({
                    "detection_index": detection_index,
                    "confidence": detection.get("confidence"),
                    "landmarks": landmarks,
                })

                total_faces += 1

            output_frames.append({
                "frame_filename": filename,
                "image_width": image_width,
                "image_height": image_height,
                "face_count": len(frame_faces),
                "faces": frame_faces,
            })

        output_manifest = {
            "video_id": str(video_id),
            "source_model": source_manifest.get("model"),
            "landmark_count_per_face": len(landmark_names),
            "landmark_names": landmark_names,
            "coordinate_system": {
                "pixel": "image-relative pixel coordinates",
                "normalized": "image-relative coordinates from 0 to 1",
            },
            "frames_analyzed": len(output_frames),
            "total_faces_with_landmarks": total_faces,
            "invalid_landmarks": invalid_landmarks,
            "landmark_points_outside_image": outside_image_points,
            "frames": output_frames,
        }

        with output_file.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(output_manifest, file, indent=2)

    except Exception:
        if output_file.exists():
            output_file.unlink()
        raise

    try:
        output_path = str(
            output_file.relative_to(project_root)
        )
    except ValueError:
        output_path = str(output_file)

    return {
        "face_landmarks_file": output_path,
        "face_landmarks_frames_analyzed": len(output_frames),
        "face_landmarks_total_faces": total_faces,
        "face_landmarks_invalid": invalid_landmarks,
        "face_landmarks_outside_image": outside_image_points,
        "face_landmarks_status": "completed",
    }
