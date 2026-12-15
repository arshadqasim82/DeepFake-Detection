
import json
import math
from pathlib import Path
from uuid import UUID
import cv2


project_root = Path(__file__).resolve().parents[3]

face_bounding_box_output_dir = (
    project_root / "storage" / "face_bounding_boxes"
)


class FaceBoundingBoxError(Exception):
    """Raised when facial bounding boxes cannot be processed."""


def _valid_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def convert_bbox(bbox_xywh, image_width, image_height):
    if not isinstance(bbox_xywh, list) or len(bbox_xywh) != 4:
        return None

    if not all(_valid_number(value) for value in bbox_xywh):
        return None

    x, y, width, height = map(float, bbox_xywh)

    if width <= 0 or height <= 0:
        return None

    original_x2 = x + width
    original_y2 = y + height

    x1 = max(0.0, min(x, float(image_width)))
    y1 = max(0.0, min(y, float(image_height)))
    x2 = max(0.0, min(original_x2, float(image_width)))
    y2 = max(0.0, min(original_y2, float(image_height)))

    if x2 <= x1 or y2 <= y1:
        return None

    clipped = (
        x1 != x
        or y1 != y
        or x2 != original_x2
        or y2 != original_y2
    )

    return {
        "bbox_xywh_original": [
            round(x, 3),
            round(y, 3),
            round(width, 3),
            round(height, 3),
        ],
        "bbox_xyxy": [
            round(x1, 3),
            round(y1, 3),
            round(x2, 3),
            round(y2, 3),
        ],
        "bbox_xywh_clipped": [
            round(x1, 3),
            round(y1, 3),
            round(x2 - x1, 3),
            round(y2 - y1, 3),
        ],
        "bbox_normalized_xyxy": [
            round(x1 / image_width, 6),
            round(y1 / image_height, 6),
            round(x2 / image_width, 6),
            round(y2 / image_height, 6),
        ],
        "was_clipped": clipped,
    }


def identify_face_bounding_boxes(
    face_detection_manifest: Path,
    frames_directory: Path,
    video_id: UUID,
):
    face_detection_manifest = Path(face_detection_manifest)
    frames_directory = Path(frames_directory)

    if not face_detection_manifest.is_file():
        raise FaceBoundingBoxError(
            "Face detection manifest does not exist."
        )

    if not frames_directory.is_dir():
        raise FaceBoundingBoxError(
            "Extracted frames directory does not exist."
        )

    try:
        with face_detection_manifest.open(
            "r", encoding="utf-8"
        ) as file:
            source_manifest = json.load(file)
    except (json.JSONDecodeError, OSError) as exc:
        raise FaceBoundingBoxError(
            f"Could not read face detection manifest: {exc}"
        ) from exc

    frames = source_manifest.get("frames")

    if not isinstance(frames, list):
        raise FaceBoundingBoxError(
            "Face detection manifest has no valid frames list."
        )

    output_dir = face_bounding_box_output_dir / str(video_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "face_bounding_boxes.json"

    total_boxes = 0
    clipped_boxes = 0
    invalid_boxes = 0
    frames_processed = 0
    output_frames = []

    try:
        for frame_record in frames:
            filename = frame_record.get("frame_filename")

            if not isinstance(filename, str):
                raise FaceBoundingBoxError(
                    "A frame record has an invalid filename."
                )

            if Path(filename).name != filename:
                raise FaceBoundingBoxError(
                    f"Invalid frame filename: {filename}"
                )

            frame_path = frames_directory / filename
            image = cv2.imread(str(frame_path))

            if image is None:
                raise FaceBoundingBoxError(
                    f"Could not read extracted frame: {filename}"
                )

            image_height, image_width = image.shape[:2]
            del image

            detections = frame_record.get("detections", [])

            if not isinstance(detections, list):
                raise FaceBoundingBoxError(
                    f"Invalid detections list in {filename}."
                )

            frame_boxes = []

            for detection_index, detection in enumerate(detections):
                if not isinstance(detection, dict):
                    invalid_boxes += 1
                    continue

                converted = convert_bbox(
                    detection.get("bbox_xywh"),
                    image_width,
                    image_height,
                )

                if converted is None:
                    invalid_boxes += 1
                    continue

                confidence = detection.get("confidence")

                if not _valid_number(confidence):
                    invalid_boxes += 1
                    continue

                if not 0 <= confidence <= 1:
                    invalid_boxes += 1
                    continue

                if converted["was_clipped"]:
                    clipped_boxes += 1

                frame_boxes.append({
                    "detection_index": detection_index,
                    **converted,
                    "confidence": round(float(confidence), 6),
                })

                total_boxes += 1

            output_frames.append({
                "frame_filename": filename,
                "image_width": image_width,
                "image_height": image_height,
                "face_count": len(frame_boxes),
                "bounding_boxes": frame_boxes,
            })

            frames_processed += 1

        output_manifest = {
            "video_id": str(video_id),
            "source_model": source_manifest.get("model"),
            "coordinate_format": {
                "pixel": "xyxy",
                "normalized": "xyxy",
                "normalized_range": [0, 1],
            },
            "frames_analyzed": frames_processed,
            "total_bounding_boxes": total_boxes,
            "clipped_bounding_boxes": clipped_boxes,
            "invalid_bounding_boxes": invalid_boxes,
            "frames": output_frames,
        }

        with output_file.open("w", encoding="utf-8") as file:
            json.dump(output_manifest, file, indent=2)

    except Exception:
        if output_file.exists():
            output_file.unlink()
        raise

    try:
        relative_path = output_file.relative_to(project_root)
        output_path = str(relative_path)
    except ValueError:
        output_path = str(output_file)

    return {
        "face_bounding_boxes_file": output_path,
        "face_bounding_boxes_frames_analyzed": frames_processed,
        "face_bounding_boxes_total": total_boxes,
        "face_bounding_boxes_clipped": clipped_boxes,
        "face_bounding_boxes_invalid": invalid_boxes,
        "face_bounding_boxes_status": "completed",
    }
