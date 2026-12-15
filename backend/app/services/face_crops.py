import json
import math
from pathlib import Path
from uuid import UUID
import cv2


project_root = Path(__file__).resolve().parents[3]
face_crop_output_dir = project_root / "storage" / "face_crops"

DEFAULT_PADDING_RATIO = 0.15
JPEG_QUALITY = 95


class FaceCropError(Exception):
    pass


def _finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(number):
        return None

    return number


def _get_bbox(face_record):

    for key in ("clipped_bbox_xywh", "bbox_xywh"):
        value = face_record.get(key)

        if isinstance(value, (list, tuple)) and len(value) == 4:
            numbers = [_finite_number(item) for item in value]
            if all(item is not None for item in numbers):
                x, y, width, height = numbers
                if width > 0 and height > 0:
                    return x, y, width, height

    value = face_record.get("bbox_xyxy")
    if isinstance(value, (list, tuple)) and len(value) == 4:
        numbers = [_finite_number(item) for item in value]
        if all(item is not None for item in numbers):
            x1, y1, x2, y2 = numbers
            if x2 > x1 and y2 > y1:
                return x1, y1, x2 - x1, y2 - y1

    raise FaceCropError("Face record has no valid supported bounding box.")


def extract_face_crop(image, bbox, padding_ratio=DEFAULT_PADDING_RATIO):
    if image is None or image.size == 0:
        raise FaceCropError("Source frame is empty.")

    if not isinstance(padding_ratio, (int, float)):
        raise FaceCropError("Padding ratio must be numeric.")

    if not math.isfinite(float(padding_ratio)) or padding_ratio < 0:
        raise FaceCropError("Padding ratio must be finite and non-negative.")

    x, y, width, height = bbox
    image_height, image_width = image.shape[:2]

    pad_x = width * float(padding_ratio)
    pad_y = height * float(padding_ratio)

    x1 = max(0, int(math.floor(x - pad_x)))
    y1 = max(0, int(math.floor(y - pad_y)))
    x2 = min(image_width, int(math.ceil(x + width + pad_x)))
    y2 = min(image_height, int(math.ceil(y + height + pad_y)))

    if x2 <= x1 or y2 <= y1:
        raise FaceCropError("Bounding box does not overlap the source frame.")

    crop = image[y1:y2, x1:x2].copy()

    if crop.size == 0:
        raise FaceCropError("Extracted face crop is empty.")

    return crop, [x1, y1, x2, y2]


def _get_face_records(frame_record):
    for key in ("faces", "bounding_boxes", "detections"):
        value = frame_record.get(key)
        if isinstance(value, list):
            return value
    return []


def _output_path(path):
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path)


def extract_face_crops(
    face_bounding_boxes_manifest,
    frames_directory,
    video_id,
    padding_ratio=DEFAULT_PADDING_RATIO,
):
    try:
        video_id = str(UUID(str(video_id)))
    except ValueError as exc:
        raise FaceCropError("Invalid video ID.") from exc

    manifest_path = Path(face_bounding_boxes_manifest)
    frames_directory = Path(frames_directory)

    if not manifest_path.is_file():
        raise FaceCropError(
            f"Bounding-box manifest not found: {manifest_path}"
        )

    if not frames_directory.is_dir():
        raise FaceCropError(
            f"Frames directory not found: {frames_directory}"
        )

    try:
        with manifest_path.open("r", encoding="utf-8") as file:
            source_manifest = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise FaceCropError(
            "Could not read the bounding-box manifest."
        ) from exc

    frames = source_manifest.get("frames")
    if not isinstance(frames, list):
        raise FaceCropError("Manifest must contain a frames list.")

    output_directory = face_crop_output_dir / video_id
    output_directory.mkdir(parents=True, exist_ok=True)

    records = []
    frames_analyzed = 0
    total_faces = 0
    extracted_faces = 0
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
        face_records = _get_face_records(frame_record)

        for face_index, face_record in enumerate(face_records):
            total_faces += 1

            if not isinstance(face_record, dict):
                invalid_faces += 1
                continue

            try:
                bbox = _get_bbox(face_record)
                crop, crop_coordinates = extract_face_crop(
                    image,
                    bbox,
                    padding_ratio=padding_ratio,
                )
            except (FaceCropError, cv2.error):
                invalid_faces += 1
                continue

            output_filename = (
                f"frame_{frame_index:06d}_face_{face_index:03d}.jpg"
            )
            output_path = output_directory / output_filename

            saved = cv2.imwrite(
                str(output_path),
                crop,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
            )

            if not saved:
                invalid_faces += 1
                continue

            extracted_faces += 1
            crop_height, crop_width = crop.shape[:2]

            record = {
                "frame_filename": safe_filename,
                "frame_index": frame_index,
                "face_index": face_index,
                "face_crop_filename": output_filename,
                "face_crop_path": _output_path(output_path),
                "crop_coordinates_xyxy": crop_coordinates,
                "crop_width": crop_width,
                "crop_height": crop_height,
                "original_bbox_xywh": [
                    round(float(value), 3) for value in bbox
                ],
                "padding_ratio": float(padding_ratio),
                "confidence": face_record.get("confidence"),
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

            records.append(record)

    output_manifest = {
        "video_id": video_id,
        "method": "bounding_box_crop_with_context_padding",
        "padding_ratio": float(padding_ratio),
        "frames_analyzed": frames_analyzed,
        "total_faces": total_faces,
        "extracted_faces": extracted_faces,
        "invalid_faces": invalid_faces,
        "face_crops": records,
    }

    output_manifest_path = output_directory / "face_crops.json"

    with output_manifest_path.open("w", encoding="utf-8") as file:
        json.dump(output_manifest, file, indent=2)

    return {
        "face_crops_file": _output_path(output_manifest_path),
        "face_crops_frames_analyzed": frames_analyzed,
        "face_crops_total_faces": total_faces,
        "face_crops_extracted": extracted_faces,
        "face_crops_invalid": invalid_faces,
        "face_crops_status": (
            "completed" if extracted_faces > 0 else "no_valid_faces"
        ),
    }
