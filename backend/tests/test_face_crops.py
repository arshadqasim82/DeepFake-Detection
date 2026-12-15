import json
import cv2
import numpy as np
import pytest

from app.services import face_crops as service


def test_extract_face_crop_returns_expected_dimensions():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    crop, coordinates = service.extract_face_crop(
        image,
        (20, 20, 40, 40),
        padding_ratio=0.15,
    )

    assert crop.shape[:2] == (52, 52)
    assert coordinates == [14, 14, 66, 66]


def test_extract_face_crop_clips_to_image_boundaries():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    crop, coordinates = service.extract_face_crop(
        image,
        (-5, 10, 30, 40),
        padding_ratio=0.15,
    )

    assert coordinates[0] == 0
    assert coordinates[1] >= 0
    assert coordinates[2] <= 100
    assert coordinates[3] <= 100
    assert crop.size > 0


def test_extract_face_crop_rejects_invalid_box():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(service.FaceCropError):
        service.extract_face_crop(image, (10, 10, 0, 20))


def test_extract_face_crop_rejects_invalid_padding():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(service.FaceCropError):
        service.extract_face_crop(
            image,
            (10, 10, 20, 20),
            padding_ratio=-0.1,
        )


def test_get_bbox_supports_xywh_and_xyxy():
    assert service._get_bbox({
        "bbox_xywh": [10, 20, 30, 40]
    }) == (10, 20, 30, 40)

    assert service._get_bbox({
        "bbox_xyxy": [10, 20, 40, 60]
    }) == (10, 20, 30, 40)


def test_manifest_integration(tmp_path, monkeypatch):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    assert cv2.imwrite(
        str(frames_dir / "frame_000000.jpg"),
        image,
    )

    manifest = {
        "frames": [
            {
                "frame_filename": "frame_000000.jpg",
                "timestamp_seconds": 0.0,
                "bounding_boxes": [
                    {
                        "bbox_xywh": [20, 20, 40, 40],
                        "confidence": 0.95,
                    }
                ],
            }
        ]
    }

    manifest_path = tmp_path / "boxes.json"
    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        service,
        "face_crop_output_dir",
        tmp_path / "output",
    )

    result = service.extract_face_crops(
        face_bounding_boxes_manifest=manifest_path,
        frames_directory=frames_dir,
        video_id="c656347d-1bb0-4c79-9923-8ab99819cd2b",
    )

    assert result["face_crops_status"] == "completed"
    assert result["face_crops_extracted"] == 1

    output_directory = (
        tmp_path
        / "output"
        / "c656347d-1bb0-4c79-9923-8ab99819cd2b"
    )

    output_manifest = output_directory / "face_crops.json"
    assert output_manifest.is_file()

    data = json.loads(
        output_manifest.read_text(encoding="utf-8")
    )

    assert len(data["face_crops"]) == 1

    crop_path = (
        output_directory
        / data["face_crops"][0]["face_crop_filename"]
    )
    crop = cv2.imread(str(crop_path))

    assert crop is not None
    assert crop.size > 0


def test_empty_manifest_reports_no_valid_faces(tmp_path, monkeypatch):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    assert cv2.imwrite(
        str(frames_dir / "frame_000000.jpg"),
        image,
    )

    manifest_path = tmp_path / "boxes.json"
    manifest_path.write_text(
        json.dumps({
            "frames": [
                {
                    "frame_filename": "frame_000000.jpg",
                    "bounding_boxes": [],
                }
            ]
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        service,
        "face_crop_output_dir",
        tmp_path / "output",
    )

    result = service.extract_face_crops(
        face_bounding_boxes_manifest=manifest_path,
        frames_directory=frames_dir,
        video_id="c656347d-1bb0-4c79-9923-8ab99819cd2b",
    )

    assert result["face_crops_status"] == "no_valid_faces"
    assert result["face_crops_extracted"] == 0
