import json
from uuid import uuid4
import cv2
import numpy as np
import pytest
from app.services import face_bounding_boxes as service


def test_convert_bbox_normal_coordinates():
    result = service.convert_bbox(
        [10, 20, 30, 40],
        image_width=100,
        image_height=100,
    )

    assert result is not None
    assert result["bbox_xyxy"] == [10, 20, 40, 60]
    assert result["bbox_normalized_xyxy"] == [
        0.1, 0.2, 0.4, 0.6
    ]
    assert result["was_clipped"] is False


def test_convert_bbox_clips_negative_coordinates():
    result = service.convert_bbox(
        [-5, 10, 25, 30],
        image_width=100,
        image_height=100,
    )

    assert result is not None
    assert result["bbox_xyxy"] == [0, 10, 20, 40]
    assert result["was_clipped"] is True


def test_convert_bbox_rejects_invalid_values():
    assert service.convert_bbox(
        [1, 2, 0, 10], 100, 100
    ) is None

    assert service.convert_bbox(
        [1, 2, float("nan"), 10], 100, 100
    ) is None

    assert service.convert_bbox(
        [200, 200, 10, 10], 100, 100
    ) is None


def test_identify_face_bounding_boxes(tmp_path, monkeypatch):
    video_id = uuid4()

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    assert cv2.imwrite(
        str(frames_dir / "frame_000000.jpg"),
        image,
    )

    source_manifest = {
        "video_id": str(video_id),
        "model": "YuNet",
        "frames": [
            {
                "frame_filename": "frame_000000.jpg",
                "face_count": 1,
                "detections": [
                    {
                        "bbox_xywh": [-5, 10, 25, 30],
                        "confidence": 0.91,
                    }
                ],
            }
        ],
    }

    manifest_path = tmp_path / "face_detections.json"
    manifest_path.write_text(
        json.dumps(source_manifest),
        encoding="utf-8",
    )

    output_root = tmp_path / "output"
    monkeypatch.setattr(
        service,
        "face_bounding_box_output_dir",
        output_root,
    )

    result = service.identify_face_bounding_boxes(
        manifest_path,
        frames_dir,
        video_id,
    )

    output_path = output_root / str(video_id) / (
        "face_bounding_boxes.json"
    )

    assert output_path.is_file()
    assert result["face_bounding_boxes_total"] == 1
    assert result["face_bounding_boxes_clipped"] == 1
    assert result["face_bounding_boxes_invalid"] == 0

    output = json.loads(output_path.read_text(encoding="utf-8"))
    box = output["frames"][0]["bounding_boxes"][0]

    assert box["bbox_xyxy"] == [0, 10, 20, 40]
    assert box["confidence"] == 0.91


def test_missing_detection_manifest_fails(tmp_path):
    with pytest.raises(service.FaceBoundingBoxError):
        service.identify_face_bounding_boxes(
            tmp_path / "missing.json",
            tmp_path,
            uuid4(),
        )


def test_missing_frame_fails(tmp_path, monkeypatch):
    video_id = uuid4()

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps({
            "model": "YuNet",
            "frames": [{
                "frame_filename": "missing.jpg",
                "detections": [],
            }],
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        service,
        "face_bounding_box_output_dir",
        tmp_path / "output",
    )

    with pytest.raises(service.FaceBoundingBoxError):
        service.identify_face_bounding_boxes(
            manifest_path,
            frames_dir,
            video_id,
        )
