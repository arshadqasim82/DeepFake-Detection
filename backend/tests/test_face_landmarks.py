
import json
from uuid import uuid4
import cv2
import numpy as np
import pytest
from app.services import face_landmarks as service

def sample_landmarks():
    return {
        "right_eye": [30, 30],
        "left_eye": [70, 30],
        "nose_tip": [50, 50],
        "right_mouth_corner": [35, 70],
        "left_mouth_corner": [65, 70],
    }

def test_process_landmarks():
    result = service.process_landmark_points(
        sample_landmarks(),
        image_width=100,
        image_height=100,
    )

    assert result is not None
    assert result["right_eye"]["pixel"] == [30, 30]
    assert result["right_eye"]["normalized"] == [0.3, 0.3]
    assert result["right_eye"]["inside_image"] is True


def test_landmark_outside_image_is_preserved():
    landmarks = sample_landmarks()
    landmarks["right_eye"] = [-5, 30]
    result = service.process_landmark_points(
        landmarks,
        image_width=100,
        image_height=100,
    )

    assert result is not None
    assert result["right_eye"]["pixel"] == [-5, 30]
    assert result["right_eye"]["inside_image"] is False


def test_missing_landmark_is_rejected():
    landmarks = sample_landmarks()
    del landmarks["nose_tip"]
    result = service.process_landmark_points(
        landmarks,
        image_width=100,
        image_height=100,
    )

    assert result is None


def test_invalid_landmark_is_rejected():
    landmarks = sample_landmarks()
    landmarks["left_eye"] = [float("nan"), 20]

    result = service.process_landmark_points(
        landmarks,
        image_width=100,
        image_height=100,
    )

    assert result is None


def test_extract_face_landmarks(tmp_path, monkeypatch):
    video_id = uuid4()

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()

    image = np.zeros((100, 100, 3), dtype=np.uint8)

    assert cv2.imwrite(
        str(frames_dir / "frame_000000.jpg"),
        image,
    )

    source_manifest = {
        "model": "YuNet",
        "frames": [
            {
                "frame_filename": "frame_000000.jpg",
                "face_count": 1,
                "detections": [
                    {
                        "bbox_xywh": [20, 20, 60, 60],
                        "confidence": 0.95,
                        "landmarks": sample_landmarks(),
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
        "face_landmark_output_dir",
        output_root,
    )

    result = service.extract_face_landmarks(
        manifest_path,
        frames_dir,
        video_id,
    )

    assert result["face_landmarks_status"] == "completed"
    assert result["face_landmarks_total_faces"] == 1
    assert result["face_landmarks_invalid"] == 0

    output_file = (
        output_root
        / str(video_id)
        / "facial_landmarks.json"
    )

    assert output_file.is_file()

    output = json.loads(
        output_file.read_text(encoding="utf-8")
    )

    face = output["frames"][0]["faces"][0]

    assert len(face["landmarks"]) == 5
    assert face["landmarks"]["nose_tip"]["pixel"] == [50, 50]


def test_missing_manifest_fails(tmp_path):
    with pytest.raises(service.FaceLandmarkError):
        service.extract_face_landmarks(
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
        "face_landmark_output_dir",
        tmp_path / "output",
    )

    with pytest.raises(service.FaceLandmarkError):
        service.extract_face_landmarks(
            manifest_path,
            frames_dir,
            video_id,
        )
