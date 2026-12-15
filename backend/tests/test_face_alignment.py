import json
import cv2
import numpy as np
import pytest
from app.services import face_alignment as service


def make_landmarks():
    return {
        "right_eye": {"x": 38, "y": 40},
        "left_eye": {"x": 78, "y": 42},
        "nose_tip": {"x": 58, "y": 65},
        "right_mouth_corner": {"x": 43, "y": 88},
        "left_mouth_corner": {"x": 73, "y": 88},
    }


def test_align_face_returns_112_square_image():
    image = np.zeros((160, 160, 3), dtype=np.uint8)

    aligned, matrix = service.align_face(image, make_landmarks())

    assert aligned.shape == (112, 112, 3)
    assert matrix.shape == (2, 3)
    assert np.isfinite(matrix).all()


def test_align_face_accepts_pixel_landmarks():
    image = np.zeros((160, 160, 3), dtype=np.uint8)
    landmarks = {
        name: {"pixel": [point["x"], point["y"]]}
        for name, point in make_landmarks().items()
    }

    aligned, _ = service.align_face(image, landmarks)

    assert aligned.shape == (112, 112, 3)


def test_align_face_rejects_missing_landmark():
    image = np.zeros((160, 160, 3), dtype=np.uint8)
    landmarks = make_landmarks()
    del landmarks["nose_tip"]

    with pytest.raises(service.FaceAlignmentError):
        service.align_face(image, landmarks)


def test_align_face_rejects_non_finite_landmark():
    image = np.zeros((160, 160, 3), dtype=np.uint8)
    landmarks = make_landmarks()
    landmarks["nose_tip"]["x"] = float("nan")

    with pytest.raises(service.FaceAlignmentError):
        service.align_face(image, landmarks)


def test_align_face_rejects_empty_image():
    with pytest.raises(service.FaceAlignmentError):
        service.align_face(None, make_landmarks())


def test_manifest_integration(tmp_path, monkeypatch):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()

    image = np.zeros((160, 160, 3), dtype=np.uint8)
    frame_path = frames_dir / "frame_000000.jpg"
    assert cv2.imwrite(str(frame_path), image)

    manifest = {
        "frames": [
            {
                "frame_filename": "frame_000000.jpg",
                "timestamp_seconds": 0.0,
                "faces": [
                    {
                        "landmarks": make_landmarks(),
                        "confidence": 0.95,
                    }
                ],
            }
        ]
    }

    manifest_path = tmp_path / "landmarks.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.setattr(
        service,
        "face_alignment_output_dir",
        tmp_path / "output",
    )

    result = service.align_faces_from_manifest(
        face_landmarks_manifest=manifest_path,
        frames_directory=frames_dir,
        video_id="c656347d-1bb0-4c79-9923-8ab99819cd2b",
    )

    assert result["face_alignment_status"] == "completed"
    assert result["face_alignment_aligned_faces"] == 1

    output_manifest = (
        tmp_path
        / "output"
        / "c656347d-1bb0-4c79-9923-8ab99819cd2b"
        / "face_alignment.json"
    )
    assert output_manifest.is_file()

    data = json.loads(output_manifest.read_text(encoding="utf-8"))
    assert len(data["aligned_faces_manifest"]) == 1

    aligned_path = (
        tmp_path
        / "output"
        / "c656347d-1bb0-4c79-9923-8ab99819cd2b"
        / data["aligned_faces_manifest"][0]["aligned_face_filename"]
    )
    aligned_image = cv2.imread(str(aligned_path))

    assert aligned_image is not None
    assert aligned_image.shape == (112, 112, 3)


def test_manifest_with_no_faces_reports_no_valid_faces(tmp_path, monkeypatch):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    assert cv2.imwrite(
        str(frames_dir / "frame_000000.jpg"),
        image,
    )

    manifest_path = tmp_path / "landmarks.json"
    manifest_path.write_text(
        json.dumps({
            "frames": [
                {
                    "frame_filename": "frame_000000.jpg",
                    "faces": [],
                }
            ]
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        service,
        "face_alignment_output_dir",
        tmp_path / "output",
    )

    result = service.align_faces_from_manifest(
        face_landmarks_manifest=manifest_path,
        frames_directory=frames_dir,
        video_id="c656347d-1bb0-4c79-9923-8ab99819cd2b",
    )

    assert result["face_alignment_status"] == "no_valid_faces"
    assert result["face_alignment_aligned_faces"] == 0
