import json
import pytest
from app.services.face_occlusion import (
    FaceOcclusionError,
    process_face_occlusion,
)

VIDEO_ID = "c656347d-1bb0-4c79-9923-8ab99819cd2b"


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def make_face(track_id="face_0001", face_index=0):
    return {
        "track_id": track_id,
        "face_index": face_index,
        "bbox_xywh": [20, 20, 40, 40],
        "confidence": 0.95,
        "timestamp_seconds": 1.0,
    }


def make_landmarks():
    names = (
        "right_eye",
        "left_eye",
        "nose_tip",
        "right_mouth_corner",
        "left_mouth_corner",
    )

    return {
        name: {
            "pixel_x": 30 + index,
            "pixel_y": 30 + index,
            "inside_image": True,
        }
        for index, name in enumerate(names)
    }


def setup_output(tmp_path, monkeypatch):
    import app.services.face_occlusion as service

    monkeypatch.setattr(
        service,
        "FACE_OCCLUSION_OUTPUT_DIR",
        tmp_path / "output",
    )


def test_complete_landmarks_have_no_obstruction_indicator(
    tmp_path,
    monkeypatch,
):
    setup_output(tmp_path, monkeypatch)

    multiple = write_json(
        tmp_path / "multiple.json",
        {
            "frames": [
                {
                    "frame_index": 0,
                    "timestamp_seconds": 0.0,
                    "faces": [make_face()],
                }
            ]
        },
    )

    landmarks = write_json(
        tmp_path / "landmarks.json",
        {
            "frames": [
                {
                    "frame_index": 0,
                    "detections": [
                        {
                            "face_index": 0,
                            "landmarks": make_landmarks(),
                        }
                    ],
                }
            ]
        },
    )

    result = process_face_occlusion(multiple, landmarks, VIDEO_ID)

    assert result["face_occlusion_faces_analyzed"] == 1
    assert result["face_occlusion_possible_obstructions"] == 0
    assert result["face_occlusion_unknown"] == 0


def test_outside_landmark_is_flagged(
    tmp_path,
    monkeypatch,
):
    setup_output(tmp_path, monkeypatch)

    multiple = write_json(
        tmp_path / "multiple.json",
        {
            "frames": [
                {
                    "frame_index": 0,
                    "faces": [make_face()],
                }
            ]
        },
    )

    points = make_landmarks()
    points["left_eye"]["inside_image"] = False

    landmarks = write_json(
        tmp_path / "landmarks.json",
        {
            "frames": [
                {
                    "frame_index": 0,
                    "detections": [
                        {
                            "face_index": 0,
                            "landmarks": points,
                        }
                    ],
                }
            ]
        },
    )

    result = process_face_occlusion(multiple, landmarks, VIDEO_ID)

    assert result["face_occlusion_possible_obstructions"] == 1

    output_path = (
        tmp_path / "output" / VIDEO_ID / "face_occlusion.json"
    )
    output = json.loads(output_path.read_text(encoding="utf-8"))

    face = output["frames"][0]["faces"][0]

    assert face["visibility_status"] == "possible_partial_obstruction"
    assert "landmarks_outside_image" in face["obstruction_indicators"]


def test_missing_landmark_record_is_unknown(
    tmp_path,
    monkeypatch,
):
    setup_output(tmp_path, monkeypatch)

    multiple = write_json(
        tmp_path / "multiple.json",
        {
            "frames": [
                {
                    "frame_index": 0,
                    "faces": [make_face()],
                }
            ]
        },
    )

    landmarks = write_json(
        tmp_path / "landmarks.json",
        {"frames": []},
    )

    result = process_face_occlusion(multiple, landmarks, VIDEO_ID)

    assert result["face_occlusion_unknown"] == 1

    output_path = (
        tmp_path / "output" / VIDEO_ID / "face_occlusion.json"
    )
    output = json.loads(output_path.read_text(encoding="utf-8"))

    assert (
        output["frames"][0]["faces"][0]["visibility_status"]
        == "unknown"
    )


def test_missing_landmark_points_are_uncertain(
    tmp_path,
    monkeypatch,
):
    setup_output(tmp_path, monkeypatch)

    multiple = write_json(
        tmp_path / "multiple.json",
        {
            "frames": [
                {
                    "frame_index": 0,
                    "faces": [make_face()],
                }
            ]
        },
    )

    landmarks = write_json(
        tmp_path / "landmarks.json",
        {
            "frames": [
                {
                    "frame_index": 0,
                    "detections": [
                        {
                            "face_index": 0,
                            "landmarks": {
                                "right_eye": {
                                    "inside_image": True
                                }
                            },
                        }
                    ],
                }
            ]
        },
    )

    result = process_face_occlusion(multiple, landmarks, VIDEO_ID)

    assert result["face_occlusion_unknown"] == 1


def test_empty_manifest_is_processed(
    tmp_path,
    monkeypatch,
):
    setup_output(tmp_path, monkeypatch)

    multiple = write_json(
        tmp_path / "multiple.json",
        {"frames": []},
    )

    landmarks = write_json(
        tmp_path / "landmarks.json",
        {"frames": []},
    )

    result = process_face_occlusion(multiple, landmarks, VIDEO_ID)

    assert result["face_occlusion_faces_analyzed"] == 0
    assert result["face_occlusion_status"] == "completed"


def test_invalid_video_id_is_rejected(tmp_path):
    multiple = write_json(
        tmp_path / "multiple.json",
        {"frames": []},
    )

    landmarks = write_json(
        tmp_path / "landmarks.json",
        {"frames": []},
    )

    with pytest.raises(FaceOcclusionError):
        process_face_occlusion(multiple, landmarks, "invalid-id")


def test_missing_landmark_manifest_is_rejected(tmp_path):
    multiple = write_json(
        tmp_path / "multiple.json",
        {"frames": []},
    )

    with pytest.raises(FaceOcclusionError):
        process_face_occlusion(
            multiple,
            tmp_path / "missing.json",
            VIDEO_ID,
        )
