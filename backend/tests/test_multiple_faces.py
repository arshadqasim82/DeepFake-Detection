
import json
import pytest
from app.services.multiple_faces import (
    MultipleFacesError,
    process_multiple_faces,
)

VIDEO_ID = "c656347d-1bb0-4c79-9923-8ab99819cd2b"


def write_manifest(path, frames):
    path.write_text(
        json.dumps({"frames": frames}),
        encoding="utf-8",
    )
    return path


def face(track_id, x, face_index=0):
    return {
        "track_id": track_id,
        "face_index": face_index,
        "bbox_xywh": [x, 20, 40, 40],
        "confidence": 0.95,
        "timestamp_seconds": 1.0,
    }


def test_multiple_faces_in_same_frame(tmp_path, monkeypatch):
    import app.services.multiple_faces as service

    monkeypatch.setattr(
        service,
        "MULTIPLE_FACES_OUTPUT_DIR",
        tmp_path / "output",
    )

    manifest = write_manifest(
        tmp_path / "tracking.json",
        [
            {
                "frame_index": 0,
                "timestamp_seconds": 0.0,
                "tracks": [
                    face("face_0001", 20, 0),
                    face("face_0002", 200, 1),
                ],
            }
        ],
    )

    result = process_multiple_faces(manifest, VIDEO_ID)

    assert result["multiple_faces_total_detections"] == 2
    assert result["multiple_faces_unique_tracks"] == 2
    assert result["multiple_faces_frames_with_multiple"] == 1
    assert result["multiple_faces_maximum_in_frame"] == 2


def test_face_tracks_remain_separate_across_frames(
    tmp_path,
    monkeypatch,
):
    import app.services.multiple_faces as service

    monkeypatch.setattr(
        service,
        "MULTIPLE_FACES_OUTPUT_DIR",
        tmp_path / "output",
    )

    manifest = write_manifest(
        tmp_path / "tracking.json",
        [
            {
                "frame_index": 0,
                "timestamp_seconds": 0.0,
                "tracks": [
                    face("face_0001", 20),
                    face("face_0002", 200, 1),
                ],
            },
            {
                "frame_index": 1,
                "timestamp_seconds": 1.0,
                "tracks": [
                    face("face_0001", 22),
                    face("face_0002", 198, 1),
                ],
            },
        ],
    )

    result = process_multiple_faces(manifest, VIDEO_ID)

    assert result["multiple_faces_unique_tracks"] == 2
    assert result["multiple_faces_total_detections"] == 4


def test_single_face_is_not_marked_as_multiple(
    tmp_path,
    monkeypatch,
):
    import app.services.multiple_faces as service

    monkeypatch.setattr(
        service,
        "MULTIPLE_FACES_OUTPUT_DIR",
        tmp_path / "output",
    )

    manifest = write_manifest(
        tmp_path / "tracking.json",
        [
            {
                "frame_index": 0,
                "tracks": [face("face_0001", 20)],
            }
        ],
    )

    result = process_multiple_faces(manifest, VIDEO_ID)

    assert result["multiple_faces_frames_with_multiple"] == 0
    assert result["multiple_faces_maximum_in_frame"] == 1


def test_empty_frames_are_reported(
    tmp_path,
    monkeypatch,
):
    import app.services.multiple_faces as service

    monkeypatch.setattr(
        service,
        "MULTIPLE_FACES_OUTPUT_DIR",
        tmp_path / "output",
    )

    manifest = write_manifest(
        tmp_path / "tracking.json",
        [
            {"frame_index": 0, "tracks": []},
            {"frame_index": 1, "tracks": []},
        ],
    )

    result = process_multiple_faces(manifest, VIDEO_ID)

    assert result["multiple_faces_total_detections"] == 0
    assert result["multiple_faces_frames_with_multiple"] == 0
    assert result["multiple_faces_status"] == "completed"


def test_duplicate_track_id_in_same_frame_is_counted(
    tmp_path,
    monkeypatch,
):
    import app.services.multiple_faces as service

    monkeypatch.setattr(
        service,
        "MULTIPLE_FACES_OUTPUT_DIR",
        tmp_path / "output",
    )

    manifest = write_manifest(
        tmp_path / "tracking.json",
        [
            {
                "frame_index": 0,
                "tracks": [
                    face("face_0001", 20),
                    face("face_0001", 100, 1),
                ],
            }
        ],
    )

    result = process_multiple_faces(manifest, VIDEO_ID)

    output_path = (
        tmp_path
        / "output"
        / VIDEO_ID
        / "multiple_faces.json"
    )
    output = json.loads(output_path.read_text(encoding="utf-8"))

    assert result["multiple_faces_total_detections"] == 1
    assert output["duplicate_track_assignments"] == 1


def test_invalid_detection_is_skipped(
    tmp_path,
    monkeypatch,
):
    import app.services.multiple_faces as service

    monkeypatch.setattr(
        service,
        "MULTIPLE_FACES_OUTPUT_DIR",
        tmp_path / "output",
    )

    manifest = write_manifest(
        tmp_path / "tracking.json",
        [
            {
                "frame_index": 0,
                "tracks": [
                    {
                        "track_id": "face_0001",
                        "bbox_xywh": [10, 20, 0, 40],
                    }
                ],
            }
        ],
    )

    result = process_multiple_faces(manifest, VIDEO_ID)

    assert result["multiple_faces_total_detections"] == 0
    assert result["multiple_faces_invalid"] == 1


def test_invalid_video_id_is_rejected(tmp_path):
    manifest = write_manifest(
        tmp_path / "tracking.json",
        [],
    )

    with pytest.raises(MultipleFacesError):
        process_multiple_faces(manifest, "invalid-id")


def test_missing_manifest_is_rejected():
    with pytest.raises(MultipleFacesError):
        process_multiple_faces(
            "missing_face_timestamps.json",
            VIDEO_ID,
        )
