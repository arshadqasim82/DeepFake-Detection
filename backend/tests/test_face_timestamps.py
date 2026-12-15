import json
import pytest
from app.services.face_timestamps import (
    FaceTimestampError,
    _build_timestamp_map,
    _extract_timestamp,
    associate_face_timestamps,
)


VIDEO_ID = "c656347d-1bb0-4c79-9923-8ab99819cd2b"


def write_json(path, data):
    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )
    return path


def test_extract_timestamp_seconds():
    assert _extract_timestamp({
        "timestamp_seconds": 1.5
    }) == 1.5


def test_extract_timestamp_milliseconds():
    assert _extract_timestamp({
        "timestamp_ms": 1500
    }) == 1.5


def test_build_timestamp_map_from_frame_records():
    data = {
        "frames": [
            {"frame_index": 0, "timestamp_seconds": 0.0},
            {"frame_index": 1, "timestamp_seconds": 1.0},
            {"frame_index": 2, "timestamp_ms": 2000},
        ]
    }

    mapping, invalid = _build_timestamp_map(data)

    assert mapping == {
        0: 0.0,
        1: 1.0,
        2: 2.0,
    }
    assert invalid == 0


def test_build_timestamp_map_from_numeric_list():
    mapping, invalid = _build_timestamp_map([
        0.0,
        0.5,
        1.0,
    ])

    assert mapping == {
        0: 0.0,
        1: 0.5,
        2: 1.0,
    }
    assert invalid == 0


def test_invalid_timestamp_is_counted():
    mapping, invalid = _build_timestamp_map({
        "frames": [
            {"frame_index": 0, "timestamp_seconds": 0.0},
            {"frame_index": 1, "timestamp_seconds": "invalid"},
        ]
    })

    assert mapping == {0: 0.0}
    assert invalid == 1


def test_associate_timestamps_with_face_tracks(tmp_path, monkeypatch):
    import app.services.face_timestamps as service

    monkeypatch.setattr(
        service,
        "FACE_TIMESTAMP_OUTPUT_DIR",
        tmp_path / "output",
    )

    tracking_manifest = write_json(
        tmp_path / "tracking.json",
        {
            "frames": [
                {
                    "frame_index": 0,
                    "tracks": [
                        {
                            "track_id": "face_0001",
                            "face_index": 0,
                            "bbox_xywh": [10, 20, 30, 40],
                        }
                    ],
                },
                {
                    "frame_index": 1,
                    "tracks": [
                        {
                            "track_id": "face_0001",
                            "face_index": 0,
                            "bbox_xywh": [11, 20, 30, 40],
                        }
                    ],
                },
            ]
        },
    )

    timestamp_manifest = write_json(
        tmp_path / "timestamps.json",
        {
            "frames": [
                {"frame_index": 0, "timestamp_seconds": 0.0},
                {"frame_index": 1, "timestamp_seconds": 1.0},
            ]
        },
    )

    result = associate_face_timestamps(
        tracking_manifest,
        timestamp_manifest,
        VIDEO_ID,
    )

    assert result["face_timestamps_total_detections"] == 2
    assert result["face_timestamps_associated"] == 2
    assert result["face_timestamps_missing"] == 0
    assert result["face_timestamps_status"] == "completed"

    output_path = (
        tmp_path
        / "output"
        / VIDEO_ID
        / "face_timestamps.json"
    )

    output = json.loads(output_path.read_text(encoding="utf-8"))

    first_detection = output["frames"][0]["tracks"][0]
    second_detection = output["frames"][1]["tracks"][0]

    assert first_detection["track_id"] == "face_0001"
    assert first_detection["timestamp_seconds"] == 0.0
    assert second_detection["timestamp_seconds"] == 1.0
    assert second_detection["timestamp_status"] == "associated"


def test_missing_timestamp_is_reported(tmp_path, monkeypatch):
    import app.services.face_timestamps as service

    monkeypatch.setattr(
        service,
        "FACE_TIMESTAMP_OUTPUT_DIR",
        tmp_path / "output",
    )

    tracking_manifest = write_json(
        tmp_path / "tracking.json",
        {
            "frames": [
                {
                    "frame_index": 5,
                    "tracks": [
                        {"track_id": "face_0001"}
                    ],
                }
            ]
        },
    )

    timestamp_manifest = write_json(
        tmp_path / "timestamps.json",
        {"frames": []},
    )

    result = associate_face_timestamps(
        tracking_manifest,
        timestamp_manifest,
        VIDEO_ID,
    )

    assert result["face_timestamps_associated"] == 0
    assert result["face_timestamps_missing"] == 1
    assert (
        result["face_timestamps_status"]
        == "completed_with_missing_timestamps"
    )


def test_invalid_video_id_is_rejected(tmp_path):
    tracking_manifest = write_json(
        tmp_path / "tracking.json",
        {"frames": []},
    )
    timestamp_manifest = write_json(
        tmp_path / "timestamps.json",
        {"frames": []},
    )

    with pytest.raises(FaceTimestampError):
        associate_face_timestamps(
            tracking_manifest,
            timestamp_manifest,
            "invalid-id",
        )


def test_missing_timestamp_manifest_is_rejected(tmp_path):
    tracking_manifest = write_json(
        tmp_path / "tracking.json",
        {"frames": []},
    )

    with pytest.raises(FaceTimestampError):
        associate_face_timestamps(
            tracking_manifest,
            tmp_path / "missing.json",
            VIDEO_ID,
        )
