import json
import pytest

from app.services.face_tracking_report import (
    FaceTrackingReportError,
    build_face_tracking_report,
)

VIDEO_ID = "c656347d-1bb0-4c79-9923-8ab99819cd2b"


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def setup_output(tmp_path, monkeypatch):
    import app.services.face_tracking_report as service

    monkeypatch.setattr(
        service,
        "FACE_TRACKING_REPORT_DIR",
        tmp_path / "output",
    )


def make_tracking_data():
    return {
        "frames": [
            {
                "frame_index": 0,
                "timestamp_seconds": 0.0,
                "tracks": [
                    {
                        "track_id": "face_0001",
                        "face_index": 0,
                        "bbox_xywh": [20, 20, 40, 40],
                        "confidence": 0.95,
                        "match_score": None,
                    }
                ],
            },
            {
                "frame_index": 1,
                "timestamp_seconds": 1.0,
                "tracks": [
                    {
                        "track_id": "face_0001",
                        "face_index": 0,
                        "bbox_xywh": [22, 20, 40, 40],
                        "confidence": 0.90,
                        "match_score": 0.85,
                    }
                ],
            },
        ]
    }


def make_visibility_data():
    return {
        "frames": [
            {
                "frame_index": 0,
                "faces": [
                    {
                        "track_id": "face_0001",
                        "visibility_status": "no_obstruction_indicator",
                        "obstruction_assessment": "no_indicator_detected",
                        "obstruction_indicators": [],
                    }
                ],
            },
            {
                "frame_index": 1,
                "faces": [
                    {
                        "track_id": "face_0001",
                        "visibility_status": "possible_partial_obstruction",
                        "obstruction_assessment": "possible",
                        "obstruction_indicators": [
                            "landmarks_outside_image"
                        ],
                    }
                ],
            },
        ]
    }


def test_report_records_confidence_and_tracking(
    tmp_path,
    monkeypatch,
):
    setup_output(tmp_path, monkeypatch)

    tracking = write_json(
        tmp_path / "tracking.json",
        make_tracking_data(),
    )

    visibility = write_json(
        tmp_path / "visibility.json",
        make_visibility_data(),
    )

    result = build_face_tracking_report(
        tracking,
        visibility,
        VIDEO_ID,
    )

    assert result["face_tracking_report_total_detections"] == 2
    assert result["face_tracking_report_total_tracks"] == 1
    assert result["face_tracking_report_missing_confidence"] == 0
    assert result["face_tracking_report_missing_match_score"] == 1

    output_path = (
        tmp_path
        / "output"
        / VIDEO_ID
        / "face_tracking_report.json"
    )
    output = json.loads(output_path.read_text(encoding="utf-8"))

    first_face = output["frames"][0]["faces"][0]
    second_face = output["frames"][1]["faces"][0]

    assert first_face["track_id"] == "face_0001"
    assert first_face["detector_confidence"] == 0.95
    assert first_face["tracking_match_score"] is None
    assert first_face["timestamp_seconds"] == 0.0

    assert second_face["detector_confidence"] == 0.90
    assert second_face["tracking_match_score"] == 0.85
    assert (
        second_face["visibility_status"]
        == "possible_partial_obstruction"
    )

    track = output["tracks"][0]

    assert track["detection_count"] == 2
    assert track["average_detector_confidence"] == 0.925
    assert track["average_tracking_match_score"] == 0.85


def test_missing_confidence_is_not_invented(
    tmp_path,
    monkeypatch,
):
    setup_output(tmp_path, monkeypatch)

    tracking_data = {
        "frames": [
            {
                "frame_index": 0,
                "tracks": [
                    {
                        "track_id": "face_0001",
                        "bbox_xywh": [20, 20, 40, 40],
                    }
                ],
            }
        ]
    }

    tracking = write_json(
        tmp_path / "tracking.json",
        tracking_data,
    )

    visibility = write_json(
        tmp_path / "visibility.json",
        {"frames": []},
    )

    result = build_face_tracking_report(
        tracking,
        visibility,
        VIDEO_ID,
    )

    output_path = (
        tmp_path
        / "output"
        / VIDEO_ID
        / "face_tracking_report.json"
    )
    output = json.loads(output_path.read_text(encoding="utf-8"))

    face = output["frames"][0]["faces"][0]

    assert face["detector_confidence"] is None
    assert face["detector_confidence_available"] is False
    assert result["face_tracking_report_missing_confidence"] == 1


def test_invalid_confidence_is_not_recorded(
    tmp_path,
    monkeypatch,
):
    setup_output(tmp_path, monkeypatch)

    tracking_data = {
        "frames": [
            {
                "frame_index": 0,
                "tracks": [
                    {
                        "track_id": "face_0001",
                        "confidence": 1.5,
                        "match_score": float("nan"),
                    }
                ],
            }
        ]
    }

    tracking = write_json(
        tmp_path / "tracking.json",
        tracking_data,
    )

    visibility = write_json(
        tmp_path / "visibility.json",
        {"frames": []},
    )

    result = build_face_tracking_report(
        tracking,
        visibility,
        VIDEO_ID,
    )

    assert result["face_tracking_report_missing_confidence"] == 1
    assert result["face_tracking_report_missing_match_score"] == 1


def test_empty_tracking_manifest(
    tmp_path,
    monkeypatch,
):
    setup_output(tmp_path, monkeypatch)

    tracking = write_json(
        tmp_path / "tracking.json",
        {"frames": []},
    )

    visibility = write_json(
        tmp_path / "visibility.json",
        {"frames": []},
    )

    result = build_face_tracking_report(
        tracking,
        visibility,
        VIDEO_ID,
    )

    assert result["face_tracking_report_total_detections"] == 0
    assert result["face_tracking_report_total_tracks"] == 0
    assert result["face_tracking_report_status"] == "completed"


def test_invalid_video_id_is_rejected(tmp_path):
    tracking = write_json(
        tmp_path / "tracking.json",
        {"frames": []},
    )

    visibility = write_json(
        tmp_path / "visibility.json",
        {"frames": []},
    )

    with pytest.raises(FaceTrackingReportError):
        build_face_tracking_report(
            tracking,
            visibility,
            "invalid-id",
        )


def test_missing_tracking_manifest_is_rejected(tmp_path):
    visibility = write_json(
        tmp_path / "visibility.json",
        {"frames": []},
    )

    with pytest.raises(FaceTrackingReportError):
        build_face_tracking_report(
            tmp_path / "missing.json",
            visibility,
            VIDEO_ID,
        )
