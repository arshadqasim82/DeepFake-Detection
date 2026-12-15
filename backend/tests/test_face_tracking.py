import json
import pytest
from app.services.face_tracking import (
    FaceTrackingError,
    _get_bbox,
    _iou,
    track_faces,
)

def write_manifest(tmp_path, frames):
    path = tmp_path / "bounding_boxes.json"
    path.write_text(
        json.dumps({"frames": frames}),
        encoding="utf-8",
    )
    return path


def make_detection(x, y=20, width=40, height=40, confidence=0.95):
    return {
        "bbox_xywh": [x, y, width, height],
        "confidence": confidence,
    }


def test_get_bbox_supports_xywh_and_xyxy():
    assert _get_bbox({
        "bbox_xywh": [10, 20, 30, 40]
    }) == (10.0, 20.0, 30.0, 40.0)

    assert _get_bbox({
        "bbox_xyxy": [10, 20, 40, 60]
    }) == (10.0, 20.0, 30.0, 40.0)


def test_get_bbox_rejects_invalid_boxes():
    assert _get_bbox({"bbox_xywh": [1, 2, 0, 4]}) is None
    assert _get_bbox({"bbox_xywh": [1, 2, "bad", 4]}) is None


def test_iou_for_identical_boxes():
    assert _iou(
        (10, 10, 20, 20),
        (10, 10, 20, 20),
    ) == pytest.approx(1.0)


def test_same_face_keeps_track_id(tmp_path):
    manifest = write_manifest(tmp_path, [
        {
            "frame_index": 0,
            "frame_width": 200,
            "frame_height": 200,
            "detections": [make_detection(30)],
        },
        {
            "frame_index": 1,
            "frame_width": 200,
            "frame_height": 200,
            "detections": [make_detection(32)],
        },
        {
            "frame_index": 2,
            "frame_width": 200,
            "frame_height": 200,
            "detections": [make_detection(34)],
        },
    ])

    result = track_faces(
        manifest,
        "c656347d-1bb0-4c79-9923-8ab99819cd2b",
    )

    output_path = (
        tmp_path.parent
        / "storage"
        / "face_tracking"
        / "c656347d-1bb0-4c79-9923-8ab99819cd2b"
        / "face_tracking.json"
    )

    assert result["face_tracking_total_tracks"] == 1
    assert result["face_tracking_total_detections"] == 3


def test_two_separate_faces_get_separate_tracks(tmp_path):
    manifest = write_manifest(tmp_path, [
        {
            "frame_index": 0,
            "frame_width": 400,
            "frame_height": 300,
            "detections": [
                make_detection(20),
                make_detection(300),
            ],
        },
        {
            "frame_index": 1,
            "frame_width": 400,
            "frame_height": 300,
            "detections": [
                make_detection(22),
                make_detection(298),
            ],
        },
    ])

    result = track_faces(
        manifest,
        "c656347d-1bb0-4c79-9923-8ab99819cd2b",
    )

    assert result["face_tracking_total_tracks"] == 2


def test_new_track_after_long_gap(tmp_path):
    manifest = write_manifest(tmp_path, [
        {
            "frame_index": 0,
            "frame_width": 200,
            "frame_height": 200,
            "detections": [make_detection(30)],
        },
        {
            "frame_index": 20,
            "frame_width": 200,
            "frame_height": 200,
            "detections": [make_detection(30)],
        },
    ])

    result = track_faces(
        manifest,
        "c656347d-1bb0-4c79-9923-8ab99819cd2b",
        max_missed_frames=3,
    )

    assert result["face_tracking_total_tracks"] == 2


def test_empty_manifest_returns_zero_tracks(tmp_path):
    manifest = write_manifest(tmp_path, [])

    result = track_faces(
        manifest,
        "c656347d-1bb0-4c79-9923-8ab99819cd2b",
    )

    assert result["face_tracking_total_tracks"] == 0
    assert result["face_tracking_total_detections"] == 0
    assert result["face_tracking_status"] == "completed"


def test_invalid_video_id_is_rejected(tmp_path):
    manifest = write_manifest(tmp_path, [])

    with pytest.raises(FaceTrackingError):
        track_faces(manifest, "not-a-uuid")


def test_missing_manifest_is_rejected():
    with pytest.raises(FaceTrackingError):
        track_faces(
            "missing_bounding_boxes.json",
            "c656347d-1bb0-4c79-9923-8ab99819cd2b",
        )
