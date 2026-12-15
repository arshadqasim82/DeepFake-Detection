import subprocess
import wave
import pytest
import json
from fastapi.testclient import TestClient
from uuid import uuid4
from app.main import app
from app.services import frame_sampling
from app.services import (
    video_upload,
    video_frame_extraction,
    audio_extraction,
)
from app.services.video_validation import (
    VideoValidationError,
    validate_video_integrity,
)
from app.services import preprocessing_output
from app.services import face_detection

client = TestClient(app)
@pytest.fixture(autouse=True)
def isolate_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(
        video_upload,
        "upload_dir",
        tmp_path / "uploads",
    )

    monkeypatch.setattr(
        video_frame_extraction,
        "frame_output_dir",
        tmp_path / "frames",
    )
    monkeypatch.setattr(video_frame_extraction, "project_root", tmp_path)

    monkeypatch.setattr(
        audio_extraction,
        "audio_output_dir",
        tmp_path / "audio",
    )
    monkeypatch.setattr(audio_extraction, "project_root", tmp_path)
    monkeypatch.setattr(
    frame_sampling,
    "sampled_frame_output_dir",
    tmp_path / "sampled_frames",
    )
    monkeypatch.setattr(
        preprocessing_output,
        "preprocessing_output_dir",
        tmp_path / "preprocessing_manifests",
    )
    monkeypatch.setattr(
        face_detection,
        "face_detection_output_dir",
        tmp_path / "face_detections",
    )


def generate_test_video(path, include_audio=False):
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-f", "lavfi",
        "-i", "color=c=black:s=64x64:r=2",
    ]

    if include_audio:
        command.extend([
            "-f", "lavfi",
            "-i", "sine=frequency=1000:sample_rate=44100",
        ])

    command.extend([
        "-t", "1",
        "-c:v", "mpeg4",
    ])

    if include_audio:
        command.extend([
            "-c:a", "aac",
        ])

    command.extend([
        "-y",
        str(path),
    ])

    subprocess.run(
        command,
        check=True,
        capture_output=True,
    )

    return path.read_bytes()


@pytest.fixture
def valid_video_bytes(tmp_path):
    return generate_test_video(tmp_path / "sample.mp4")


@pytest.fixture
def valid_av_video_bytes(tmp_path):
    return generate_test_video(
        tmp_path / "sample_with_audio.mp4",
        include_audio=True,
    )


def test_video_upload_success(valid_video_bytes):
    response = client.post(
        "/api/videos/upload",
        files={
            "file": (
                "sample.mp4",
                valid_video_bytes,
                "video/mp4",
            )
        },
    )

    assert response.status_code == 201

    result = response.json()

    assert result["filename"] == "sample.mp4"
    assert result["status"] == "uploaded"
    assert result["video_id"]

    assert result["duration_seconds"] > 0
    assert result["width"] == 64
    assert result["height"] == 64
    assert result["frame_rate"] == pytest.approx(2.0)
    assert result["video_codec"] == "mpeg4"

    assert result["audio_available"] is False
    assert result["audio_codec"] is None

    assert result["frame_count"] > 0
    assert result["frame_width"] == 64
    assert result["frame_height"] == 64

    assert result["audio_extracted"] is False
    assert result["audio_file"] is None
    assert result["audio_sample_rate"] is None
    assert result["audio_channels"] is None
    assert result["audio_duration_seconds"] is None
    assert result["audio_size_bytes"] is None


def test_extracts_audio_track(valid_av_video_bytes):
    response = client.post(
        "/api/videos/upload",
        files={
            "file": (
                "sample_with_audio.mp4",
                valid_av_video_bytes,
                "video/mp4",
            )
        },
    )

    assert response.status_code == 201

    result = response.json()

    assert result["audio_available"] is True
    assert result["audio_codec"] == "aac"

    assert result["audio_extracted"] is True
    assert result["audio_file"] is not None
    assert result["audio_sample_rate"] == 44100
    assert result["audio_channels"] == 1
    assert result["audio_duration_seconds"] > 0
    assert result["audio_size_bytes"] > 0

    audio_path = (
        audio_extraction.audio_output_dir
        / result["video_id"]
        / "audio.wav"
    )

    assert audio_path.exists()
    assert audio_path.stat().st_size > 0

    with wave.open(str(audio_path), "rb") as audio:
        assert audio.getframerate() == 44100
        assert audio.getnchannels() == 1
        assert audio.getsampwidth() == 2
        assert audio.getnframes() > 0


def test_audio_extraction_creates_separate_video_directories(
    valid_av_video_bytes,
):
    first = client.post(
        "/api/videos/upload",
        files={
            "file": (
                "first.mp4",
                valid_av_video_bytes,
                "video/mp4",
            )
        },
    )

    second = client.post(
        "/api/videos/upload",
        files={
            "file": (
                "second.mp4",
                valid_av_video_bytes,
                "video/mp4",
            )
        },
    )

    assert first.status_code == 201
    assert second.status_code == 201

    first_id = first.json()["video_id"]
    second_id = second.json()["video_id"]

    assert first_id != second_id

    first_audio = (
        audio_extraction.audio_output_dir / first_id / "audio.wav"
    )

    second_audio = (
        audio_extraction.audio_output_dir / second_id / "audio.wav"
    )

    assert first_audio.exists()
    assert second_audio.exists()


def test_rejects_unsupported_extension():
    response = client.post(
        "/api/videos/upload",
        files={
            "file": (
                "document.txt",
                b"some text",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert "Unsupported file extension" in response.json()["detail"]


def test_rejects_non_video_file():
    response = client.post(
        "/api/videos/upload",
        files={
            "file": (
                "fake.mp4",
                b"this is not a video",
                "video/mp4",
            )
        },
    )

    assert response.status_code == 400
    assert len(list(video_upload.upload_dir.iterdir())) == 0


def test_rejects_empty_file():
    response = client.post(
        "/api/videos/upload",
        files={
            "file": (
                "empty.mp4",
                b"",
                "video/mp4",
            )
        },
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()
    assert len(list(video_upload.upload_dir.iterdir())) == 0

def test_frame_timestamps_are_generated(valid_video_bytes):
    response = client.post(
        "/api/videos/upload",
        files={
            "file": (
                "timestamp_test.mp4",
                valid_video_bytes,
                "video/mp4",
            )
        },
    )

    assert response.status_code == 201

    result = response.json()

    assert result["timestamp_count"] == result["frame_count"]
    assert result["timestamp_file"]

    manifest_path = (
        video_frame_extraction.frame_output_dir
        / result["video_id"]
        / "timestamps.json"
    )

    assert manifest_path.exists()

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    assert manifest["video_id"] == result["video_id"]
    assert manifest["frame_count"] == result["frame_count"]
    assert manifest["timestamp_unit"] == "seconds"

    frames = manifest["frames"]

    assert len(frames) == result["frame_count"]

    assert frames[0]["frame_index"] == 0
    assert frames[0]["filename"] == "frame_000000.jpg"
    assert frames[0]["timestamp_seconds"] == pytest.approx(0.0)

    assert frames[1]["frame_index"] == 1
    assert frames[1]["timestamp_seconds"] == pytest.approx(0.5)

    assert result["first_frame_timestamp_seconds"] == pytest.approx(0.0)
    assert result["last_frame_timestamp_seconds"] == pytest.approx(0.5)


def test_frame_timestamps_match_extracted_files(valid_video_bytes):
    response = client.post(
        "/api/videos/upload",
        files={
            "file": (
                "frame_check.mp4",
                valid_video_bytes,
                "video/mp4",
            )
        },
    )

    assert response.status_code == 201
    result = response.json()
    output_dir = (
        video_frame_extraction.frame_output_dir
        / result["video_id"]
    )

    with (output_dir / "timestamps.json").open(
        "r",
        encoding="utf-8",
    ) as file:
        manifest = json.load(file)

    for record in manifest["frames"]:
        frame_path = output_dir / record["filename"]

        assert frame_path.exists()
        assert record["timestamp_seconds"] >= 0

    timestamps = [
        record["timestamp_seconds"]
        for record in manifest["frames"]
    ]

    assert timestamps == sorted(timestamps)

def test_frame_sampling_is_integrated(valid_video_bytes):
    response = client.post(
        "/api/videos/upload",
        files={
            "file": (
                "sampling_test.mp4",
                valid_video_bytes,
                "video/mp4",
            )
        },
    )

    assert response.status_code == 201

    result = response.json()

    assert result["sampling_fps"] == pytest.approx(1.0)
    assert result["sampled_frame_count"] == 1
    assert result["sampled_frames_directory"]
    assert result["sampling_manifest_file"]

    sampled_dir = (
        frame_sampling.sampled_frame_output_dir
        / result["video_id"]
    )

    assert sampled_dir.exists()

    sampled_images = list(sampled_dir.glob("sampled_*.jpg"))

    assert len(sampled_images) == result["sampled_frame_count"]

    manifest_path = sampled_dir / "sampling.json"
    assert manifest_path.exists()

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    assert manifest["video_id"] == result["video_id"]
    assert manifest["sampling_strategy"] == "nearest_timestamp"
    assert manifest["sampling_fps"] == pytest.approx(1.0)
    assert manifest["sampled_frame_count"] == 1
    assert manifest["source_frame_count"] == result["frame_count"]

    sampled_record = manifest["frames"][0]

    assert sampled_record["sampled_index"] == 0
    assert sampled_record["source_frame_index"] == 0
    assert sampled_record["timestamp_seconds"] == pytest.approx(0.0)


def test_sampling_at_higher_rate_selects_more_frames(valid_video_bytes):
    response = client.post(
        "/api/videos/upload",
        files={
            "file": (
                "sampling_rate_test.mp4",
                valid_video_bytes,
                "video/mp4",
            )
        },
    )

    assert response.status_code == 201

    result = response.json()

    frames_dir = (
        video_frame_extraction.frame_output_dir
        / result["video_id"]
    )

    higher_rate_result = frame_sampling.sample_video_frames(
        frames_dir,
        result["video_id"],
        target_fps=2.0,
    )

    assert higher_rate_result["sampling_fps"] == pytest.approx(2.0)
    assert higher_rate_result["sampled_frame_count"] == 2

    sampled_dir = (
        frame_sampling.sampled_frame_output_dir
        / result["video_id"]
    )

    sampled_images = list(sampled_dir.glob("sampled_*.jpg"))

    assert len(sampled_images) == 2


def test_sampling_does_not_delete_original_frames(valid_video_bytes):
    response = client.post(
        "/api/videos/upload",
        files={
            "file": (
                "original_frames_test.mp4",
                valid_video_bytes,
                "video/mp4",
            )
        },
    )

    assert response.status_code == 201

    result = response.json()

    frames_dir = (
        video_frame_extraction.frame_output_dir
        / result["video_id"]
    )

    original_frames_before = sorted(frames_dir.glob("frame_*.jpg"))

    frame_sampling.sample_video_frames(
        frames_dir,
        result["video_id"],
    )

    original_frames_after = sorted(frames_dir.glob("frame_*.jpg"))

    assert len(original_frames_before) == result["frame_count"]
    assert len(original_frames_after) == result["frame_count"]

    assert [p.name for p in original_frames_before] == [
        p.name for p in original_frames_after
    ]

def test_full_integrity_check_accepts_valid_video(
    tmp_path,
    valid_video_bytes,
):
    video_path = tmp_path / "valid_video.mp4"
    video_path.write_bytes(valid_video_bytes)

    validate_video_integrity(video_path)


def test_full_integrity_check_rejects_corrupted_video(tmp_path):
    video_path = tmp_path / "corrupted_video.mp4"
    video_path.write_bytes(b"This is not a valid video file.")

    with pytest.raises(VideoValidationError):
        validate_video_integrity(video_path)


def test_full_integrity_check_rejects_missing_file(tmp_path):
    video_path = tmp_path / "missing_video.mp4"

    with pytest.raises(VideoValidationError):
        validate_video_integrity(video_path)


def test_corrupted_video_is_rejected_by_upload_api():
    response = client.post(
        "/api/videos/upload",
        files={
            "file": (
                "corrupted.mp4",
                b"This is not a valid video file.",
                "video/mp4",
            )
        },
    )

    assert response.status_code == 400
    assert len(list(video_upload.upload_dir.iterdir())) == 0

def test_sequential_extraction_processes_longer_video(tmp_path):
    video_path = tmp_path / "longer_test.mp4"

    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-f", "lavfi",
            "-i", "color=c=black:s=320x240:r=30",
            "-t", "10",
            "-c:v", "mpeg4",
            "-y",
            str(video_path),
        ],
        check=True,
        capture_output=True,
    )

    video_id = uuid4()

    result = video_frame_extraction.extract_video_frames(
        video_path,
        video_id,
    )

    assert result["frame_count"] == 300
    assert result["timestamp_count"] == 300
    assert result["frame_width"] == 320
    assert result["frame_height"] == 240

    output_dir = (
        video_frame_extraction.frame_output_dir
        / str(video_id)
    )

    saved_frames = list(output_dir.glob("frame_*.jpg"))

    assert len(saved_frames) == 300

    manifest_path = output_dir / "timestamps.json"
    assert manifest_path.exists()

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    assert manifest["frame_count"] == 300
    assert len(manifest["frames"]) == 300

    assert manifest["frames"][0]["frame_index"] == 0
    assert manifest["frames"][-1]["frame_index"] == 299

def test_standardized_preprocessing_manifest_is_generated(valid_video_bytes):
    response = client.post(
        "/api/videos/upload",
        files={
            "file": (
                "standardized_test.mp4",
                valid_video_bytes,
                "video/mp4",
            )
        },
    )

    assert response.status_code == 201

    result = response.json()

    assert result["preprocessing_status"] == "ready"
    assert result["preprocessing_manifest_file"]

    manifest_path = (
        preprocessing_output.preprocessing_output_dir
        / result["video_id"]
        / "preprocessing_manifest.json"
    )

    assert manifest_path.exists()

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    assert manifest["schema_version"] == "1.1.0"
    assert manifest["video_id"] == result["video_id"]
    assert manifest["status"] == "ready"

    assert manifest["source"]["original_filename"] == "standardized_test.mp4"

    assert manifest["video"]["width"] == 64
    assert manifest["video"]["height"] == 64

    assert manifest["frames"]["extracted_count"] == result["frame_count"]
    assert manifest["frames"]["timestamp_count"] == result["timestamp_count"]

    assert manifest["sampling"]["sampled_count"] == result["sampled_frame_count"]
    assert manifest["sampling"]["sampling_fps"] == pytest.approx(1.0)

    assert manifest["audio"]["available"] is False
    assert manifest["audio"]["extracted"] is False
    assert manifest["audio"]["file"] is None
    assert manifest["face_detection"]["status"] == "completed"
    assert manifest["face_detection"]["model"] == "YuNet"

    assert (
        manifest["face_detection"]["frames_analyzed"]
        == result["face_detection_frames_analyzed"]
    )

def test_standardized_manifest_includes_extracted_audio(valid_av_video_bytes):
    response = client.post(
        "/api/videos/upload",
        files={
            "file": (
                "standardized_av_test.mp4",
                valid_av_video_bytes,
                "video/mp4",
            )
        },
    )

    assert response.status_code == 201

    result = response.json()

    manifest_path = (
        preprocessing_output.preprocessing_output_dir
        / result["video_id"]
        / "preprocessing_manifest.json"
    )

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    assert manifest["audio"]["available"] is True
    assert manifest["audio"]["extracted"] is True
    assert manifest["audio"]["codec"] == "aac"
    assert manifest["audio"]["sample_rate"] == 44100
    assert manifest["audio"]["channels"] == 1
    assert manifest["audio"]["file"] == result["audio_file"]

    assert manifest["frames"]["directory"] == result["frames_directory"]
    assert manifest["sampling"]["directory"] == result["sampled_frames_directory"]

def test_face_detection_is_integrated(valid_video_bytes):
    response = client.post(
        "/api/videos/upload",
        files={
            "file": (
                "face_detection_test.mp4",
                valid_video_bytes,
                "video/mp4",
            )
        },
    )

    assert response.status_code == 201

    result = response.json()

    assert result["face_detection_status"] == "completed"
    assert result["face_detection_frames_analyzed"] == result["frame_count"]
    assert result["face_detection_total_faces"] >= 0
    assert result["face_detection_manifest_file"]

    manifest_path = (
        face_detection.face_detection_output_dir
        / result["video_id"]
        / "face_detections.json"
    )

    assert manifest_path.exists()

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    assert manifest["video_id"] == result["video_id"]
    assert manifest["model"] == "YuNet"
    assert manifest["frames_analyzed"] == result["frame_count"]

    assert len(manifest["frames"]) == result["frame_count"]

    calculated_total = sum(
        frame["face_count"]
        for frame in manifest["frames"]
    )

    assert calculated_total == manifest["total_faces"]
    assert calculated_total == result["face_detection_total_faces"]
    assert calculated_total == 0


def test_face_detection_reports_missing_model(tmp_path, monkeypatch):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    (frames_dir / "frame_000000.jpg").write_bytes(b"test")

    missing_model = tmp_path / "missing_yunet.onnx"

    monkeypatch.setattr(
        face_detection,
        "face_model_path",
        missing_model,
    )

    with pytest.raises(
        face_detection.FaceDetectionError,
        match="YuNet model file was not found",
    ):
        face_detection.detect_faces_in_directory(
            frames_dir,
            uuid4(),
        )
