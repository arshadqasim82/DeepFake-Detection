import subprocess
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.services import video_upload, video_frame_extraction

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
        command.extend(["-c:a", "aac"])

    command.extend(["-y", str(path)])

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


def test_video_upload_success(tmp_path, valid_video_bytes):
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

    frames_dir = (
        video_frame_extraction.project_root
        / result["frames_directory"]
    )

    frames_dir = (
        video_frame_extraction.frame_output_dir
        / result["video_id"]
    )

    extracted_frames = sorted(frames_dir.glob("frame_*.jpg"))

    assert len(extracted_frames) == result["frame_count"]
    assert extracted_frames[0].name == "frame_000000.jpg"

    saved_files = list(video_upload.upload_dir.glob("*.upload"))

    assert len(saved_files) == 1
    assert saved_files[0].read_bytes() == valid_video_bytes


def test_extracts_audio_metadata(valid_av_video_bytes):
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
    assert result["frame_count"] > 0


def test_multiple_uploads_receive_unique_ids(valid_video_bytes):
    first = client.post(
        "/api/videos/upload",
        files={
            "file": ("first.mp4", valid_video_bytes, "video/mp4")
        },
    )

    second = client.post(
        "/api/videos/upload",
        files={
            "file": ("second.mp4", valid_video_bytes, "video/mp4")
        },
    )

    assert first.status_code == 201
    assert second.status_code == 201

    assert first.json()["video_id"] != second.json()["video_id"]

    saved_files = list(video_upload.upload_dir.glob("*.upload"))

    assert len(saved_files) == 2


def test_rejects_unsupported_extension():
    response = client.post(
        "/api/videos/upload",
        files={
            "file": ("document.txt", b"some text", "text/plain")
        },
    )

    assert response.status_code == 400
    assert "Unsupported file extension" in response.json()["detail"]


def test_rejects_non_video_file():
    response = client.post(
        "/api/videos/upload",
        files={
            "file": ("fake.mp4", b"this is not a video", "video/mp4")
        },
    )

    assert response.status_code == 400
    assert len(list(video_upload.upload_dir.iterdir())) == 0


def test_rejects_empty_file():
    response = client.post(
        "/api/videos/upload",
        files={
            "file": ("empty.mp4", b"", "video/mp4")
        },
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()
    assert len(list(video_upload.upload_dir.iterdir())) == 0
