import subprocess
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.services import video_upload

client = TestClient(app)

@pytest.fixture
def valid_video_bytes(tmp_path):
    video_path = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-f", "lavfi",
            "-i", "color=c=black:s=64x64:r=2",
            "-t", "1",
            "-an",
            "-c:v", "mpeg4",
            "-y",
            str(video_path),
        ],
        check=True,
        capture_output=True,
    )

    return video_path.read_bytes()


def test_video_upload_success(tmp_path, monkeypatch, valid_video_bytes):
    monkeypatch.setattr(video_upload, "upload_dir", tmp_path)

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
    saved_files = list(tmp_path.glob("*.upload"))
    assert len(saved_files) == 1
    assert saved_files[0].read_bytes() == valid_video_bytes


def test_multiple_uploads_receive_unique_ids(
    tmp_path,
    monkeypatch,
    valid_video_bytes,
):
    monkeypatch.setattr(video_upload, "upload_dir", tmp_path)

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
    assert len(list(tmp_path.glob("*.upload"))) == 2


def test_rejects_unsupported_extension(tmp_path, monkeypatch):
    monkeypatch.setattr(video_upload, "upload_dir", tmp_path)

    response = client.post(
        "/api/videos/upload",
        files={
            "file": ("document.txt", b"some text", "text/plain")
        },
    )

    assert response.status_code == 400
    assert "Unsupported file extension" in response.json()["detail"]
    assert len(list(tmp_path.iterdir())) == 0


def test_rejects_non_video_file(tmp_path, monkeypatch):
    monkeypatch.setattr(video_upload, "upload_dir", tmp_path)

    response = client.post(
        "/api/videos/upload",
        files={
            "file": ("fake.mp4", b"this is not a video", "video/mp4")
        },
    )

    assert response.status_code == 400
    assert len(list(tmp_path.iterdir())) == 0


def test_rejects_empty_file(tmp_path, monkeypatch):
    monkeypatch.setattr(video_upload, "upload_dir", tmp_path)

    response = client.post(
        "/api/videos/upload",
        files={
            "file": ("empty.mp4", b"", "video/mp4")
        },
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()
    assert len(list(tmp_path.iterdir())) == 0
