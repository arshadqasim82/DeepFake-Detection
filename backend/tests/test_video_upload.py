from fastapi.testclient import TestClient
from app.main import app
from app.services import video_upload

client = TestClient(app)

def test_video_upload_success(tmp_path, monkeypatch):
    monkeypatch.setattr(video_upload, "upload_dir", tmp_path)
    video_content = b"test-video-content"
    response = client.post(
        "/api/videos/upload",
        files={
            "file": (
                "sample.mp4",
                video_content,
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
    assert saved_files[0].read_bytes() == video_content


def test_multiple_uploads_receive_unique_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(video_upload, "upload_dir", tmp_path)

    first = client.post(
        "/api/videos/upload",
        files={"file": ("first.mp4", b"video-one", "video/mp4")},
    )
    second = client.post(
        "/api/videos/upload",
        files={"file": ("second.mp4", b"video-two", "video/mp4")},
    )

    assert first.status_code == 201
    assert second.status_code == 201
    assert first.json()["video_id"] != second.json()["video_id"]
    assert len(list(tmp_path.glob("*.upload"))) == 2
