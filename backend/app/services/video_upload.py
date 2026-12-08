from pathlib import Path
from uuid import UUID, uuid4
from fastapi import UploadFile

project_root = Path(__file__).resolve().parents[3]
upload_dir = project_root / "storage" / "uploads"
chunk_size = 5 * 1024 * 1024


async def save_uploaded_video(upload: UploadFile) -> tuple[UUID, str]:
    upload_dir.mkdir(parents=True, exist_ok=True)
    video_id = uuid4()
    stored_filename = f"{video_id}.upload"
    destination = upload_dir / stored_filename

    try:
        with destination.open("wb") as output_file:
            while chunk := await upload.read(chunk_size):
                output_file.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()

    return video_id, stored_filename
