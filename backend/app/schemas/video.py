from uuid import UUID
from pydantic import BaseModel
class VideoUploadResponse(BaseModel):
    video_id: UUID
    filename: str | None
    status: str

    duration_seconds: float
    width: int
    height: int
    frame_rate: float

    video_codec: str
    audio_available: bool
    audio_codec: str | None

    frame_count: int
    frame_width: int
    frame_height: int
    frames_directory: str
