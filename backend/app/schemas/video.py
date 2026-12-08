from uuid import UUID
from pydantic import BaseModel

class VideoUploadResponse(BaseModel):
    video_id: UUID
    filename: str | None
    status: str