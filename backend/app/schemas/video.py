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

    audio_extracted: bool
    audio_file: str | None
    audio_sample_rate: int | None
    audio_channels: int | None
    audio_duration_seconds: float | None
    audio_size_bytes: int | None

    timestamp_file: str
    timestamp_count: int
    first_frame_timestamp_seconds: float
    last_frame_timestamp_seconds: float

    sampled_frame_count: int
    sampling_fps: float
    sampled_frames_directory: str
    sampling_manifest_file: str

    preprocessing_manifest_file: str
    preprocessing_status: str
