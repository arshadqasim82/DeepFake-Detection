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

    face_detection_manifest_file: str
    face_detection_frames_analyzed: int
    face_detection_total_faces: int
    face_detection_status: str
    
    face_bounding_boxes_file: str
    face_bounding_boxes_frames_analyzed: int
    face_bounding_boxes_total: int
    face_bounding_boxes_clipped: int
    face_bounding_boxes_invalid: int
    face_bounding_boxes_status: str

    face_landmarks_file: str
    face_landmarks_frames_analyzed: int
    face_landmarks_total_faces: int
    face_landmarks_invalid: int
    face_landmarks_outside_image: int
    face_landmarks_status: str

    face_alignment_file: str | None = None
    face_alignment_frames_analyzed: int | None = None
    face_alignment_total_faces: int | None = None
    face_alignment_aligned_faces: int | None = None
    face_alignment_invalid: int | None = None
    face_alignment_status: str | None = None


    face_crops_file: str | None = None
    face_crops_frames_analyzed: int | None = None
    face_crops_total_faces: int | None = None
    face_crops_extracted: int | None = None
    face_crops_invalid: int | None = None
    face_crops_status: str | None = None

    face_tracking_file: str | None = None
    face_tracking_frames_analyzed: int | None = None
    face_tracking_total_detections: int | None = None
    face_tracking_total_tracks: int | None = None
    face_tracking_invalid_detections: int | None = None
    face_tracking_status: str | None = None

    face_timestamps_file: str | None = None
    face_timestamps_frames_analyzed: int | None = None
    face_timestamps_total_detections: int | None = None
    face_timestamps_associated: int | None = None
    face_timestamps_missing: int | None = None
    face_timestamps_status: str | None = None

    multiple_faces_file: str | None = None
    multiple_faces_frames_analyzed: int | None = None
    multiple_faces_total_detections: int | None = None
    multiple_faces_unique_tracks: int | None = None
    multiple_faces_frames_with_multiple: int | None = None
    multiple_faces_maximum_in_frame: int | None = None
    multiple_faces_invalid: int | None = None
    multiple_faces_status: str | None = None
    
    face_occlusion_file: str | None = None
    face_occlusion_frames_analyzed: int | None = None
    face_occlusion_faces_analyzed: int | None = None
    face_occlusion_possible_obstructions: int | None = None
    face_occlusion_unknown: int | None = None
    face_occlusion_status: str | None = None
    
    face_tracking_report_file: str | None = None
    face_tracking_report_frames_analyzed: int | None = None
    face_tracking_report_total_detections: int | None = None
    face_tracking_report_total_tracks: int | None = None
    face_tracking_report_missing_confidence: int | None = None
    face_tracking_report_missing_match_score: int | None = None
    face_tracking_report_status: str | None = None






