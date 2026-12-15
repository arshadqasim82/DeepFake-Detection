
import json
import shutil
from pathlib import Path
from uuid import UUID
from app.services.video_frame_extraction import project_root


preprocessing_output_dir = (
    project_root / "storage" / "preprocessing_manifests"
)

manifest_schema_version = "1.1.0"


class PreprocessingOutputError(Exception):
    """Raised when standardized preprocessing output cannot be created."""


def create_preprocessing_manifest(
    video_id: UUID,
    filename: str | None,
    stored_filename: str,
    metadata: dict,
    frame_data: dict,
    audio_data: dict,
    sampling_data: dict,
    face_detection_data: dict,
) -> dict:

    output_dir = preprocessing_output_dir / str(video_id)
    manifest_path = output_dir / "preprocessing_manifest.json"

    try:
        output_dir.mkdir(parents=True, exist_ok=True)

        manifest = {
            "schema_version": manifest_schema_version,
            "video_id": str(video_id),
            "status": "ready",
            "source": {
                "original_filename": filename,
                "stored_filename": stored_filename,
            },
            "video": {
                "duration_seconds": metadata["duration_seconds"],
                "width": metadata["width"],
                "height": metadata["height"],
                "frame_rate": metadata["frame_rate"],
                "codec": metadata["video_codec"],
            },
            "frames": {
                "extracted_count": frame_data["frame_count"],
                "width": frame_data["frame_width"],
                "height": frame_data["frame_height"],
                "directory": frame_data["frames_directory"],
                "timestamp_file": frame_data["timestamp_file"],
                "timestamp_count": frame_data["timestamp_count"],
                "first_timestamp_seconds": (
                    frame_data["first_frame_timestamp_seconds"]
                ),
                "last_timestamp_seconds": (
                    frame_data["last_frame_timestamp_seconds"]
                ),
            },
            "sampling": {
                "strategy": "nearest_timestamp",
                "sampling_fps": sampling_data["sampling_fps"],
                "sampled_count": sampling_data["sampled_frame_count"],
                "directory": sampling_data["sampled_frames_directory"],
                "manifest_file": sampling_data["sampling_manifest_file"],
            },
            "audio": {
                "available": metadata["audio_available"],
                "codec": metadata["audio_codec"],
                "extracted": audio_data["audio_extracted"],
                "file": audio_data["audio_file"],
                "sample_rate": audio_data["audio_sample_rate"],
                "channels": audio_data["audio_channels"],
                "duration_seconds": audio_data["audio_duration_seconds"],
                "size_bytes": audio_data["audio_size_bytes"],
            },
            "face_detection": {
                "status": face_detection_data["face_detection_status"],
                "manifest_file": (
                    face_detection_data["face_detection_manifest_file"]
                ),
                "frames_analyzed": (
                    face_detection_data["face_detection_frames_analyzed"]
                ),
                "total_faces": (
                    face_detection_data["face_detection_total_faces"]
                ),
                "model": "YuNet",
            },            
        }

        temporary_path = output_dir / "preprocessing_manifest.tmp"

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=4, ensure_ascii=False)
            file.write("\n")

        temporary_path.replace(manifest_path)

        try:
            manifest_relative_path = (
                manifest_path.relative_to(project_root).as_posix()
            )
        except ValueError:
            manifest_relative_path = manifest_path.as_posix()

        return {
            "preprocessing_manifest_file": manifest_relative_path,
            "preprocessing_status": "ready",
        }

    except Exception as exc:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise PreprocessingOutputError(
            "Could not create the standardized preprocessing manifest."
        ) from exc
