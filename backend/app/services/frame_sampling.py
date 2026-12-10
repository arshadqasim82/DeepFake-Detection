
import json
import shutil
from pathlib import Path
from uuid import UUID
from app.services.video_frame_extraction import project_root

sampled_frame_output_dir = project_root / "storage" / "sampled_frames"
default_sampling_fps = 1.0

class FrameSamplingError(Exception):
    """Raised when frame sampling fails."""


def sample_video_frames(
    frames_directory: Path,
    video_id: UUID,
    target_fps: float = default_sampling_fps,
) -> dict:
    if target_fps <= 0:
        raise FrameSamplingError("The sampling FPS must be greater than zero.")

    if not frames_directory.exists():
        raise FrameSamplingError("The extracted frames directory was not found.")

    timestamp_path = frames_directory / "timestamps.json"

    if not timestamp_path.exists():
        raise FrameSamplingError("The frame timestamp manifest was not found.")

    try:
        with timestamp_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)

        frame_records = manifest.get("frames", [])

        if not frame_records:
            raise FrameSamplingError("No timestamped frames are available.")

        timestamps = []

        for record in frame_records:
            timestamp = float(record["timestamp_seconds"])

            if timestamp < 0:
                raise FrameSamplingError("A frame has a negative timestamp.")

            timestamps.append(timestamp)

        if timestamps != sorted(timestamps):
            raise FrameSamplingError("Frame timestamps are not in chronological order.")

        output_dir = sampled_frame_output_dir / str(video_id)

        if output_dir.exists():
            shutil.rmtree(output_dir)

        output_dir.mkdir(parents=True, exist_ok=True)

        last_timestamp = timestamps[-1]
        target_times = []
        target_time = 0.0

        while target_time <= last_timestamp + 1e-9:
            target_times.append(target_time)
            target_time += 1.0 / target_fps

        sampled_records = []
        selected_indices = set()

        for target_time in target_times:
            closest_index = min(
                range(len(timestamps)),
                key=lambda index: abs(timestamps[index] - target_time),
            )
            if closest_index in selected_indices:
                continue

            source_record = frame_records[closest_index]
            source_path = frames_directory / source_record["filename"]

            if not source_path.is_file():
                raise FrameSamplingError(
                    f"Source frame is missing: {source_record['filename']}"
                )

            sampled_index = len(sampled_records)
            sampled_filename = f"sampled_{sampled_index:06d}.jpg"
            destination_path = output_dir / sampled_filename

            shutil.copy2(source_path, destination_path)

            sampled_records.append({
                "sampled_index": sampled_index,
                "source_frame_index": source_record["frame_index"],
                "source_filename": source_record["filename"],
                "sampled_filename": sampled_filename,
                "timestamp_seconds": timestamps[closest_index],
                "target_timestamp_seconds": target_time,
            })

            selected_indices.add(closest_index)

        if not sampled_records:
            raise FrameSamplingError("No frames could be sampled.")

        sampling_manifest = {
            "video_id": str(video_id),
            "sampling_strategy": "nearest_timestamp",
            "sampling_fps": target_fps,
            "sampled_frame_count": len(sampled_records),
            "source_frame_count": len(frame_records),
            "frames": sampled_records,
        }

        manifest_output_path = output_dir / "sampling.json"

        with manifest_output_path.open("w", encoding="utf-8") as file:
            json.dump(sampling_manifest, file, indent=4)

        try:
            relative_output_dir = output_dir.relative_to(project_root).as_posix()
            relative_manifest_path = (
                manifest_output_path.relative_to(project_root).as_posix()
            )
        except ValueError:
            relative_output_dir = output_dir.as_posix()
            relative_manifest_path = manifest_output_path.as_posix()

        return {
            "sampled_frame_count": len(sampled_records),
            "sampling_fps": target_fps,
            "sampled_frames_directory": relative_output_dir,
            "sampling_manifest_file": relative_manifest_path,
        }

    except FrameSamplingError:
        if "output_dir" in locals():
            shutil.rmtree(output_dir, ignore_errors=True)
        raise

    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        if "output_dir" in locals():
            shutil.rmtree(output_dir, ignore_errors=True)
        raise FrameSamplingError(
            "The timestamp manifest is invalid or could not be processed."
        ) from exc

    except Exception as exc:
        if "output_dir" in locals():
            shutil.rmtree(output_dir, ignore_errors=True)
        raise FrameSamplingError(
            "An unexpected error occurred during frame sampling."
        ) from exc
