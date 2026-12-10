import json
import shutil
import subprocess
from pathlib import Path
from uuid import UUID
import cv2

project_root = Path(__file__).resolve().parents[3]
frame_output_dir = project_root / "storage" / "extracted_frames"


class FrameExtractionError(Exception):
    """Raised when video frame extraction fails."""


def get_frame_timestamps(file_path: Path) -> list[float]:
    ffprobe_path = shutil.which("ffprobe")
    if ffprobe_path is None:
        raise FrameExtractionError(
            "FFprobe is not installed or not available in PATH."
        )

    command = [
        ffprobe_path,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_frames",
        "-show_entries",
        "frame=best_effort_timestamp_time,pts_time",
        "-of", "json",
        str(file_path),
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode != 0:
            raise FrameExtractionError(
                "FFprobe could not retrieve video frame timestamps."
            )

        data = json.loads(result.stdout)
        frames = data.get("frames", [])

        timestamps = []

        for frame in frames:
            timestamp = frame.get("best_effort_timestamp_time")

            if timestamp is None:
                timestamp = frame.get("pts_time")

            if timestamp is None:
                raise FrameExtractionError(
                    "A video frame is missing its presentation timestamp."
                )

            timestamps.append(float(timestamp))

        if not timestamps:
            raise FrameExtractionError(
                "No frame timestamps could be retrieved."
            )

        return timestamps

    except FrameExtractionError:
        raise
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        raise FrameExtractionError(
            "The video frame timestamps could not be parsed."
        ) from exc
    except Exception as exc:
        raise FrameExtractionError(
            "An unexpected error occurred while retrieving frame timestamps."
        ) from exc


def get_output_path(output_path: Path) -> str:
    try:
        return output_path.relative_to(project_root).as_posix()
    except ValueError:
        return output_path.as_posix()


def extract_video_frames(file_path: Path, video_id: UUID) -> dict:
    if not file_path.exists():
        raise FrameExtractionError(
            "The source video could not be found."
        )

    timestamps = get_frame_timestamps(file_path)

    output_dir = frame_output_dir / str(video_id)

    if output_dir.exists():
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(file_path))

    if not capture.isOpened():
        shutil.rmtree(output_dir, ignore_errors=True)
        raise FrameExtractionError("Unable to open the video.")

    frame_count = 0
    frame_width = None
    frame_height = None
    frame_records = []

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            if frame is None or frame.size == 0:
                raise FrameExtractionError(
                    f"Failed to decode frame {frame_count}."
                )

            if frame_count >= len(timestamps):
                raise FrameExtractionError(
                    "More frames were decoded than timestamps were retrieved."
                )

            height, width = frame.shape[:2]

            if frame_width is None:
                frame_width = width
                frame_height = height

            frame_filename = f"frame_{frame_count:06d}.jpg"
            frame_path = output_dir / frame_filename

            saved = cv2.imwrite(str(frame_path), frame)

            if not saved:
                raise FrameExtractionError(
                    f"Failed to save frame {frame_count}."
                )

            timestamp = timestamps[frame_count]

            frame_records.append({
                "frame_index": frame_count,
                "filename": frame_filename,
                "timestamp_seconds": timestamp,
            })

            frame_count += 1

        if frame_count == 0:
            raise FrameExtractionError(
                "No video frames could be extracted."
            )

        if frame_count != len(timestamps):
            raise FrameExtractionError(
                "The number of extracted frames does not match "
                "the number of retrieved timestamps."
            )

        manifest_path = output_dir / "timestamps.json"

        manifest = {
            "video_id": str(video_id),
            "frame_count": frame_count,
            "timestamp_unit": "seconds",
            "frames": frame_records,
        }

        with manifest_path.open("w", encoding="utf-8") as manifest_file:
            json.dump(
                manifest,
                manifest_file,
                indent=4,
            )

        return {
            "frame_count": frame_count,
            "frame_width": frame_width,
            "frame_height": frame_height,
            "frames_directory": get_output_path(output_dir),
            "timestamp_file": get_output_path(manifest_path),
            "timestamp_count": len(frame_records),
            "first_frame_timestamp_seconds": timestamps[0],
            "last_frame_timestamp_seconds": timestamps[-1],
        }

    except FrameExtractionError:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise

    except Exception as exc:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise FrameExtractionError(
            "An unexpected error occurred during frame extraction."
        ) from exc

    finally:
        capture.release()
