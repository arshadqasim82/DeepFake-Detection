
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


def iter_frame_timestamps(file_path: Path):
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
        "frame=best_effort_timestamp_time:frame_side_data=",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(file_path),
    ]

    process = None

    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )

        if process.stdout is None:
            raise FrameExtractionError(
                "Unable to read timestamps from FFprobe."
            )

        for line in process.stdout:
            value = line.strip()

            if not value:
                continue

            if value == "N/A":
                raise FrameExtractionError(
                    "A video frame is missing its presentation timestamp."
                )

            try:
                yield float(value)
            except ValueError as exc:
                raise FrameExtractionError(
                    "FFprobe returned an invalid frame timestamp."
                ) from exc

        stderr_output = (
            process.stderr.read()
            if process.stderr is not None
            else ""
        )

        return_code = process.wait()

        if return_code != 0:
            raise FrameExtractionError(
                "FFprobe could not retrieve video frame timestamps."
            )

        if stderr_output.strip():
            raise FrameExtractionError(
                "FFprobe reported an error while retrieving timestamps."
            )

    except FrameExtractionError:
        raise

    except Exception as exc:
        raise FrameExtractionError(
            "An unexpected error occurred while retrieving frame timestamps."
        ) from exc

    finally:
        if process is not None:
            if process.poll() is None:
                process.terminate()
                process.wait()

            if process.stdout is not None:
                process.stdout.close()

            if process.stderr is not None:
                process.stderr.close()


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

    output_dir = frame_output_dir / str(video_id)

    if output_dir.exists():
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(file_path))

    if not capture.isOpened():
        shutil.rmtree(output_dir, ignore_errors=True)
        raise FrameExtractionError("Unable to open the video.")

    timestamp_iterator = iter_frame_timestamps(file_path)

    frame_count = 0
    frame_width = None
    frame_height = None
    first_timestamp = None
    last_timestamp = None
    previous_timestamp = None

    manifest_path = output_dir / "timestamps.json"

    try:
        with manifest_path.open("w", encoding="utf-8") as manifest_file:
            manifest_file.write(
                "{"
                f'"video_id": {json.dumps(str(video_id))},'
                '"timestamp_unit": "seconds",'
                '"frames": ['
            )

            while True:
                success, frame = capture.read()

                if not success:
                    break

                if frame is None or frame.size == 0:
                    raise FrameExtractionError(
                        f"Failed to decode frame {frame_count}."
                    )

                try:
                    timestamp = next(timestamp_iterator)
                except StopIteration as exc:
                    raise FrameExtractionError(
                        "More frames were decoded than timestamps were retrieved."
                    ) from exc

                if timestamp < 0:
                    raise FrameExtractionError(
                        f"Frame {frame_count} has a negative timestamp."
                    )

                if (
                    previous_timestamp is not None
                    and timestamp < previous_timestamp
                ):
                    raise FrameExtractionError(
                        "Video frame timestamps are not in chronological order."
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

                record = {
                    "frame_index": frame_count,
                    "filename": frame_filename,
                    "timestamp_seconds": timestamp,
                }

                if frame_count > 0:
                    manifest_file.write(",")

                json.dump(record, manifest_file)

                if first_timestamp is None:
                    first_timestamp = timestamp

                last_timestamp = timestamp
                previous_timestamp = timestamp
                frame_count += 1

                del frame

            if frame_count == 0:
                raise FrameExtractionError(
                    "No video frames could be extracted."
                )

            try:
                next(timestamp_iterator)
            except StopIteration:
                pass
            else:
                raise FrameExtractionError(
                    "More timestamps were retrieved than frames were decoded."
                )

            manifest_file.write(
                f'],"frame_count": {frame_count}'
                "}"
            )

        return {
            "frame_count": frame_count,
            "frame_width": frame_width,
            "frame_height": frame_height,
            "frames_directory": get_output_path(output_dir),
            "timestamp_file": get_output_path(manifest_path),
            "timestamp_count": frame_count,
            "first_frame_timestamp_seconds": first_timestamp,
            "last_frame_timestamp_seconds": last_timestamp,
        }

    except FrameExtractionError:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise

    except Exception as exc:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise FrameExtractionError(
            "An unexpected error occurred during memory-efficient frame extraction."
        ) from exc

    finally:
        capture.release()
