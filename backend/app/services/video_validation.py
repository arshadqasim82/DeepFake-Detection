import json
import shutil
import subprocess
from pathlib import Path


supported_extensions = {
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
    ".m4v",
}


class VideoValidationError(Exception):
    """Raised when an uploaded file fails video validation."""

def validate_file_extension(filename: str | None) -> None:
    if not filename:
        raise VideoValidationError("A filename must be provided.")

    extension = Path(filename).suffix.lower()

    if extension not in supported_extensions:
        raise VideoValidationError(
            f"Unsupported file extension '{extension}'. "
            f"Supported formats: {', '.join(sorted(supported_extensions))}."
        )


def validate_video_file(file_path: Path) -> None:
    if not file_path.exists():
        raise VideoValidationError("Uploaded file could not be found.")

    if file_path.stat().st_size == 0:
        raise VideoValidationError("The uploaded file is empty.")

    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        raise VideoValidationError(
            "FFmpeg and FFprobe must be installed and available in PATH."
        )

    try:
        probe_result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=format_name:stream=codec_type",
                "-of", "json",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    except subprocess.TimeoutExpired:
        raise VideoValidationError(
            "Video inspection timed out."
        )

    except OSError:
        raise VideoValidationError(
            "Unable to run FFprobe."
        )

    if probe_result.returncode != 0:
        raise VideoValidationError(
            "The uploaded file is not a readable video or is corrupted."
        )

    try:
        metadata = json.loads(probe_result.stdout)
    except json.JSONDecodeError:
        raise VideoValidationError(
            "Unable to read the uploaded video's format information."
        )

    video_streams = [
        stream
        for stream in metadata.get("streams", [])
        if stream.get("codec_type") == "video"
    ]

    if not video_streams:
        raise VideoValidationError(
            "The uploaded file does not contain a video stream."
        )

    if not metadata.get("format", {}).get("format_name"):
        raise VideoValidationError(
            "The uploaded file has an unrecognised video format."
        )

    try:
        decode_result = subprocess.run(
            [
                "ffmpeg",
                "-v", "error",
                "-i", str(file_path),
                "-map", "0:v:0",
                "-frames:v", "1",
                "-f", "image2pipe",
                "-vcodec", "png",
                "pipe:1",
            ],
            capture_output=True,
            timeout=60,
            check=False,
        )

    except subprocess.TimeoutExpired:
        raise VideoValidationError(
            "Video frame decoding timed out."
        )

    except OSError:
        raise VideoValidationError(
            "Unable to run FFmpeg."
        )

    if decode_result.returncode != 0 or not decode_result.stdout:
        raise VideoValidationError(
            "The video stream could not be decoded."
        )

def validate_video_integrity(file_path: Path) -> None:
    if not file_path.exists():
        raise VideoValidationError("The uploaded video could not be found.")

    ffmpeg_path = shutil.which("ffmpeg")

    if ffmpeg_path is None:
        raise VideoValidationError(
            "FFmpeg is not installed or not available in PATH."
        )

    command = [
        ffmpeg_path,
        "-hide_banner",
        "-v", "error",
        "-xerror",
        "-i", str(file_path),
        "-map", "0:v:0",
        "-map", "0:a?",
        "-f", "null",
        "-",
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )

        if result.returncode != 0:
            raise VideoValidationError(
                "The video is corrupted, incomplete, or contains "
                "unsupported media streams."
            )

        if result.stderr.strip():
            raise VideoValidationError(
                "The video contains decoding errors and cannot be "
                "processed reliably."
            )

    except subprocess.TimeoutExpired as exc:
        raise VideoValidationError(
            "Video integrity checking exceeded the allowed time."
        ) from exc

    except VideoValidationError:
        raise

    except Exception as exc:
        raise VideoValidationError(
            "An unexpected error occurred while checking video integrity."
        ) from exc
