import json
import subprocess
from fractions import Fraction
from pathlib import Path

class VideoMetadataError(Exception):
    """Raised when video metadata cannot be extracted."""


def _parse_frame_rate(value: str | None) -> float:
    if not value or value == "0/0":
        return 0.0
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return 0.0


def extract_video_metadata(file_path: Path) -> dict:
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries",
                (
                    "format=duration:"
                    "stream=codec_type,codec_name,width,height,"
                    "avg_frame_rate,r_frame_rate,duration"
                ),
                "-of", "json",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    except subprocess.TimeoutExpired as exc:
        raise VideoMetadataError(
            "Video metadata extraction timed out."
        ) from exc

    except OSError as exc:
        raise VideoMetadataError(
            "Unable to execute FFprobe."
        ) from exc

    if result.returncode != 0:
        raise VideoMetadataError(
            "FFprobe could not read the video metadata."
        )

    try:
        metadata = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise VideoMetadataError(
            "FFprobe returned invalid metadata."
        ) from exc

    streams = metadata.get("streams", [])

    video_streams = [
        stream for stream in streams
        if stream.get("codec_type") == "video"
    ]

    audio_streams = [
        stream for stream in streams
        if stream.get("codec_type") == "audio"
    ]

    if not video_streams:
        raise VideoMetadataError(
            "No video stream was found."
        )

    video = video_streams[0]
    duration = metadata.get("format", {}).get("duration")

    if duration is None:
        duration = video.get("duration")

    try:
        duration_seconds = float(duration)
    except (TypeError, ValueError):
        raise VideoMetadataError(
            "Unable to determine video duration."
        )

    if duration_seconds < 0:
        raise VideoMetadataError(
            "Invalid video duration."
        )

    frame_rate = _parse_frame_rate(
        video.get("avg_frame_rate")
    )

    if frame_rate == 0:
        frame_rate = _parse_frame_rate(
            video.get("r_frame_rate")
        )

    audio_available = bool(audio_streams)

    return {
        "duration_seconds": duration_seconds,
        "width": video.get("width"),
        "height": video.get("height"),
        "frame_rate": frame_rate,
        "video_codec": video.get("codec_name"),
        "audio_available": audio_available,
        "audio_codec": (
            audio_streams[0].get("codec_name")
            if audio_available
            else None
        ),
    }
