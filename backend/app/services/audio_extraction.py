import shutil
import subprocess
import wave
from pathlib import Path
from uuid import UUID

project_root = Path(__file__).resolve().parents[3]
audio_output_dir = project_root / "storage" / "extracted_audio"


class AudioExtractionError(Exception):
    """Raised when audio extraction fails."""


def extract_audio_track(file_path: Path, video_id: UUID) -> dict:
    if not file_path.exists():
        raise AudioExtractionError("The source video could not be found.")

    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path is None:
        raise AudioExtractionError("FFmpeg is not installed or not available in PATH.")

    output_dir = audio_output_dir / str(video_id)
    output_path = output_dir / "audio.wav"

    if output_dir.exists():
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(file_path),
        "-map", "0:a:0",
        "-vn",
        "-c:a", "pcm_s16le",
        "-y",
        str(output_path),
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )

        if result.returncode != 0:
            raise AudioExtractionError(
                "FFmpeg could not extract the audio track."
            )

        if not output_path.exists() or output_path.stat().st_size == 0:
            raise AudioExtractionError("The extracted audio file is empty.")

        with wave.open(str(output_path), "rb") as audio:
            sample_rate = audio.getframerate()
            channels = audio.getnchannels()
            sample_width = audio.getsampwidth()
            frame_count = audio.getnframes()
            duration_seconds = frame_count / sample_rate

        if sample_rate <= 0 or channels <= 0 or frame_count <= 0:
            raise AudioExtractionError("The extracted audio contains invalid data.")

        return {
            "audio_extracted": True,
            "audio_file": output_path.relative_to(project_root).as_posix(),
            "audio_sample_rate": sample_rate,
            "audio_channels": channels,
            "audio_duration_seconds": duration_seconds,
            "audio_size_bytes": output_path.stat().st_size,
        }

    except AudioExtractionError:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise AudioExtractionError(
            "An unexpected error occurred during audio extraction."
        ) from exc
