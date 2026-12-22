import hashlib
import json
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.config import (
    FACE_DETECTOR_PATH,
    FRAME_SAMPLE_SECONDS,
    MAX_SAMPLED_FRAMES,
    MAX_VIDEO_SECONDS,
)

FACE_MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
FACE_REFERENCE_POINTS = np.asarray(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)
FACE_CROP_SIZE = 112


class MediaProcessingError(RuntimeError):
    pass


def probe_video(path: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise MediaProcessingError(
            "FFprobe is required. Install FFmpeg and add its bin directory to PATH."
        )
    try:
        completed = subprocess.run(
            [
                ffprobe, "-v", "error", "-show_format", "-show_streams",
                "-of", "json", str(path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaProcessingError("Video metadata inspection timed out.") from exc
    except OSError as exc:
        raise MediaProcessingError(f"Unable to start FFprobe: {exc}") from exc
    if completed.returncode != 0:
        detail = completed.stderr.strip()[:500] or "Unknown FFprobe error."
        raise MediaProcessingError(f"Unsupported or corrupted video: {detail}")
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise MediaProcessingError("FFprobe returned invalid metadata.") from exc

    streams = result.get("streams", [])
    video_stream = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    if video_stream is None:
        raise MediaProcessingError("The uploaded file does not contain a video stream.")
    try:
        duration = float(video_stream.get("duration") or result.get("format", {}).get("duration"))
        width, height = int(video_stream["width"]), int(video_stream["height"])
    except (TypeError, ValueError, KeyError) as exc:
        raise MediaProcessingError("Video metadata is incomplete or invalid.") from exc
    if not np.isfinite(duration) or duration <= 0:
        raise MediaProcessingError("Video duration must be positive.")
    if duration > MAX_VIDEO_SECONDS:
        raise MediaProcessingError(
            f"Video is {duration:.1f} seconds; this installation limits processing to "
            f"{MAX_VIDEO_SECONDS} seconds."
        )
    frame_rate = _parse_frame_rate(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate"))
    audio_stream = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    return {
        "duration_seconds": round(duration, 3),
        "width": width,
        "height": height,
        "frame_rate": round(frame_rate, 3),
        "video_codec": video_stream.get("codec_name"),
        "pixel_format": video_stream.get("pix_fmt"),
        "audio_available": audio_stream is not None,
        "audio_codec": audio_stream.get("codec_name") if audio_stream else None,
        "container": result.get("format", {}).get("format_name"),
    }


def _parse_frame_rate(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        numerator, denominator = value.split("/", 1)
        divisor = float(denominator)
        return float(numerator) / divisor if divisor else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def extract_video_evidence(path: Path, output_dir: Path, duration: float) -> dict[str, Any]:
    frames_dir = output_dir / "frames"
    faces_dir = output_dir / "faces"
    frames_dir.mkdir(parents=True, exist_ok=True)
    faces_dir.mkdir(parents=True, exist_ok=True)

    detector = _load_face_detector()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise MediaProcessingError("OpenCV could not open the uploaded video.")

    records: list[dict[str, Any]] = []
    face_records: list[dict[str, Any]] = []
    frame_hashes: list[str] = []
    brightness: list[float] = []
    sampled_seconds = np.arange(0.0, duration, FRAME_SAMPLE_SECONDS)
    if len(sampled_seconds) > MAX_SAMPLED_FRAMES:
        sampled_seconds = np.linspace(0.0, max(0.0, duration - 0.05), MAX_SAMPLED_FRAMES)
    try:
        for sample_index, timestamp in enumerate(sampled_seconds):
            capture.set(cv2.CAP_PROP_POS_MSEC, float(timestamp) * 1000)
            success, frame = capture.read()
            if not success or frame is None or frame.size == 0:
                continue
            height, width = frame.shape[:2]
            scale = min(1.0, 960 / max(width, height))
            if scale < 1:
                frame = cv2.resize(frame, (round(width * scale), round(height * scale)))
            frame_name = f"frame_{sample_index:04d}.jpg"
            frame_path = frames_dir / frame_name
            if not cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                raise MediaProcessingError(f"Could not save sampled frame {frame_name}.")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness.append(float(gray.mean()))
            small_gray = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
            frame_hashes.append(hashlib.sha256(small_gray.tobytes()).hexdigest())
            detector.setInputSize((frame.shape[1], frame.shape[0]))
            _, faces = detector.detect(frame)
            frame_faces = []
            frame_height, frame_width = frame.shape[:2]
            detections = [] if faces is None else sorted(
                faces,
                key=lambda item: float(item[2] * item[3]),
                reverse=True,
            )[:5]
            for face_index, detection in enumerate(detections):
                x, y, face_width, face_height = detection[:4]
                aligned = align_yunet_face(frame, detection)
                if aligned is None:
                    continue
                x, y = max(0, int(x)), max(0, int(y))
                face_width, face_height = int(face_width), int(face_height)
                x2, y2 = min(frame_width, x + face_width), min(frame_height, y + face_height)
                face_name = f"face_{sample_index:04d}_{face_index:02d}.jpg"
                face_path = faces_dir / face_name
                if not cv2.imwrite(
                    str(face_path),
                    aligned,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                ):
                    raise MediaProcessingError(f"Could not save aligned face {face_name}.")
                item = {
                    "timestamp_seconds": round(float(timestamp), 3),
                    "face_index": face_index,
                    "path": str(face_path),
                    "bbox": [x, y, max(0, x2 - x), max(0, y2 - y)],
                    "confidence": round(float(detection[14]), 6),
                }
                frame_faces.append(item)
                face_records.append(item)
            records.append({
                "frame_index": sample_index,
                "timestamp_seconds": round(float(timestamp), 3),
                "filename": frame_name,
                "face_count": len(frame_faces),
            })
    finally:
        capture.release()

    timestamps = [item["timestamp_seconds"] for item in face_records if item["face_index"] == 0]
    return {
        "duration_seconds": duration,
        "frames": records,
        "faces": face_records,
        "dominant_face_sequence": [
            item for item in face_records if item["face_index"] == 0
        ],
        "sampled_frame_count": len(records),
        "face_count": len(face_records),
        "mean_frame_brightness": round(float(np.mean(brightness)), 2) if brightness else None,
        "adjacent_duplicate_frame_ratio": _adjacent_duplicate_ratio(frame_hashes),
        "face_timestamps": timestamps,
        "frames_directory": str(frames_dir),
    }


def _load_face_detector():
    if not FACE_DETECTOR_PATH.is_file():
        raise MediaProcessingError(
            f"YuNet face detector weights are missing: {FACE_DETECTOR_PATH}"
        )
    digest = hashlib.sha256()
    with FACE_DETECTOR_PATH.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != FACE_MODEL_SHA256:
        raise MediaProcessingError("YuNet face detector checksum validation failed.")
    if not hasattr(cv2, "FaceDetectorYN"):
        raise MediaProcessingError("Install a recent OpenCV build with FaceDetectorYN support.")
    try:
        detector = cv2.FaceDetectorYN.create(
            str(FACE_DETECTOR_PATH), "", (320, 320), 0.8, 0.3, 5000
        )
    except cv2.error as exc:
        raise MediaProcessingError(f"Could not initialize YuNet face detection: {exc}") from exc
    if detector is None:
        raise MediaProcessingError("OpenCV did not create the YuNet face detector.")
    return detector


def align_yunet_face(frame: np.ndarray, detection: np.ndarray) -> np.ndarray | None:
    points = np.asarray(detection[4:14], dtype=np.float32).reshape(5, 2)
    if not np.isfinite(points).all() or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
        return None
    matrix, _ = cv2.estimateAffinePartial2D(
        points, FACE_REFERENCE_POINTS, method=cv2.LMEDS
    )
    if matrix is None or not np.isfinite(matrix).all():
        return None
    return cv2.warpAffine(
        frame,
        matrix,
        (FACE_CROP_SIZE, FACE_CROP_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _adjacent_duplicate_ratio(frame_hashes: list[str]) -> float | None:
    if len(frame_hashes) < 2:
        return None
    duplicates = sum(a == b for a, b in zip(frame_hashes, frame_hashes[1:]))
    return round(duplicates / (len(frame_hashes) - 1), 4)


def extract_audio(path: Path, output_dir: Path) -> Path | None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise MediaProcessingError(
            "FFmpeg is required. Install FFmpeg and add its bin directory to PATH."
        )
    output = output_dir / "audio.wav"
    try:
        completed = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(path), "-map", "0:a:0", "-vn",
                "-ac", "1", "-ar", "16000", "-t", str(MAX_VIDEO_SECONDS),
                "-c:a", "pcm_s16le", str(output),
            ],
            capture_output=True,
            text=True,
            timeout=MAX_VIDEO_SECONDS + 30,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaProcessingError("Audio extraction timed out.") from exc
    except OSError as exc:
        raise MediaProcessingError(f"Unable to start FFmpeg: {exc}") from exc
    if completed.returncode != 0:
        detail = completed.stderr.strip()[:500]
        if "matches no streams" in detail or "does not contain any stream" in detail:
            return None
        raise MediaProcessingError(f"Audio extraction failed: {detail or 'unknown FFmpeg error'}")
    if not output.is_file() or output.stat().st_size == 0:
        return None
    return output


def load_audio_samples(path: Path) -> tuple[np.ndarray, int]:
    try:
        with wave.open(str(path), "rb") as audio_file:
            sample_rate = audio_file.getframerate()
            channels = audio_file.getnchannels()
            sample_width = audio_file.getsampwidth()
            raw_audio = audio_file.readframes(audio_file.getnframes())
    except (OSError, wave.Error) as exc:
        raise MediaProcessingError(f"Could not read extracted audio: {exc}") from exc
    if sample_width != 2 or channels != 1 or sample_rate != 16000:
        raise MediaProcessingError("Extracted WAV must be mono, 16-bit PCM at 16 kHz.")
    samples = np.frombuffer(raw_audio, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, sample_rate


def technical_findings(metadata: dict[str, Any], video: dict[str, Any]) -> dict[str, Any]:
    findings = []
    if metadata["width"] < 480 or metadata["height"] < 360:
        findings.append({
            "type": "low_resolution",
            "severity": "informational",
            "detail": "Resolution may limit the reliability of face-level analysis.",
        })
    duplicate_ratio = video["adjacent_duplicate_frame_ratio"]
    if duplicate_ratio is not None and duplicate_ratio > 0.25:
        findings.append({
            "type": "repeated_sampled_frames",
            "severity": "review",
            "detail": "A notable share of adjacent sampled frames were pixel-identical.",
        })
    return {
        "status": "completed",
        "resolution": f"{metadata['width']}x{metadata['height']}",
        "frame_rate": metadata["frame_rate"],
        "video_codec": metadata["video_codec"],
        "container": metadata["container"],
        "sampled_frame_brightness_mean": video["mean_frame_brightness"],
        "adjacent_duplicate_frame_ratio": duplicate_ratio,
        "findings": findings,
        "limitation": "Metadata and duplicate-frame checks are indicators, not authenticity classifications.",
    }
