from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from app.core.config import MAX_SAMPLED_FRAMES, MODEL_ROOT
from app.models import MODEL_TYPES
from app.services.media import load_audio_samples


class ModelArtifactError(RuntimeError):
    pass


def model_readiness() -> dict[str, bool]:
    return {
        branch: (MODEL_ROOT / f"{branch}.pt").is_file()
        for branch in MODEL_TYPES
    }


def load_models() -> tuple[dict[str, torch.nn.Module], dict[str, dict[str, Any]]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models: dict[str, torch.nn.Module] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for branch, model_type in MODEL_TYPES.items():
        checkpoint_path = MODEL_ROOT / f"{branch}.pt"
        if not checkpoint_path.is_file():
            continue
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
                raise ValueError("Checkpoint does not contain a state_dict.")
            model = model_type()
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model.to(device).eval()
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            raise ModelArtifactError(
                f"Could not load the {branch} checkpoint at {checkpoint_path}: {exc}"
            ) from exc
        models[branch] = model
        metadata[branch] = {
            "checkpoint": checkpoint_path.name,
            "epoch": checkpoint.get("epoch"),
            "dataset": checkpoint.get("dataset"),
        }
    return models, metadata


def _image_tensor(path: str | Path) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ModelArtifactError(f"Could not read face image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
    values = image.astype(np.float32) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    values = (values - mean) / std
    return torch.from_numpy(values.transpose(2, 0, 1).copy())


def _probabilities(model: torch.nn.Module, values: torch.Tensor) -> list[float]:
    device = next(model.parameters()).device
    with torch.inference_mode():
        logits = model(values.to(device))
        return torch.softmax(logits.float(), dim=-1)[:, 1].detach().cpu().tolist()


def _mel_filterbank(sample_rate: int, n_fft: int, n_mels: int, device: torch.device) -> torch.Tensor:
    minimum_mel = 2595.0 * np.log10(1.0)
    maximum_mel = 2595.0 * np.log10(1.0 + (sample_rate / 2.0) / 700.0)
    mel_points = np.linspace(minimum_mel, maximum_mel, n_mels + 2)
    hz_points = 700.0 * (np.power(10.0, mel_points / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)
    bank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for index in range(1, n_mels + 1):
        left, center, right = bins[index - 1:index + 2]
        center = max(center, left + 1)
        right = max(right, center + 1)
        for frequency in range(left, min(center, bank.shape[1])):
            bank[index - 1, frequency] = (frequency - left) / (center - left)
        for frequency in range(center, min(right, bank.shape[1])):
            bank[index - 1, frequency] = (right - frequency) / (right - center)
    return torch.from_numpy(bank).to(device)


def audio_log_mel_segments(samples: np.ndarray, sample_rate: int = 16000) -> torch.Tensor:
    segment_samples = sample_rate * 3
    if samples.size < segment_samples:
        samples = np.pad(samples, (0, segment_samples - samples.size))
    count = min(8, max(1, int(np.ceil(samples.size / segment_samples))))
    starts = np.linspace(0, max(0, samples.size - segment_samples), count, dtype=int)
    device = torch.device("cpu")
    n_fft, hop = 400, 320
    window = torch.hann_window(n_fft)
    bank = _mel_filterbank(sample_rate, n_fft, 128, device)
    segments = []
    for start in starts:
        part = samples[start:start + segment_samples]
        if part.size < segment_samples:
            part = np.pad(part, (0, segment_samples - part.size))
        waveform = torch.from_numpy(part.astype(np.float32))
        spectrum = torch.stft(
            waveform,
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=window,
            return_complex=True,
        ).abs().pow(2)
        mel = bank @ spectrum
        log_mel = torch.log(mel.clamp_min(1e-8))
        log_mel = (log_mel - log_mel.mean()) / log_mel.std().clamp_min(1e-5)
        segments.append(log_mel.unsqueeze(0))
    return torch.stack(segments)


def audio_energy_features(samples: np.ndarray, bins: int = 128) -> np.ndarray:
    if samples.size == 0:
        return np.zeros(bins, dtype=np.float32)
    chunks = np.array_split(samples, bins)
    envelope = np.asarray([
        float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
        for chunk in chunks
    ], dtype=np.float32)
    return _standardize(envelope)


def mouth_motion_features(face_sequence: list[dict[str, Any]], bins: int = 128) -> np.ndarray:
    values = []
    for record in face_sequence:
        face = cv2.imread(record["path"], cv2.IMREAD_GRAYSCALE)
        if face is None:
            continue
        height, width = face.shape
        mouth = face[
            round(height * 0.625):round(height * 0.96),
            round(width * (30 / 224)):round(width * (194 / 224)),
        ]
        if mouth.size == 0:
            continue
        values.append(float(mouth.mean()))
    if len(values) < 2:
        return np.zeros(bins, dtype=np.float32)
    motion = np.abs(np.diff(np.asarray(values, dtype=np.float32)))
    interpolated = np.interp(
        np.linspace(0, max(0, motion.size - 1), bins),
        np.arange(motion.size),
        motion,
    )
    return _standardize(interpolated.astype(np.float32))


def _standardize(values: np.ndarray) -> np.ndarray:
    return ((values - values.mean()) / max(float(values.std()), 1e-6)).astype(np.float32)


def _unavailable(message: str) -> dict[str, Any]:
    return {"status": "unavailable", "reason": message, "fake_probability": None}


def run_detection_branches(
    models: dict[str, torch.nn.Module],
    model_metadata: dict[str, dict[str, Any]],
    video_evidence: dict[str, Any],
    audio_path: Path | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    branches: dict[str, Any] = {}
    score_by_branch: dict[str, float | None] = {
        "spatial": None,
        "temporal": None,
        "audio": None,
        "av_sync": None,
        "forensic": None,
    }
    face_sequence = video_evidence["dominant_face_sequence"]

    if "spatial" not in models:
        branches["spatial"] = _unavailable("Train a spatial checkpoint with scripts/train_model.py.")
    elif not video_evidence["faces"]:
        branches["spatial"] = {
            "status": "no_faces",
            "reason": "No face crops were available for the spatial model.",
            "fake_probability": None,
        }
    else:
        crops = torch.stack([_image_tensor(record["path"]) for record in video_evidence["faces"]])
        values = _probabilities(models["spatial"], crops)
        score_by_branch["spatial"] = float(np.mean(values))
        branches["spatial"] = {
            "status": "completed",
            "fake_probability": score_by_branch["spatial"],
            "faces_analyzed": len(values),
            "predictions": [
                {
                    "timestamp_seconds": record["timestamp_seconds"],
                    "face_index": record["face_index"],
                    "fake_probability": score,
                }
                for record, score in zip(video_evidence["faces"], values)
            ],
            "model": model_metadata.get("spatial"),
            "interpretation": "Face-level classifier score; not a calibrated video-level probability.",
        }

    if "temporal" not in models:
        branches["temporal"] = _unavailable("Train a temporal checkpoint with scripts/train_model.py.")
    elif len(face_sequence) < 2:
        branches["temporal"] = {
            "status": "insufficient_sequence",
            "reason": "At least two sampled dominant-face crops are required.",
            "fake_probability": None,
        }
    else:
        frame_tensors = [_image_tensor(record["path"]) for record in face_sequence[:MAX_SAMPLED_FRAMES]]
        while len(frame_tensors) < MAX_SAMPLED_FRAMES:
            frame_tensors.append(frame_tensors[-1].clone())
        frames = torch.stack(frame_tensors).unsqueeze(0)
        score_by_branch["temporal"] = _probabilities(models["temporal"], frames)[0]
        branches["temporal"] = {
            "status": "completed",
            "fake_probability": score_by_branch["temporal"],
            "frames_analyzed": len(face_sequence),
            "timestamps_seconds": [record["timestamp_seconds"] for record in face_sequence],
            "model": model_metadata.get("temporal"),
            "interpretation": "Sequence-level classifier score; face identity is approximated by largest-face association.",
        }

    samples = None
    if audio_path is not None:
        samples, _ = load_audio_samples(audio_path)
    if "audio" not in models:
        branches["audio"] = _unavailable("Train an audio checkpoint with scripts/train_model.py.")
    elif samples is None:
        branches["audio"] = {
            "status": "not_available",
            "reason": "The video has no extractable audio stream.",
            "fake_probability": None,
        }
    else:
        log_mels = audio_log_mel_segments(samples)
        mean_log_mel = log_mels.mean(dim=0).unsqueeze(0)
        values = _probabilities(models["audio"], mean_log_mel)
        score_by_branch["audio"] = values[0]
        branches["audio"] = {
            "status": "completed",
            "fake_probability": score_by_branch["audio"],
            "segments_analyzed": len(log_mels),
            "model": model_metadata.get("audio"),
            "interpretation": "Audio-segment classifier score; not a calibrated video-level probability.",
        }

    if "av_sync" not in models:
        branches["av_sync"] = _unavailable("Train an audiovisual-sync checkpoint with scripts/train_model.py.")
    elif samples is None or len(face_sequence) < 2:
        branches["av_sync"] = {
            "status": "insufficient_modalities",
            "reason": "Audio and a sequence of face crops are both required.",
            "fake_probability": None,
        }
    else:
        audio_features = audio_energy_features(samples)
        visual_features = mouth_motion_features(face_sequence)
        modality_features = torch.from_numpy(
            np.stack([audio_features, visual_features]).astype(np.float32)
        ).unsqueeze(0)
        score_by_branch["av_sync"] = _probabilities(models["av_sync"], modality_features)[0]
        branches["av_sync"] = {
            "status": "completed",
            "fake_probability": score_by_branch["av_sync"],
            "model": model_metadata.get("av_sync"),
            "interpretation": "Learned audio/visual-feature classifier score; not a direct lip-reading or calibrated sync score.",
        }

    branches["forensic"] = {
        "status": "completed",
        "findings": video_evidence["technical_findings"],
        "fake_probability": None,
        "interpretation": "Technical observations are reported as evidence and are not independently classified as fake.",
    }

    if "fusion" not in models:
        branches["fusion"] = _unavailable("Train a fusion checkpoint with scripts/train_model.py.")
    else:
        values = []
        availability = []
        for branch in ("spatial", "temporal", "audio", "av_sync", "forensic"):
            score = score_by_branch[branch]
            values.append(score if score is not None else 0.0)
            availability.append(float(score is not None))
        fusion_input = torch.tensor([values + availability], dtype=torch.float32)
        score_by_branch["fusion"] = _probabilities(models["fusion"], fusion_input)[0]
        branches["fusion"] = {
            "status": "completed",
            "fake_probability": score_by_branch["fusion"],
            "available_inputs": int(sum(availability)),
            "model": model_metadata.get("fusion"),
            "interpretation": "Learned fusion score; review the held-out validation metrics and modality availability.",
        }

    suspicious_segments = []
    spatial_predictions = branches.get("spatial", {}).get("predictions", [])
    for prediction in spatial_predictions:
        if prediction["fake_probability"] >= 0.6:
            timestamp = prediction["timestamp_seconds"]
            suspicious_segments.append({
                "start_seconds": max(0.0, round(timestamp - 0.5, 3)),
                "end_seconds": min(
                    video_evidence["duration_seconds"],
                    round(timestamp + 0.5, 3),
                ),
                "evidence": "spatial_face_score",
                "fake_probability": prediction["fake_probability"],
                "face_index": prediction["face_index"],
            })
    suspicious_segments.sort(key=lambda item: item["start_seconds"])
    return branches, suspicious_segments
