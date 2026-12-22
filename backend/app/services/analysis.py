from pathlib import Path
from typing import Callable, Any

from app.services.inference import load_models, run_detection_branches
from app.services.media import (
    extract_audio,
    extract_video_evidence,
    probe_video,
    technical_findings,
)


def analyze_video(
    analysis_id: str,
    source_path: Path,
    output_dir: Path,
    progress: Callable[[int], None],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    progress(5)
    metadata = probe_video(source_path)
    progress(15)

    video_evidence = extract_video_evidence(
        source_path, output_dir, metadata["duration_seconds"]
    )
    video_evidence["technical_findings"] = technical_findings(metadata, video_evidence)
    progress(55)

    audio_path = extract_audio(source_path, output_dir) if metadata["audio_available"] else None
    progress(65)
    models, model_metadata = load_models()
    components, suspicious_segments = run_detection_branches(
        models, model_metadata, video_evidence, audio_path
    )
    progress(90)

    fusion_probability = components["fusion"].get("fake_probability")
    overall_status = "model_assessed" if fusion_probability is not None else "awaiting_trained_models"
    report = {
        "schema_version": "1.0.0",
        "analysis_id": analysis_id,
        "overall_assessment": {
            "status": overall_status,
            "fake_probability": fusion_probability,
            "risk_category": (
                "elevated_review"
                if fusion_probability is not None and fusion_probability >= 0.7
                else "review"
                if fusion_probability is not None and fusion_probability >= 0.4
                else "lower_model_score"
                if fusion_probability is not None
                else None
            ),
            "confidence": None,
            "limitation": (
                "Scores are model outputs, not proof of manipulation. Small or cross-dataset-limited "
                "training data may not generalize to unseen sources or manipulation methods."
            ),
        },
        "video": metadata,
        "processing": {
            "sampled_frame_count": video_evidence["sampled_frame_count"],
            "faces_detected": video_evidence["face_count"],
            "dominant_face_sequence_length": len(video_evidence["dominant_face_sequence"]),
            "audio_extracted": audio_path is not None,
            "face_detector": "OpenCV Haar cascade (preprocessing only; not a deepfake model)",
        },
        "components": components,
        "suspicious_segments": suspicious_segments,
        "review_notes": [
            "Missing checkpoints are reported as unavailable; no synthetic predictions are generated.",
            "The largest-face sequence is an approximate track, not a persistent identity guarantee.",
            "The forensic module reports technical observations, not authenticity labels.",
        ],
    }
    progress(100)
    return report
