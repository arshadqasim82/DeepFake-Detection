import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app import database
from app.core import config
from app import main as main_module
from app.main import app
from app.models import MODEL_TYPES
from app.services import datasets, jobs
from app.services.inference import audio_log_mel_segments, run_detection_branches

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def client(tmp_path, monkeypatch):
    storage = tmp_path / "storage"
    monkeypatch.setattr(database, "STORAGE_ROOT", storage)
    monkeypatch.setattr(database, "DATABASE_PATH", storage / "test.sqlite3")
    monkeypatch.setattr(config, "STORAGE_ROOT", storage)
    monkeypatch.setattr(config, "ANALYSIS_ROOT", storage / "analyses")
    monkeypatch.setattr(main_module, "STORAGE_ROOT", storage)
    monkeypatch.setattr(main_module, "ANALYSIS_ROOT", storage / "analyses")
    monkeypatch.setattr(main_module, "MODEL_ROOT", tmp_path / "models")
    monkeypatch.setattr("app.api.ANALYSIS_ROOT", storage / "analyses")
    monkeypatch.setattr(jobs, "ANALYSIS_ROOT", storage / "analyses")
    monkeypatch.setattr(config, "MODEL_ROOT", tmp_path / "models")
    monkeypatch.setattr("app.services.inference.MODEL_ROOT", tmp_path / "models")
    monkeypatch.setattr(datasets, "MAX_DATASET_BYTES", 3_000_000_000)
    with TestClient(app) as test_client:
        yield test_client


def test_model_architectures_have_binary_logits():
    inputs = {
        "spatial": torch.rand(2, 3, 224, 224),
        "temporal": torch.rand(2, 3, 3, 64, 64),
        "audio": torch.rand(2, 1, 128, 151),
        "av_sync": torch.rand(2, 2, 128),
        "fusion": torch.rand(2, 10),
    }
    for branch, model_type in MODEL_TYPES.items():
        model = model_type().eval()
        with torch.inference_mode():
            output = model(inputs[branch])
        assert output.shape == (2, 2)


def test_spatial_training_images_remain_float32(tmp_path):
    import cv2

    from scripts.train_model import ManifestDataset

    image_path = tmp_path / "face.jpg"
    assert cv2.imwrite(str(image_path), np.full((32, 32, 3), 128, dtype=np.uint8))
    dataset = ManifestDataset(
        [{"image_path": str(image_path), "label": "real"}],
        "spatial",
    )

    image, label = dataset[0]

    assert image.shape == (3, 224, 224)
    assert image.dtype == torch.float32
    assert label.item() == 0


def test_spatial_inference_images_remain_float32(tmp_path):
    import cv2

    from app.services.inference import _image_tensor

    image_path = tmp_path / "face.jpg"
    assert cv2.imwrite(str(image_path), np.full((32, 32, 3), 128, dtype=np.uint8))

    image = _image_tensor(image_path)

    assert image.shape == (3, 224, 224)
    assert image.dtype == torch.float32


def test_mouth_motion_features_support_aligned_112px_faces(tmp_path):
    import cv2

    from app.services.inference import mouth_motion_features

    records = []
    for index, intensity in enumerate((20, 50, 130, 180)):
        image = np.zeros((112, 112), dtype=np.uint8)
        image[70:108, 15:97] = intensity
        path = tmp_path / f"face-{index}.jpg"
        assert cv2.imwrite(str(path), image)
        records.append({"path": str(path)})

    features = mouth_motion_features(records)

    assert features.shape == (128,)
    assert np.isfinite(features).all()
    assert np.any(features != 0)


def test_audio_log_mel_shape_and_values():
    sample_rate = 16_000
    wave = np.sin(np.arange(sample_rate * 3, dtype=np.float32) * 2 * np.pi * 440 / sample_rate)
    features = audio_log_mel_segments(wave, sample_rate)

    assert features.shape == (1, 1, 128, 151)
    assert torch.isfinite(features).all()


def test_no_checkpoint_never_returns_fabricated_scores(monkeypatch, tmp_path):
    import app.services.inference as inference

    monkeypatch.setattr(inference, "MODEL_ROOT", tmp_path)
    models, metadata = inference.load_models()
    components, segments = run_detection_branches(
        models,
        metadata,
        {
            "faces": [],
            "dominant_face_sequence": [],
            "technical_findings": {"status": "completed", "findings": []},
        },
        None,
    )

    assert components["spatial"]["status"] == "unavailable"
    assert components["temporal"]["status"] == "unavailable"
    assert components["audio"]["status"] == "unavailable"
    assert components["av_sync"]["status"] == "unavailable"
    assert components["fusion"]["status"] == "unavailable"
    assert all(components[key]["fake_probability"] is None for key in ("spatial", "temporal", "audio", "av_sync", "fusion"))
    assert segments == []


def test_per_video_model_metadata_omits_dataset_evaluation_metrics(monkeypatch, tmp_path):
    import app.services.inference as inference

    checkpoint = {
        "state_dict": MODEL_TYPES["spatial"]().state_dict(),
        "validation_metrics": {"accuracy": 0.5},
        "epoch": 2,
        "dataset": "data/processed/example.csv",
    }
    torch.save(checkpoint, tmp_path / "spatial.pt")
    monkeypatch.setattr(inference, "MODEL_ROOT", tmp_path)

    models, metadata = inference.load_models()

    assert "spatial" in models
    assert metadata["spatial"]["epoch"] == 2
    assert "validation_metrics" not in metadata["spatial"]


def test_dataset_cap_fails_closed(tmp_path, monkeypatch):
    dataset_root = tmp_path / "dataset"
    dataset_root.mkdir()
    (dataset_root / "one.bin").write_bytes(b"0123456789")
    monkeypatch.setattr(datasets, "MAX_DATASET_BYTES", 9)

    with pytest.raises(datasets.DatasetLimitError, match="3 GB"):
        datasets.validate_dataset_size(dataset_root)


def test_training_manifest_rejects_video_leakage(tmp_path):
    from scripts.train_model import load_manifest, ranking_metrics

    paths = []
    for index in range(6):
        image = tmp_path / f"face-{index}.jpg"
        image.write_bytes(b"face")
        paths.append(image)
    manifest = tmp_path / "manifest.csv"
    rows = [
        {"image_path": str(paths[0]), "label": "real", "video_id": "real-a", "split": "train"},
        {"image_path": str(paths[1]), "label": "fake", "video_id": "fake-a", "split": "train"},
        {"image_path": str(paths[2]), "label": "real", "video_id": "real-b", "split": "val"},
        {"image_path": str(paths[3]), "label": "fake", "video_id": "fake-b", "split": "val"},
        {"image_path": str(paths[4]), "label": "real", "video_id": "real-c", "split": "test"},
        {"image_path": str(paths[5]), "label": "fake", "video_id": "fake-b", "split": "test"},
    ]
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="multiple splits"):
        load_manifest(manifest, "spatial", tmp_path)
    assert ranking_metrics([0, 1, 0, 1], [0.1, 0.8, 0.4, 0.7]) == {
        "roc_auc": 1.0,
        "pr_auc": 1.0,
    }


def test_training_evaluation_aggregates_spatial_samples_by_video(tmp_path):
    from torch.utils.data import DataLoader

    from scripts.train_model import ManifestDataset, evaluate

    samples = [
        ("real-a", 0, 3.0),
        ("real-a", 0, -4.0),
        ("real-b", 0, -2.0),
        ("fake-a", 1, 4.0),
        ("fake-b", 1, -1.0),
    ]
    rows = []
    for index, (video_id, label, logit) in enumerate(samples):
        path = tmp_path / f"{index}.npy"
        features = np.zeros(10, dtype=np.float32)
        features[0] = logit
        np.save(path, features, allow_pickle=False)
        rows.append({
            "feature_path": str(path),
            "label": str(label),
            "video_id": video_id,
            "split": "test",
        })

    class LogitModel(torch.nn.Module):
        def forward(self, values):
            return torch.stack((torch.zeros_like(values[:, 0]), values[:, 0]), dim=1)

    loader = DataLoader(ManifestDataset(rows, "fusion"), batch_size=2, shuffle=False)
    metrics = evaluate(
        LogitModel(), loader, torch.device("cpu"), torch.nn.CrossEntropyLoss()
    )

    assert metrics["video_count"] == 4
    assert metrics["sample_count"] == 5
    assert metrics["accuracy"] == 0.75
    assert metrics["sample_level_metrics"]["accuracy"] == 0.6


def test_out_of_fold_partitions_are_video_disjoint_and_class_stratified():
    from scripts.train_all_models import _stratified_folds

    rows = [
        {"video_id": f"real-{index}", "label": "0"}
        for index in range(6)
    ] + [
        {"video_id": f"fake-{index}", "label": "1"}
        for index in range(6)
    ]

    folds = _stratified_folds(rows, fold_count=3, seed=17)

    assert len(folds) == 3
    assert all(len(fold) == 4 for fold in folds)
    assert all(
        {row["label"] for row in rows if row["video_id"] in fold} == {"0", "1"}
        for fold in folds
    )
    assert set.union(*folds) == {row["video_id"] for row in rows}


def test_fusion_manifest_builds_fixed_score_and_availability_vector(tmp_path):
    from scripts.prepare_fusion_dataset import prepare_fusion_dataset
    from scripts.train_model import load_manifest

    branches = ("spatial", "temporal", "audio", "av_sync", "forensic")
    fields = [
        "video_id", "label", "split",
        *[f"{branch}_{field}" for branch in branches for field in ("probability", "available")],
    ]
    rows = []
    for split, prefix in (("train", "tr"), ("val", "va"), ("test", "te")):
        for label in ("0", "1"):
            record = {"video_id": f"{prefix}-{label}", "label": label, "split": split}
            for branch in branches:
                record[f"{branch}_probability"] = "0.8" if branch == "spatial" else ""
                record[f"{branch}_available"] = "1" if branch == "spatial" else "0"
            rows.append(record)
    scores = tmp_path / "source-scores.csv"
    with scores.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    manifest = prepare_fusion_dataset(scores, tmp_path / "fusion-data", tmp_path)
    grouped, _ = load_manifest(manifest, "fusion", tmp_path)
    features = np.load(grouped["train"][0]["feature_path"], allow_pickle=False)
    assert features.shape == (10,)
    assert features.tolist() == pytest.approx([0.8, 0, 0, 0, 0, 1, 0, 0, 0, 0])


def test_upload_rejects_unsupported_and_empty_files(client):
    unsupported = client.post(
        "/api/analyses",
        files={"file": ("notes.txt", b"not a video", "text/plain")},
    )
    empty = client.post(
        "/api/analyses",
        files={"file": ("empty.mp4", b"", "video/mp4")},
    )

    assert unsupported.status_code == 400
    assert empty.status_code == 400
    assert client.get("/api/analyses").json() == []


def test_upload_enforces_configured_file_size_limit(client, monkeypatch):
    import app.api as api_module

    monkeypatch.setattr(api_module, "MAX_UPLOAD_BYTES", 4)
    response = client.post(
        "/api/analyses",
        files={"file": ("sample.mp4", b"12345", "video/mp4")},
    )
    assert response.status_code == 413
    assert client.get("/api/analyses").json() == []


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="FFmpeg is required")
def test_video_upload_runs_full_pipeline_and_persists_report(client, tmp_path):
    video_path = tmp_path / "sample.mp4"
    subprocess.run(
        [
            shutil.which("ffmpeg"), "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=black:s=64x64:r=2",
            "-t", "1", "-c:v", "mpeg4", "-y", str(video_path),
        ],
        capture_output=True,
        check=True,
    )
    response = client.post(
        "/api/analyses",
        files={"file": ("sample.mp4", video_path.read_bytes(), "video/mp4")},
    )
    assert response.status_code == 202
    analysis_id = response.json()["id"]

    result = None
    for _ in range(100):
        result = client.get(f"/api/analyses/{analysis_id}").json()
        if result["status"] in {"completed", "failed"}:
            break
        time.sleep(0.1)

    assert result is not None
    assert result["status"] == "completed", result.get("error")
    report = client.get(f"/api/analyses/{analysis_id}/report")
    assert report.status_code == 200
    payload = report.json()
    assert payload["video"]["duration_seconds"] > 0
    assert payload["overall_assessment"]["fake_probability"] is None
    assert payload["components"]["fusion"]["status"] == "unavailable"
    playback = client.get(f"/api/analyses/{analysis_id}/video")
    assert playback.status_code == 200
    assert playback.headers["content-type"] == "video/mp4"
    assert client.delete(f"/api/analyses/{analysis_id}").status_code == 204
    assert client.get(f"/api/analyses/{analysis_id}").status_code == 404


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is required")
def test_prepare_multimodal_features_from_spatial_manifest(tmp_path):
    import cv2
    import wave

    from scripts.prepare_multimodal_features import prepare_features

    dataset_root = tmp_path / "source"
    audio_root = dataset_root / "audio"
    audio_root.mkdir(parents=True)
    manifest_path = dataset_root / "spatial_manifest.csv"
    rows = []
    videos = [
        ("train-real", "real", "train"),
        ("train-fake", "fake", "train"),
        ("val-real", "real", "val"),
        ("val-fake", "fake", "val"),
        ("test-real", "real", "test"),
        ("test-fake", "fake", "test"),
    ]
    for video_index, (video_id, label, split) in enumerate(videos):
        audio_path = audio_root / f"{video_id}.wav"
        with wave.open(str(audio_path), "wb") as audio_file:
            audio_file.setnchannels(1)
            audio_file.setsampwidth(2)
            audio_file.setframerate(8_000)
            samples = np.sin(np.arange(8_000) * 2 * np.pi * 440 / 8_000) * 8_000
            audio_file.writeframes(samples.astype(np.int16).tobytes())
        for frame_index in range(2):
            image = np.zeros((112, 112, 3), dtype=np.uint8)
            image[70:108, 15:97] = (video_index * 20 + frame_index * 30) % 255
            image_path = (
                dataset_root / "faces" / video_id
                / f"{video_id}_f{frame_index:07d}_face00.jpg"
            )
            image_path.parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(image_path), image)
            rows.append({
                "image_path": image_path.relative_to(tmp_path).as_posix(),
                "label": "0" if label == "real" else "1",
                "video_id": video_id,
                "split": split,
                "audio_path": audio_path.relative_to(tmp_path).as_posix(),
            })
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    outputs = {}
    for branch in ("temporal", "audio", "av_sync"):
        output_manifest = prepare_features(
            branch, manifest_path, tmp_path / f"{branch}_features", tmp_path
        )
        with output_manifest.open(newline="", encoding="utf-8") as handle:
            outputs[branch] = list(csv.DictReader(handle))
        assert len(outputs[branch]) == 6
        assert {
            split: {row["label"] for row in outputs[branch] if row["split"] == split}
            for split in ("train", "val", "test")
        } == {split: {"0", "1"} for split in ("train", "val", "test")}

    shapes = {}
    for branch, branch_rows in outputs.items():
        features = np.load(
            tmp_path / branch_rows[0]["feature_path"], allow_pickle=False
        )
        shapes[branch] = features.shape
        assert np.isfinite(features).all()
    assert len(shapes["temporal"]) == 4 and shapes["temporal"][-1] == 3
    assert shapes["audio"] == (1, 128, 151)
    assert shapes["av_sync"] == (2, 128)


def test_train_all_models_writes_out_of_fold_fusion_and_checkpoints(tmp_path):
    import cv2

    from scripts.train_all_models import train_everything

    feature_root = tmp_path / "model_features"
    spatial_manifest = tmp_path / "spatial_manifest.csv"
    spatial_rows = []
    branches = {
        "temporal": [],
        "audio": [],
        "av_sync": [],
    }
    splits = (
        ("train", 3),
        ("val", 1),
        ("test", 1),
    )
    video_index = 0
    for split, per_class in splits:
        for label in (0, 1):
            for class_index in range(per_class):
                video_id = f"{split}-{label}-{class_index}"
                for frame_index in range(2):
                    image_path = tmp_path / "faces" / video_id / f"{video_id}_f{frame_index:07d}_face00.jpg"
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    image = np.full(
                        (112, 112, 3),
                        (video_index * 17 + frame_index * 11) % 255,
                        dtype=np.uint8,
                    )
                    assert cv2.imwrite(str(image_path), image)
                    spatial_rows.append({
                        "image_path": image_path.relative_to(tmp_path).as_posix(),
                        "label": str(label),
                        "video_id": video_id,
                        "split": split,
                    })
                feature_values = {
                    "temporal": np.full((3, 224, 224, 3), video_index % 255, dtype=np.uint8),
                    "audio": np.full((1, 128, 151), video_index / 10, dtype=np.float32),
                    "av_sync": np.full((2, 128), video_index / 10, dtype=np.float32),
                }
                for branch, values in feature_values.items():
                    branch_dir = feature_root / branch
                    branch_dir.mkdir(parents=True, exist_ok=True)
                    feature_path = branch_dir / f"{video_id}.npy"
                    np.save(feature_path, values, allow_pickle=False)
                    branches[branch].append({
                        "feature_path": feature_path.relative_to(tmp_path).as_posix(),
                        "label": str(label),
                        "video_id": video_id,
                        "split": split,
                    })
                video_index += 1

    with spatial_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=spatial_rows[0].keys())
        writer.writeheader()
        writer.writerows(spatial_rows)
    for branch, rows in branches.items():
        manifest_path = feature_root / branch / "manifest.csv"
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    results = train_everything(
        tmp_path, spatial_manifest, feature_root,
        epochs=1, batch_size=2, fold_count=3, seed=7,
    )

    assert set(results) == {"spatial", "temporal", "audio", "av_sync", "fusion"}
    assert all(
        (tmp_path / "models" / f"{branch}.pt").is_file()
        and (tmp_path / "models" / f"{branch}.metrics.json").is_file()
        for branch in results
    )
    assert (tmp_path / "models" / "training_summary.json").is_file()
    with (tmp_path / "data" / "processed" / "fusion_training" / "out_of_fold_scores.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        fusion_rows = list(csv.DictReader(handle))
    assert len(fusion_rows) == video_index
    for row in fusion_rows:
        for branch in ("spatial", "temporal", "audio", "av_sync"):
            assert row[f"{branch}_available"] == "1"
