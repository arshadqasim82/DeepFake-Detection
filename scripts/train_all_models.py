"""Train all learned branches and create leakage-safe out-of-fold fusion data."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.models import MODEL_TYPES  # noqa: E402
from scripts.prepare_fusion_dataset import prepare_fusion_dataset  # noqa: E402
from scripts.train_model import (  # noqa: E402
    ManifestDataset,
    batch_metrics,
    load_manifest,
    ranking_metrics,
    train,
)

BASE_BRANCHES = ("spatial", "temporal", "audio", "av_sync")
FUSION_BRANCHES = (*BASE_BRANCHES, "forensic")


def _stratified_folds(rows: list[dict[str, str]], fold_count: int, seed: int) -> list[set[str]]:
    labels: dict[str, int] = {}
    for row in rows:
        video_id = row["video_id"]
        label = int(row["label"])
        previous = labels.setdefault(video_id, label)
        if previous != label:
            raise ValueError(f"Video {video_id!r} has conflicting labels.")
    by_label: dict[int, list[str]] = defaultdict(list)
    for video_id, label in labels.items():
        by_label[label].append(video_id)
    if set(by_label) != {0, 1} or min(map(len, by_label.values())) < fold_count:
        raise ValueError(
            f"Need at least {fold_count} training videos per class for out-of-fold fusion."
        )
    rng = random.Random(seed)
    folds = [set() for _ in range(fold_count)]
    for label in (0, 1):
        videos = sorted(by_label[label])
        rng.shuffle(videos)
        for index, video_id in enumerate(videos):
            folds[index % fold_count].add(video_id)
    return folds


def _load_checkpoint(branch: str, models_root: Path, device: torch.device) -> nn.Module:
    checkpoint_path = models_root / f"{branch}.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(f"Invalid checkpoint for {branch}: {checkpoint_path}")
    model = MODEL_TYPES[branch]()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval()


def _scores_by_video(
    model: nn.Module,
    rows: list[dict[str, str]],
    branch: str,
    batch_size: int,
    device: torch.device,
) -> dict[str, tuple[int, float]]:
    loader = DataLoader(
        ManifestDataset(rows, branch),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    scores = []
    labels = []
    with torch.inference_mode():
        for inputs, targets in loader:
            logits = model(inputs.to(device))
            scores.extend(torch.softmax(logits.float(), dim=1)[:, 1].cpu().tolist())
            labels.extend(targets.tolist())
    grouped: dict[str, dict[str, Any]] = {}
    for row, label, score in zip(rows, labels, scores):
        group = grouped.setdefault(
            row["video_id"], {"label": int(label), "scores": []}
        )
        if group["label"] != int(label):
            raise ValueError(f"Video {row['video_id']!r} has conflicting labels.")
        group["scores"].append(float(score))
    return {
        video_id: (item["label"], float(np.mean(item["scores"])))
        for video_id, item in grouped.items()
    }


def _train_fold(
    branch: str,
    rows: list[dict[str, str]],
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    device: torch.device,
) -> nn.Module:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    loader = DataLoader(
        ManifestDataset(rows, branch),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    model = MODEL_TYPES[branch]().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    criterion = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for inputs, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs.to(device)), targets.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    return model.eval()


def _write_fusion_scores(
    canonical: dict[str, dict[str, Any]],
    oof_scores: dict[str, dict[str, tuple[int, float]]],
    heldout_scores: dict[str, dict[str, tuple[int, float]]],
    output_path: Path,
) -> Path:
    fieldnames = [
        "video_id", "label", "split",
        *[
            f"{branch}_{field}"
            for branch in FUSION_BRANCHES
            for field in ("probability", "available")
        ],
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for video_id in sorted(canonical):
            metadata = canonical[video_id]
            row = {
                "video_id": video_id,
                "label": str(metadata["label"]),
                "split": metadata["split"],
            }
            for branch in BASE_BRANCHES:
                scores = oof_scores[branch] if metadata["split"] == "train" else heldout_scores[branch]
                result = scores.get(video_id)
                row[f"{branch}_probability"] = f"{result[1]:.8f}" if result else ""
                row[f"{branch}_available"] = "1" if result else "0"
                if result and result[0] != metadata["label"]:
                    raise ValueError(f"Label mismatch for {branch} prediction on {video_id}.")
            row["forensic_probability"] = ""
            row["forensic_available"] = "0"
            writer.writerow(row)
    return output_path


def train_everything(
    project_root: Path,
    spatial_manifest: Path,
    feature_root: Path,
    epochs: int,
    batch_size: int,
    fold_count: int,
    seed: int,
) -> dict[str, Any]:
    project_root = project_root.resolve()
    models_root = project_root / "models"
    manifests = {
        "spatial": spatial_manifest.resolve(),
        **{
            branch: feature_root / branch / "manifest.csv"
            for branch in ("temporal", "audio", "av_sync")
        },
    }
    grouped: dict[str, dict[str, list[dict[str, str]]]] = {}
    for branch, manifest in manifests.items():
        if not manifest.is_file():
            raise FileNotFoundError(f"Missing {branch} manifest: {manifest}")
        grouped[branch], _ = load_manifest(manifest, branch, project_root)

    canonical: dict[str, dict[str, Any]] = {}
    spatial_rows = [row for split in ("train", "val", "test") for row in grouped["spatial"][split]]
    for row in spatial_rows:
        video_id = row["video_id"]
        metadata = {"label": int(row["label"]), "split": row["split"]}
        previous = canonical.setdefault(video_id, metadata)
        if previous != metadata:
            raise ValueError(f"Spatial source manifest conflicts for video {video_id!r}.")

    results = {}
    oof_by_branch = {}
    heldout_by_branch = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for branch in BASE_BRANCHES:
        manifest = manifests[branch]
        args = SimpleNamespace(
            branch=branch,
            manifest=manifest,
            project_root=project_root,
            output_dir=Path("models"),
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=1e-4,
            seed=seed,
            resume=False,
        )
        results[branch] = train(args)
        checkpoint = torch.load(
            models_root / f"{branch}.pt", map_location="cpu", weights_only=True
        )
        selected_epochs = int(checkpoint["epoch"])
        train_rows = grouped[branch]["train"]
        folds = _stratified_folds(train_rows, fold_count, seed)
        oof_scores: dict[str, tuple[int, float]] = {}
        for fold_index, heldout_ids in enumerate(folds):
            fit_rows = [row for row in train_rows if row["video_id"] not in heldout_ids]
            score_rows = [row for row in train_rows if row["video_id"] in heldout_ids]
            model = _train_fold(
                branch,
                fit_rows,
                selected_epochs,
                batch_size,
                1e-4,
                seed + fold_index + 1,
                device,
            )
            fold_scores = _scores_by_video(
                model, score_rows, branch, batch_size, device
            )
            overlap = set(oof_scores).intersection(fold_scores)
            if overlap:
                raise ValueError(f"Out-of-fold predictions overlap: {sorted(overlap)[:3]}")
            oof_scores.update(fold_scores)
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        expected_train_ids = {row["video_id"] for row in train_rows}
        if set(oof_scores) != expected_train_ids:
            raise ValueError(f"{branch} out-of-fold scores do not cover every training video.")
        ordered_oof = [oof_scores[video_id] for video_id in sorted(oof_scores)]
        oof_labels = [item[0] for item in ordered_oof]
        oof_probabilities = [item[1] for item in ordered_oof]
        results[branch]["out_of_fold_training_metrics"] = {
            **batch_metrics(
                oof_labels,
                [int(score >= 0.5) for score in oof_probabilities],
            ),
            **ranking_metrics(oof_labels, oof_probabilities),
            "video_count": len(ordered_oof),
        }

        model = _load_checkpoint(branch, models_root, device)
        eval_rows = grouped[branch]["val"] + grouped[branch]["test"]
        heldout_scores = _scores_by_video(model, eval_rows, branch, batch_size, device)
        branch_split = {
            row["video_id"]: row["split"]
            for split in ("train", "val", "test")
            for row in grouped[branch][split]
        }
        for video_id, split in branch_split.items():
            if video_id not in canonical or canonical[video_id]["split"] != split:
                raise ValueError(
                    f"{branch} split for {video_id!r} differs from the canonical spatial split."
                )
        oof_by_branch[branch] = oof_scores
        heldout_by_branch[branch] = heldout_scores
        results[branch]["oof_training_videos"] = len(oof_scores)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    score_csv = project_root / "data" / "processed" / "fusion_training" / "out_of_fold_scores.csv"
    _write_fusion_scores(canonical, oof_by_branch, heldout_by_branch, score_csv)
    fusion_manifest = prepare_fusion_dataset(
        score_csv,
        project_root / "data" / "processed" / "fusion_features",
        project_root,
    )
    fusion_args = SimpleNamespace(
        branch="fusion",
        manifest=fusion_manifest,
        project_root=project_root,
        output_dir=Path("models"),
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=1e-4,
        seed=seed,
        resume=False,
    )
    results["fusion"] = train(fusion_args)
    summary_path = models_root / "training_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "dataset_manifest": spatial_manifest.relative_to(project_root).as_posix(),
                "out_of_fold_folds": fold_count,
                "branches": results,
                "fusion_scores": score_csv.relative_to(project_root).as_posix(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Training summary: {summary_path}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--spatial-manifest",
        type=Path,
        default=Path("data/processed/digifakeav_spatial/spatial_manifest.csv"),
    )
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=Path("data/processed/model_features"),
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--oof-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.oof_folds < 2:
        parser.error("epochs and batch-size must be positive; oof-folds must be at least 2.")
    project_root = args.project_root.resolve()
    spatial_manifest = (
        args.spatial_manifest
        if args.spatial_manifest.is_absolute()
        else project_root / args.spatial_manifest
    )
    feature_root = (
        args.feature_root
        if args.feature_root.is_absolute()
        else project_root / args.feature_root
    )
    results = train_everything(
        project_root,
        spatial_manifest,
        feature_root,
        args.epochs,
        args.batch_size,
        args.oof_folds,
        args.seed,
    )
    for branch, result in results.items():
        print(f"{branch}: {result.get('metrics_file', result.get('best_checkpoint'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
