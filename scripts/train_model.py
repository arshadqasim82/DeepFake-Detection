from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.models import MODEL_TYPES  # noqa: E402
from app.services.datasets import validate_dataset_size  # noqa: E402


def parse_label(value: str) -> int:
    normalized = value.strip().lower()
    if normalized in {"0", "real", "genuine", "authentic"}:
        return 0
    if normalized in {"1", "fake", "manipulated", "synthetic"}:
        return 1
    raise ValueError(f"Unsupported label {value!r}; use real/0 or fake/1.")


class ManifestDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], branch: str):
        self.rows = rows
        self.branch = branch

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        if self.branch == "spatial":
            import cv2

            path = Path(row["image_path"])
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not read dataset image: {path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
            value = image.astype(np.float32) / 255.0
            mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
            value = (value - mean) / std
            tensor = torch.from_numpy(value.transpose(2, 0, 1).copy())
        else:
            path = Path(row["feature_path"])
            array = np.load(path, allow_pickle=False)
            if array.dtype.kind not in {"f", "i", "u"}:
                raise ValueError(f"Feature array must be numeric: {path}")
            tensor = torch.from_numpy(np.asarray(array, dtype=np.float32).copy())
            tensor = self._normalize_shape(tensor)
        return tensor, torch.tensor(parse_label(row["label"]), dtype=torch.long)

    def _normalize_shape(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.branch == "temporal":
            if tensor.ndim != 4:
                raise ValueError("Temporal feature arrays must have shape [frames, 3, 224, 224].")
            if tensor.shape[-1] == 3 and tensor.shape[1] != 3:
                tensor = tensor.permute(0, 3, 1, 2)
            if tensor.shape[1] != 3:
                raise ValueError("Temporal frames must use three RGB channels.")
            if tensor.shape[-2:] != (224, 224):
                tensor = torch.nn.functional.interpolate(
                    tensor, size=(224, 224), mode="bilinear", align_corners=False
                )
            if tensor.max() > 1:
                tensor = tensor / 255.0
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            return (tensor - mean) / std
        if self.branch == "audio":
            if tensor.ndim == 2:
                tensor = tensor.unsqueeze(0)
            if tensor.ndim != 3 or tensor.shape[0] != 1:
                raise ValueError("Audio feature arrays must have shape [1, mel_bins, time].")
            return tensor
        expected = 2 * 128 if self.branch == "av_sync" else 10
        if tensor.numel() != expected:
            raise ValueError(
                f"{self.branch} feature arrays must contain {expected} numeric values."
            )
        return tensor.reshape(2, 128) if self.branch == "av_sync" else tensor.reshape(10)


def load_manifest(manifest: Path, branch: str, project_root: Path) -> tuple[dict[str, list[dict]], int]:
    if not manifest.is_file():
        raise FileNotFoundError(f"Training manifest not found: {manifest}")
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"label", "video_id", "split"}
        required.add("image_path" if branch == "spatial" else "feature_path")
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing))}")
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        data_paths = set()
        for line_number, row in enumerate(reader, 2):
            split = row["split"].strip().lower()
            if split not in {"train", "val", "test"}:
                raise ValueError(f"Line {line_number}: split must be train, val, or test.")
            label = parse_label(row["label"])
            sample_path = Path(row["image_path"] if branch == "spatial" else row["feature_path"])
            if not sample_path.is_absolute():
                sample_path = project_root / sample_path
            sample_path = sample_path.resolve()
            if not sample_path.is_file():
                raise FileNotFoundError(f"Line {line_number}: sample not found: {sample_path}")
            if branch == "spatial":
                row["image_path"] = str(sample_path)
            else:
                row["feature_path"] = str(sample_path)
            row["label"] = str(label)
            row["split"] = split
            grouped[split].append(row)
            data_paths.add(sample_path)
    if not grouped["train"] or not grouped["val"]:
        raise ValueError("A video-disjoint train and validation split are required.")
    if not grouped["test"]:
        raise ValueError("A held-out test split is required for this training workflow.")

    video_split = {}
    for split, rows in grouped.items():
        for row in rows:
            video_id = row["video_id"].strip()
            if not video_id:
                raise ValueError("Every sample must include a source video_id.")
            previous = video_split.setdefault(video_id, split)
            if previous != split:
                raise ValueError(f"Source video {video_id!r} appears in multiple splits.")
    for split, rows in grouped.items():
        labels = {int(row["label"]) for row in rows}
        if labels != {0, 1}:
            raise ValueError(f"The {split} split must contain both real and fake examples.")

    data_size = sum(path.stat().st_size for path in data_paths)
    if data_size > 3_000_000_000:
        raise ValueError(
            f"Referenced dataset files total {data_size:,} bytes; the hard cap is 3,000,000,000 bytes."
        )
    validate_dataset_size(manifest.parent)
    return grouped, data_size


def batch_metrics(targets: list[int], predictions: list[int]) -> dict[str, float]:
    tp = sum(target == 1 and prediction == 1 for target, prediction in zip(targets, predictions))
    fp = sum(target == 0 and prediction == 1 for target, prediction in zip(targets, predictions))
    fn = sum(target == 1 and prediction == 0 for target, prediction in zip(targets, predictions))
    accuracy = sum(target == prediction for target, prediction in zip(targets, predictions)) / max(1, len(targets))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def ranking_metrics(targets: list[int], scores: list[float]) -> dict[str, float]:
    positives = sum(targets)
    negatives = len(targets) - positives
    if not positives or not negatives:
        raise ValueError("ROC-AUC and PR-AUC require both classes.")
    ordered = sorted(zip(scores, targets), key=lambda item: item[0])
    ranks = [0.0] * len(ordered)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][0] == ordered[start][0]:
            end += 1
        average_rank = (start + 1 + end) / 2
        for index in range(start, end):
            ranks[index] = average_rank
        start = end
    positive_rank_sum = sum(rank for rank, (_, label) in zip(ranks, ordered) if label == 1)
    roc_auc = (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)

    descending = sorted(zip(scores, targets), key=lambda item: item[0], reverse=True)
    true_positives = 0
    precision_sum = 0.0
    for rank, (_, label) in enumerate(descending, 1):
        if label == 1:
            true_positives += 1
            precision_sum += true_positives / rank
    return {
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(precision_sum / positives, 4),
    }


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module):
    model.eval()
    losses, labels, predictions, scores = [], [], [], []
    with torch.inference_mode():
        for inputs, targets in loader:
            targets = targets.to(device)
            logits = model(inputs.to(device))
            losses.append(float(criterion(logits, targets).item()))
            labels.extend(targets.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            scores.extend(torch.softmax(logits.float(), dim=1)[:, 1].cpu().tolist())
    rows = getattr(loader.dataset, "rows", None)
    if rows is None or len(rows) != len(scores):
        raise ValueError("Evaluation requires one manifest row per model output.")
    grouped: dict[str, dict[str, Any]] = {}
    for row, label, score in zip(rows, labels, scores):
        video_id = row["video_id"]
        record = grouped.setdefault(video_id, {"label": label, "scores": []})
        if record["label"] != label:
            raise ValueError(f"Video {video_id!r} has conflicting evaluation labels.")
        record["scores"].append(score)
    video_labels = []
    video_scores = []
    for record in grouped.values():
        video_labels.append(record["label"])
        video_scores.append(float(np.mean(record["scores"])))
    video_predictions = [int(score >= 0.5) for score in video_scores]
    clipped_scores = np.clip(np.asarray(video_scores), 1e-7, 1 - 1e-7)
    video_loss = float(np.mean(
        -np.asarray(video_labels) * np.log(clipped_scores)
        -(1 - np.asarray(video_labels)) * np.log(1 - clipped_scores)
    ))
    sample_metrics = {
        **batch_metrics(labels, predictions),
        **ranking_metrics(labels, scores),
    }
    video_metrics = {
        **batch_metrics(video_labels, video_predictions),
        **ranking_metrics(video_labels, video_scores),
    }
    return {
        "loss": round(video_loss, 6),
        **video_metrics,
        "video_count": len(video_scores),
        "sample_count": len(scores),
        "sample_level_metrics": {
            "loss": round(float(np.mean(losses)), 6),
            **sample_metrics,
        },
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    project_root = Path(args.project_root).resolve()
    manifest = Path(args.manifest)
    if not manifest.is_absolute():
        manifest = project_root / manifest
    grouped, data_size = load_manifest(manifest, args.branch, project_root)
    train_set = ManifestDataset(grouped["train"], args.branch)
    val_set = ManifestDataset(grouped["val"], args.branch)
    test_set = ManifestDataset(grouped["test"], args.branch)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MODEL_TYPES[args.branch]().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / f"{args.branch}.pt"
    latest_path = output_dir / f"{args.branch}.last.pt"
    start_epoch = 0
    best_loss = float("inf")
    if args.resume and latest_path.is_file():
        saved = torch.load(latest_path, map_location=device, weights_only=True)
        model.load_state_dict(saved["state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        start_epoch = int(saved["epoch"])
        best_loss = float(saved.get("best_validation_loss", best_loss))

    for epoch in range(start_epoch, args.epochs):
        model.train()
        for inputs, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs.to(device))
            loss = criterion(logits, targets.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        validation = evaluate(model, val_loader, device, criterion)
        print(
            f"epoch {epoch + 1}/{args.epochs} "
            f"val_loss={validation['loss']:.4f} val_f1={validation['f1']:.4f}",
            flush=True,
        )
        checkpoint = {
            "branch": args.branch,
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch + 1,
            "best_validation_loss": min(best_loss, validation["loss"]),
            "validation_metrics": validation,
            "dataset": str(manifest.relative_to(project_root)) if manifest.is_relative_to(project_root) else str(manifest),
            "dataset_bytes": data_size,
            "seed": args.seed,
        }
        torch.save(checkpoint, latest_path)
        if validation["loss"] < best_loss:
            best_loss = validation["loss"]
            torch.save(checkpoint, best_path)

    if not best_path.is_file():
        raise RuntimeError("Training did not produce a best validation checkpoint.")
    selected = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(selected["state_dict"], strict=True)
    test_metrics = evaluate(model, test_loader, device, criterion)
    result = {
        "branch": args.branch,
        "best_checkpoint": str(best_path),
        "epoch": selected["epoch"],
        "validation_metrics": selected["validation_metrics"],
        "held_out_test_metrics": test_metrics,
        "dataset_bytes": data_size,
        "device": str(device),
        "note": "Test metrics are reported once after validation-based checkpoint selection. Small datasets have high uncertainty.",
    }
    metrics_path = output_dir / f"{args.branch}.metrics.json"
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["metrics_file"] = str(metrics_path)
    print(result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DeepFake Detection PyTorch branch.")
    parser.add_argument("--branch", choices=sorted(MODEL_TYPES), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs and batch-size must be positive; learning-rate must be greater than zero.")
    return args


if __name__ == "__main__":
    train(parse_args())
