from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.services.datasets import dataset_size_bytes, validate_dataset_size  # noqa: E402
from scripts.train_model import parse_label  # noqa: E402


BRANCHES = ("spatial", "temporal", "audio", "av_sync", "forensic")


def prepare_fusion_dataset(source_csv: Path, output_root: Path, project_root: Path) -> Path:
    if not source_csv.is_file():
        raise FileNotFoundError(f"Fusion score manifest not found: {source_csv}")
    validate_dataset_size(source_csv.parent)
    required = {
        "video_id", "label", "split",
        *(f"{branch}_{field}" for branch in BRANCHES for field in ("probability", "available")),
    }
    with source_csv.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Fusion manifest is missing columns: {', '.join(sorted(missing))}")
        grouped: dict[str, set[int]] = defaultdict(set)
        video_splits = {}
        output_rows = []
        seen_videos = set()
        for line, row in enumerate(reader, 2):
            video_id = row["video_id"].strip()
            split = row["split"].strip().lower()
            if not video_id or split not in {"train", "val", "test"}:
                raise ValueError(f"Line {line}: require video_id and train/val/test split.")
            if video_id in seen_videos:
                raise ValueError(f"Line {line}: fusion data must have one row per source video.")
            seen_videos.add(video_id)
            label = parse_label(row["label"])
            prior_split = video_splits.setdefault(video_id, split)
            if prior_split != split:
                raise ValueError(f"Video {video_id!r} appears in multiple splits.")
            grouped[split].add(label)
            scores = []
            availability = []
            for branch in BRANCHES:
                available_value = row[f"{branch}_available"].strip().lower()
                if available_value not in {"0", "1", "true", "false", "yes", "no"}:
                    raise ValueError(f"Line {line}: {branch}_available must be a boolean.")
                available = available_value in {"1", "true", "yes"}
                probability_value = row[f"{branch}_probability"].strip()
                if available:
                    try:
                        score = float(probability_value)
                    except ValueError as exc:
                        raise ValueError(
                            f"Line {line}: an available {branch} branch needs a score."
                        ) from exc
                    if not np.isfinite(score) or not 0 <= score <= 1:
                        raise ValueError(f"Line {line}: {branch} probability must be between 0 and 1.")
                else:
                    score = 0.0
                scores.append(score)
                availability.append(float(available))
            if not any(availability):
                raise ValueError(f"Line {line}: at least one model branch must be available.")
            output_rows.append((video_id, label, split, scores + availability))

    if not output_rows:
        raise ValueError("The fusion score manifest is empty.")
    if any(grouped[split] != {0, 1} for split in ("train", "val", "test")):
        raise ValueError("Train, validation and test splits must each contain real and fake videos.")

    output_root.mkdir(parents=True, exist_ok=True)
    feature_rows = []
    for video_id, label, split, features in output_rows:
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", video_id)
        path = output_root / f"{safe_id}.npy"
        np.save(path, np.asarray(features, dtype=np.float32), allow_pickle=False)
        if dataset_size_bytes(output_root) > 3_000_000_000:
            path.unlink(missing_ok=True)
            raise ValueError("Fusion dataset would exceed the 3 GB hard cap.")
        feature_rows.append({
            "feature_path": path.relative_to(project_root).as_posix(),
            "label": str(label),
            "video_id": video_id,
            "split": split,
        })

    output_manifest = output_root / "manifest.csv"
    with output_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["feature_path", "label", "video_id", "split"])
        writer.writeheader()
        writer.writerows(feature_rows)
    validate_dataset_size(output_root)
    return output_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-csv", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/fusion_features"))
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    scores_csv = args.scores_csv if args.scores_csv.is_absolute() else project_root / args.scores_csv
    output_root = args.output_dir if args.output_dir.is_absolute() else project_root / args.output_dir
    manifest = prepare_fusion_dataset(scores_csv.resolve(), output_root.resolve(), project_root)
    print(f"Wrote fusion feature manifest: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
