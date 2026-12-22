from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.core.config import MAX_SAMPLED_FRAMES  # noqa: E402
from app.services.datasets import dataset_size_bytes, validate_dataset_size  # noqa: E402
from app.services.inference import (  # noqa: E402
    audio_energy_features,
    audio_log_mel_segments,
    mouth_motion_features,
)
from app.services.media import (  # noqa: E402
    extract_audio,
    extract_video_evidence,
    load_audio_samples,
    probe_video,
)
from scripts.train_model import parse_label  # noqa: E402


BRANCHES = {"temporal", "audio", "av_sync"}


def read_video_manifest(path: Path, project_root: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Video manifest not found: {path}")
    validate_dataset_size(path.parent)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"video_path", "label", "video_id", "split"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing))}")
        rows = []
        video_splits = {}
        splits: dict[str, set[int]] = defaultdict(set)
        source_paths = set()
        for line, row in enumerate(reader, 2):
            source = Path(row["video_path"])
            if not source.is_absolute():
                source = project_root / source
            source = source.resolve()
            if not source.is_file():
                raise FileNotFoundError(f"Line {line}: video not found: {source}")
            video_id = row["video_id"].strip()
            split = row["split"].strip().lower()
            if not video_id or split not in {"train", "val", "test"}:
                raise ValueError(f"Line {line}: require video_id and train/val/test split.")
            label = parse_label(row["label"])
            previous = video_splits.setdefault(video_id, split)
            if previous != split:
                raise ValueError(f"Video {video_id!r} appears in multiple splits.")
            splits[split].add(label)
            source_paths.add(source)
            rows.append({
                "video_path": str(source),
                "video_id": video_id,
                "label": str(label),
                "split": split,
            })
    if not rows:
        raise ValueError("The video manifest is empty.")
    if any(splits[split] != {0, 1} for split in ("train", "val", "test")):
        raise ValueError("Train, validation and test splits must each contain real and fake videos.")
    source_bytes = sum(path.stat().st_size for path in source_paths)
    if source_bytes > 3_000_000_000:
        raise ValueError(
            f"Referenced source videos total {source_bytes:,} bytes; the hard cap is 3,000,000,000 bytes."
        )
    return rows


def prepare_features(
    branch: str,
    manifest_path: Path,
    output_root: Path,
    project_root: Path,
) -> Path:
    if branch not in BRANCHES:
        raise ValueError(f"Branch must be one of {', '.join(sorted(BRANCHES))}.")
    rows = read_video_manifest(manifest_path, project_root)
    output_root.mkdir(parents=True, exist_ok=True)
    work_root = output_root / ".work"
    work_root.mkdir(exist_ok=True)
    output_rows = []
    try:
        for index, row in enumerate(rows, 1):
            video_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", row["video_id"])
            media_work = work_root / video_id
            shutil.rmtree(media_work, ignore_errors=True)
            media_work.mkdir(parents=True, exist_ok=True)
            metadata = probe_video(Path(row["video_path"]))
            evidence = extract_video_evidence(
                Path(row["video_path"]), media_work, metadata["duration_seconds"]
            )
            sequence = evidence["dominant_face_sequence"]

            if branch == "temporal":
                if len(sequence) < 2:
                    raise ValueError(
                        f"Video {row['video_id']!r} has fewer than two sampled face crops."
                    )
                frames = []
                for record in sequence[:MAX_SAMPLED_FRAMES]:
                    frame = cv2.imread(record["path"], cv2.IMREAD_COLOR)
                    if frame is None:
                        raise ValueError(f"Could not read face crop for video {row['video_id']!r}.")
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                while len(frames) < MAX_SAMPLED_FRAMES:
                    frames.append(frames[-1].copy())
                features = np.stack(frames).astype(np.uint8)
            else:
                audio_path = extract_audio(Path(row["video_path"]), media_work)
                if audio_path is None:
                    raise ValueError(f"Video {row['video_id']!r} has no extractable audio.")
                samples, _ = load_audio_samples(audio_path)
                if branch == "audio":
                    features = audio_log_mel_segments(samples).mean(dim=0).numpy()
                else:
                    if len(sequence) < 2:
                        raise ValueError(
                            f"Video {row['video_id']!r} has fewer than two sampled face crops."
                        )
                    features = np.stack([
                        audio_energy_features(samples),
                        mouth_motion_features(sequence),
                    ])

            feature_path = output_root / f"{video_id}.npy"
            np.save(feature_path, features, allow_pickle=False)
            if dataset_size_bytes(output_root) > 3_000_000_000:
                feature_path.unlink(missing_ok=True)
                raise ValueError("Prepared feature dataset would exceed the 3 GB hard cap.")
            output_rows.append({
                "feature_path": feature_path.relative_to(project_root).as_posix(),
                "label": row["label"],
                "video_id": row["video_id"],
                "split": row["split"],
            })
            shutil.rmtree(media_work, ignore_errors=True)
            print(f"[{index}/{len(rows)}] prepared {row['video_id']}", flush=True)

        output_manifest = output_root / "manifest.csv"
        with output_manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["feature_path", "label", "video_id", "split"],
            )
            writer.writeheader()
            writer.writerows(output_rows)
        validate_dataset_size(output_root)
        return output_manifest
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=sorted(BRANCHES), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    manifest = args.manifest if args.manifest.is_absolute() else project_root / args.manifest
    output_root = args.output_dir
    if output_root is None:
        output_root = project_root / "data" / "processed" / f"{args.branch}_features"
    elif not output_root.is_absolute():
        output_root = project_root / output_root
    output_manifest = prepare_features(
        args.branch, manifest.resolve(), output_root.resolve(), project_root
    )
    print(f"Wrote feature manifest: {output_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
