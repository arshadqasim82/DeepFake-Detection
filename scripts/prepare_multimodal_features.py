"""Prepare temporal, audio, and A/V-sync features from the bounded DigiFakeAV subset."""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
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
from app.services.media import load_audio_samples  # noqa: E402
from scripts.prepare_spatial_manifest import stratified_video_splits  # noqa: E402
from scripts.train_model import parse_label  # noqa: E402

BRANCHES = {"temporal", "audio", "av_sync"}
SPLITS = {"train", "val", "test"}
FRAME_PATTERN = re.compile(r"_f(\d+)_face(\d+)\.jpg$", re.IGNORECASE)


def _read_videos(manifest: Path, project_root: Path) -> dict[str, dict]:
    if not manifest.is_file():
        raise FileNotFoundError(f"Spatial manifest not found: {manifest}")
    dataset_root = manifest.parent.resolve()
    validate_dataset_size(dataset_root)
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "label", "video_id", "split"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Spatial manifest is missing columns: {', '.join(sorted(missing))}")
        videos: dict[str, dict] = {}
        for line, row in enumerate(reader, 2):
            video_id = row["video_id"].strip()
            split = row["split"].strip().lower()
            if not video_id or split not in SPLITS:
                raise ValueError(f"Line {line}: require video_id and train/val/test split.")
            label = parse_label(row["label"])
            image_path = Path(row["image_path"])
            if not image_path.is_absolute():
                image_path = project_root / image_path
            image_path = image_path.resolve()
            if not image_path.is_file():
                raise FileNotFoundError(f"Line {line}: face image not found: {image_path}")
            audio_value = row.get("audio_path", "").strip()
            audio_path = Path(audio_value) if audio_value else dataset_root / "audio" / f"{video_id}.wav"
            if audio_value and not audio_path.is_absolute():
                audio_path = project_root / audio_path
            audio_path = audio_path.resolve()

            video = videos.setdefault(video_id, {
                "video_id": video_id,
                "label": label,
                "split": split,
                "images": [],
                "audio_path": audio_path,
            })
            if video["label"] != label or video["split"] != split:
                raise ValueError(f"Video {video_id!r} has conflicting labels or splits.")
            video["images"].append(image_path)
            if video["audio_path"] != audio_path:
                raise ValueError(f"Video {video_id!r} has inconsistent audio paths.")
    if not videos:
        raise ValueError("The spatial manifest is empty.")
    return videos


def _ordered_faces(paths: list[Path]) -> list[Path]:
    def key(path: Path) -> tuple[int, int, str]:
        match = FRAME_PATTERN.search(path.name)
        if match:
            return int(match.group(1)), int(match.group(2)), path.name
        return (0, 0, path.name)

    by_frame: dict[int, tuple[int, Path]] = {}
    for path in sorted(paths, key=key):
        match = FRAME_PATTERN.search(path.name)
        frame_index, face_index = (
            (int(match.group(1)), int(match.group(2))) if match else (len(by_frame), 0)
        )
        current = by_frame.get(frame_index)
        if current is None or face_index < current[0]:
            by_frame[frame_index] = (face_index, path)
    return [by_frame[index][1] for index in sorted(by_frame)]


def _choose_splits(videos: dict[str, dict], eligible: set[str], seed: int) -> dict[str, str]:
    existing = {video_id: videos[video_id]["split"] for video_id in eligible}
    classes = {
        split: {videos[video_id]["label"] for video_id, value in existing.items() if value == split}
        for split in SPLITS
    }
    if all(classes[split] == {0, 1} for split in SPLITS):
        return existing
    rows = [
        {"video_id": video_id, "label": str(videos[video_id]["label"])}
        for video_id in sorted(eligible)
    ]
    return stratified_video_splits(rows, seed=seed)


def _extract_16khz_mono(source: Path, work_dir: Path, video_id: str) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required to normalize DigiFakeAV audio WAV files.")
    output = work_dir / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', video_id)}_16k_mono.wav"
    completed = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(source), "-vn", "-ac", "1", "-ar", "16000",
            "-c:a", "pcm_s16le", str(output),
        ],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0 or not output.is_file() or output.stat().st_size == 0:
        detail = completed.stderr.strip()[:500]
        raise RuntimeError(f"Audio normalization failed for {video_id}: {detail or 'empty WAV output'}")
    return output


def prepare_features(
    branch: str,
    manifest: Path,
    output_root: Path,
    project_root: Path = PROJECT_ROOT,
    seed: int = 42,
) -> Path:
    if branch not in BRANCHES:
        raise ValueError(f"Branch must be one of {', '.join(sorted(BRANCHES))}.")
    videos = _read_videos(manifest, project_root)
    ordered_faces = {video_id: _ordered_faces(video["images"]) for video_id, video in videos.items()}
    eligible = {
        video_id for video_id, video in videos.items()
        if (branch == "temporal" and len(ordered_faces[video_id]) >= 2)
        or (
            branch in {"audio", "av_sync"}
            and video["audio_path"].is_file()
            and (branch == "audio" or len(ordered_faces[video_id]) >= 2)
        )
    }
    if not eligible:
        raise ValueError(f"No videos have the required real inputs for the {branch} branch.")
    split_by_video = _choose_splits(videos, eligible, seed)
    output_root.mkdir(parents=True, exist_ok=True)
    work_root = output_root / ".work"
    work_root.mkdir(exist_ok=True)
    feature_rows = []
    try:
        ffmpeg_work = work_root / "audio"
        ffmpeg_work.mkdir(exist_ok=True)
        for index, video_id in enumerate(sorted(eligible), 1):
            video = videos[video_id]
            sequence = ordered_faces[video_id][:MAX_SAMPLED_FRAMES]
            if branch == "temporal":
                frames = []
                for image_path in sequence:
                    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError(f"Could not read aligned face image: {image_path}")
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
                    frames.append(image)
                while len(frames) < MAX_SAMPLED_FRAMES:
                    frames.append(frames[-1].copy())
                features = np.stack(frames).astype(np.uint8)
            else:
                normalized_audio = _extract_16khz_mono(
                    video["audio_path"], ffmpeg_work, video_id
                )
                samples, sample_rate = load_audio_samples(normalized_audio)
                if branch == "audio":
                    features = audio_log_mel_segments(samples, sample_rate).mean(dim=0).numpy()
                else:
                    sequence_records = [
                        {"path": str(path)} for path in sequence
                    ]
                    features = np.stack([
                        audio_energy_features(samples),
                        mouth_motion_features(sequence_records),
                    ])
            if not np.isfinite(features).all():
                raise ValueError(f"Non-finite {branch} features generated for {video_id}.")
            feature_path = output_root / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', video_id)}.npy"
            np.save(feature_path, features, allow_pickle=False)
            if dataset_size_bytes(output_root) > 3_000_000_000:
                feature_path.unlink(missing_ok=True)
                raise ValueError(f"Prepared {branch} dataset would exceed the 3 GB hard cap.")
            feature_rows.append({
                "feature_path": feature_path.relative_to(project_root).as_posix(),
                "label": str(video["label"]),
                "video_id": video_id,
                "split": split_by_video[video_id],
            })
            print(f"[{index}/{len(eligible)}] prepared {video_id}", flush=True)

        grouped_labels = {
            split: {int(row["label"]) for row in feature_rows if row["split"] == split}
            for split in SPLITS
        }
        if any(grouped_labels[split] != {0, 1} for split in SPLITS):
            raise ValueError(
                f"The {branch} data does not provide both classes in all splits: {grouped_labels}"
            )
        output_manifest = output_root / "manifest.csv"
        with output_manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["feature_path", "label", "video_id", "split"],
            )
            writer.writeheader()
            writer.writerows(feature_rows)
        validate_dataset_size(output_root)
        return output_manifest
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=sorted(BRANCHES), required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/digifakeav_spatial/spatial_manifest.csv"),
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    manifest = args.manifest if args.manifest.is_absolute() else project_root / args.manifest
    output_root = args.output_dir
    if output_root is None:
        output_root = project_root / "data" / "processed" / "model_features" / args.branch
    elif not output_root.is_absolute():
        output_root = project_root / output_root
    output_manifest = prepare_features(
        args.branch, manifest.resolve(), output_root.resolve(), project_root, args.seed
    )
    print(f"Wrote feature manifest: {output_manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
