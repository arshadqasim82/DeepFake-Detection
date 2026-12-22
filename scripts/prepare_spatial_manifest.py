"""Validate aligned face CSV and create video-disjoint, class-stratified splits.

Input columns: image_path,label,video_id. Labels: real/0 and fake/1.
A source video must have exactly one class label and cannot cross splits.
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


def stratified_video_splits(rows, seed=42, train_ratio=0.8, val_ratio=0.1):
    by_class = defaultdict(set)
    video_labels = {}
    for row in rows:
        video_id, label = row["video_id"], row["label"]
        if video_id in video_labels and video_labels[video_id] != label:
            raise ValueError(f"Video {video_id!r} has conflicting labels.")
        video_labels[video_id] = label
        by_class[label].add(video_id)

    for label in ("0", "1"):
        if len(by_class[label]) < 3:
            raise ValueError(
                f"Need at least 3 distinct source videos in each class for "
                f"train/validation/test; class {label} has {len(by_class[label])}."
            )

    rng = random.Random(seed)
    split_by_video = {}
    for label in ("0", "1"):
        videos = sorted(by_class[label])
        rng.shuffle(videos)
        n_train = max(1, int(len(videos) * train_ratio))
        n_val = max(1, int(len(videos) * val_ratio))
        if n_train + n_val >= len(videos):
            n_train = len(videos) - 2
            n_val = 1
        for video in videos[:n_train]:
            split_by_video[video] = "train"
        for video in videos[n_train:n_train + n_val]:
            split_by_video[video] = "val"
        for video in videos[n_train + n_val:]:
            split_by_video[video] = "test"
    return split_by_video


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--image-root", default=".")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--val", type=float, default=0.1)
    args = parser.parse_args()
    if args.train <= 0 or args.val <= 0 or args.train + args.val >= 1:
        raise SystemExit("Require train > 0, val > 0 and train + val < 1.")
    root = Path(args.image_root).resolve()
    rows = []
    with open(args.input_csv, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"image_path", "label", "video_id"}
        if not required.issubset(reader.fieldnames or []):
            raise SystemExit(f"CSV must contain columns: {sorted(required)}")
        for line, row in enumerate(reader, start=2):
            image = (root / row["image_path"]).resolve()
            try:
                image.relative_to(root)
            except ValueError:
                raise SystemExit(f"Line {line}: image path escapes image root.")
            if not image.is_file():
                raise SystemExit(f"Line {line}: image not found: {image}")
            label = row["label"].strip().lower()
            if label in {"real", "genuine", "0"}:
                label = "0"
            elif label in {"fake", "manipulated", "synthetic", "1"}:
                label = "1"
            else:
                raise SystemExit(f"Line {line}: unsupported label {label!r}")
            video_id = row["video_id"].strip()
            if not video_id:
                raise SystemExit(f"Line {line}: empty video_id")
            rows.append({"image_path": image.relative_to(root).as_posix(), "label": label, "video_id": video_id})
    if not rows:
        raise SystemExit("No images found in input CSV.")
    try:
        split_by_video = stratified_video_splits(
            rows, args.seed, args.train, args.val
        )
    except ValueError as exc:
        raise SystemExit(str(exc))
    for row in rows:
        row["split"] = split_by_video[row["video_id"]]
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "label", "video_id", "split"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} images from {len(split_by_video)} videos to {args.output_csv}")
    for split in ("train", "val", "test"):
        subset = [r for r in rows if r["split"] == split]
        print(
            f"{split}: {len(subset)} images, {len({r['video_id'] for r in subset})} videos, "
            f"{sum(r['label'] == '1' for r in subset)} fake images"
        )


if __name__ == "__main__":
    main()
