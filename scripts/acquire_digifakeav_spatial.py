"""Acquire a balanced DigiFakeAV subset without downloading whole TAR shards.

The script uses HTTP byte ranges against Hugging Face's Xet-backed file endpoint.
It indexes TAR headers remotely, then retrieves only selected sampled-frame byte
ranges, shape metadata, and available WAV audio members. It never downloads a
complete video frame array or TAR shard.

Safety: if the endpoint does not return HTTP 206 with a valid Content-Range, the
script aborts. It never falls back to downloading a complete archive.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import shutil
import sys
import tarfile
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Optional

import cv2
import numpy as np
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.services.media import align_yunet_face  # noqa: E402

REPO_ID = "cambrain/DigiFakeAV"
DATASET_REVISION = "395b1fa4d494e7474ccaccd638d9ed2df7701d59"
BASE_URL = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{DATASET_REVISION}/"
# These specific shards were selected after checking the current HF file listing.
# The real shard is large, but only sampled frame ranges are retrieved.
ARCHIVES = {
    "real": "Real_with_audio/DigiFakeAV_real_9501_10000.tar",
    "fake_fvra": "FVRA/DigiFakeAV_FVRA_16501_16580.tar",
    "fake_fvfa_echomimic": "FVFA_with_audio/DigiFakeAV_echomimic_20398_20500.tar",
    "fake_fvfa_hallo": "FVFA_with_audio/DigiFakeAV_hallo_20001_20397.tar",
    "fake_fvfa_sonic": "FVFA_with_audio/DigiFakeAV_sonic_00001_00300.tar",
}
SUFFIXES = (
    (".frames.npy", "frames"),
    (".height.txt", "height"),
    (".width.txt", "width"),
    (".num_frames.txt", "num_frames"),
    (".audio.wav", "audio"),
)
REQUIRED_MEMBER_KINDS = {"frames", "height", "width", "num_frames"}
FPS_ASSUMPTION = 25.0  # DigiFakeAV's published reconstruction example defaults to 25 fps.
FRAME_RANGE_BLOCK_SIZE = 1024 * 1024
MAX_DATASET_GB = 3.0
MAX_DATASET_BYTES = 3_000_000_000


def sample_frame_indices(frame_count: int, sample_interval: float, max_samples: int) -> list[int]:
    step = max(1, int(round(FPS_ASSUMPTION * sample_interval)))
    indices = list(range(0, frame_count, step))
    if len(indices) > max_samples:
        indices = np.linspace(0, frame_count - 1, max_samples, dtype=int).tolist()
    return indices


class RangeNotSupported(RuntimeError):
    pass


class DownloadBudgetExceeded(RuntimeError):
    pass


def validate_dataset_budgets(target_gb: float, max_gb: float) -> None:
    if (
        not math.isfinite(target_gb)
        or not math.isfinite(max_gb)
        or target_gb <= 0
        or max_gb <= 0
        or target_gb > max_gb
        or max_gb > MAX_DATASET_GB
    ):
        raise ValueError(
            f"Require 0 < target-gb <= max-gb <= {MAX_DATASET_GB:g} GB."
        )


def dataset_storage_bytes(output_root: Path) -> int:
    if not output_root.exists():
        return 0
    return sum(path.stat().st_size for path in output_root.rglob("*") if path.is_file())


def ensure_dataset_storage_budget(output_root: Path) -> None:
    used_bytes = dataset_storage_bytes(output_root)
    if used_bytes > MAX_DATASET_BYTES:
        raise DownloadBudgetExceeded(
            "Retained dataset exceeds the 3 GB hard cap: "
            f"{used_bytes:,} > {MAX_DATASET_BYTES:,} bytes."
        )


def retain_selected_records(
    output_root: Path,
    completed: dict[str, dict],
    selected_ids: set[str],
) -> dict[str, dict]:
    stale_ids = set(completed).difference(selected_ids)
    for video_id in stale_ids:
        if video_id in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9_.-]+", video_id):
            raise ValueError(f"Unsafe video ID in acquisition checkpoint: {video_id!r}")
        face_directory = output_root / "faces" / video_id
        if face_directory.exists():
            shutil.rmtree(face_directory)
        audio_file = output_root / "audio" / f"{video_id}.wav"
        if audio_file.exists():
            audio_file.unlink()
    retained = {
        video_id: completed[video_id]
        for video_id in sorted(selected_ids)
        if video_id in completed
    }
    checkpoint_path = output_root / "processing_checkpoint.jsonl"
    temporary_path = checkpoint_path.with_suffix(".jsonl.tmp")
    temporary_path.write_text(
        "".join(json.dumps(item) + "\n" for item in retained.values()),
        encoding="utf-8",
    )
    temporary_path.replace(checkpoint_path)
    return retained


class ByteBudget:
    def __init__(
        self,
        max_bytes: int,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ):
        self.max_bytes = max_bytes
        self.used_bytes = 0
        self.on_progress = on_progress

    def ensure(self, amount: int) -> None:
        if self.used_bytes + amount > self.max_bytes:
            raise DownloadBudgetExceeded(
                f"HTTP range transfer would exceed the hard cap: "
                f"{self.used_bytes + amount:,} > {self.max_bytes:,} bytes."
            )

    def consume(self, amount: int) -> None:
        self.ensure(amount)
        self.used_bytes += amount
        if self.on_progress is not None:
            self.on_progress(self.used_bytes, self.max_bytes)


class DownloadProgress:
    def __init__(self, minimum_bytes: int = 100_000_000):
        self.minimum_bytes = minimum_bytes
        self.last_report_bytes = 0

    @staticmethod
    def _format_bytes(value: int) -> str:
        if value < 1_000:
            return f"{value:,} B"
        if value < 1_000_000:
            return f"{value / 1_000:.1f} KB"
        if value < 1_000_000_000:
            return f"{value / 1_000_000:.1f} MB"
        return f"{value / 1_000_000_000:.2f} GB"

    def __call__(self, used_bytes: int, max_bytes: int) -> None:
        if self.last_report_bytes and used_bytes - self.last_report_bytes < self.minimum_bytes:
            return

        fraction = min(used_bytes / max_bytes, 1.0)
        percent = fraction * 100
        bar_width = 24
        filled = int(bar_width * fraction)
        bar = "=" * filled + " " * (bar_width - filled)
        print(
            f"Network download: [{bar}] {percent:5.1f}% "
            f"({self._format_bytes(used_bytes)} / {self._format_bytes(max_bytes)} transfer cap)",
            flush=True,
        )
        self.last_report_bytes = used_bytes


class HTTPRangeFile:
    """Small seekable file facade backed only by verified HTTP Range responses."""

    def __init__(
        self,
        url: str,
        budget: ByteBudget,
        block_size: int = 64 * 1024,
        cache_blocks: int = 8,
        timeout: tuple[int, int] = (30, 120),
        session=None,
    ):
        self.url = url
        self.budget = budget
        self.block_size = block_size
        self.cache_blocks = cache_blocks
        self.timeout = timeout
        self.session = session or requests.Session()
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        self.position = 0
        self.closed = False
        self.size = self._probe_size()

    def _request_range(self, start: int, end: int) -> bytes:
        expected = end - start + 1
        last_error = None
        for attempt in range(5):
            response = None
            try:
                self.budget.ensure(expected)
                response = self.session.get(
                    self.url,
                    headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                    stream=True,
                    timeout=self.timeout,
                )
                if response.status_code != 206:
                    if response.status_code == 200:
                        raise RangeNotSupported(
                            "Hugging Face returned HTTP 200 to a byte-range request. "
                            "Refusing to download the full TAR shard."
                        )
                    raise RuntimeError(f"Range request returned HTTP {response.status_code}.")
                content_range = response.headers.get("Content-Range", "")
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range.strip())
                if not match:
                    raise RangeNotSupported(f"Missing/invalid Content-Range: {content_range!r}")
                got_start, got_end, total = map(int, match.groups())
                if got_start != start or got_end != end:
                    raise RangeNotSupported(
                        f"Server returned bytes {got_start}-{got_end}; requested {start}-{end}."
                    )
                if total != self.size and hasattr(self, "size"):
                    raise RuntimeError("Remote file size changed during the session.")
                self.budget.consume(expected)
                data = response.raw.read(expected + 1)
                if len(data) != expected:
                    raise IOError(f"Short range response: expected {expected}, received {len(data)}.")
                return data
            except RangeNotSupported:
                raise
            except DownloadBudgetExceeded:
                raise
            except Exception as exc:
                last_error = exc
                if attempt == 4:
                    break
                time.sleep(min(2 ** attempt, 8))
            finally:
                if response is not None:
                    response.close()
        raise RuntimeError(f"HTTP range request failed after retries: {last_error}")

    def _probe_size(self) -> int:
        # A one-byte range both proves range support and exposes the complete file size.
        self.budget.ensure(1)
        response = self.session.get(
            self.url,
            headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"},
            stream=True,
            timeout=self.timeout,
        )
        try:
            if response.status_code != 206:
                if response.status_code == 200:
                    raise RangeNotSupported(
                        "This Hugging Face endpoint does not honor byte ranges. "
                        "Refusing to download the full TAR shard; no archive download was started."
                    )
                raise RuntimeError(f"Range probe returned HTTP {response.status_code}.")
            match = re.fullmatch(
                r"bytes 0-0/(\d+)", response.headers.get("Content-Range", "").strip()
            )
            if not match:
                raise RangeNotSupported("Range probe did not return a valid Content-Range header.")
            self.budget.consume(1)
            if len(response.raw.read(2)) != 1:
                raise IOError("Range probe did not return exactly one byte.")
            return int(match.group(1))
        finally:
            response.close()

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            position = offset
        elif whence == 1:
            position = self.position + offset
        elif whence == 2:
            position = self.size + offset
        else:
            raise ValueError("Invalid whence")
        if position < 0:
            raise ValueError("Negative seek position")
        self.position = min(position, self.size)
        return self.position

    def tell(self) -> int:
        return self.position

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed range file")
        if size is None or size < 0:
            raise ValueError("Unbounded reads are disabled for remote TAR files.")
        if size == 0 or self.position >= self.size:
            return b""
        remaining = min(size, self.size - self.position)
        chunks = []
        while remaining:
            block_index = self.position // self.block_size
            block_start = block_index * self.block_size
            block_end = min(block_start + self.block_size, self.size) - 1
            if block_index not in self.cache:
                self.cache[block_index] = self._request_range(block_start, block_end)
                self.cache.move_to_end(block_index)
                while len(self.cache) > self.cache_blocks:
                    self.cache.popitem(last=False)
            else:
                self.cache.move_to_end(block_index)
            block = self.cache[block_index]
            offset = self.position - block_start
            take = min(remaining, len(block) - offset)
            chunks.append(block[offset:offset + take])
            self.position += take
            remaining -= take
        return b"".join(chunks)

    def close(self) -> None:
        self.closed = True
        self.cache.clear()


@dataclass
class VideoRecord:
    video_id: str
    label: str
    category: str
    archive_path: str
    prefix: str
    members: dict[str, tarfile.TarInfo]
    frame_member_size: int
    height: int
    width: int
    frame_count: int
    source_group: str

    @property
    def frame_size_bytes(self) -> int:
        return self.height * self.width * 3

    def estimated_sample_bytes(self, sample_interval: float, max_samples: int,
                               block_size: int = FRAME_RANGE_BLOCK_SIZE) -> int:
        # Estimate the actual byte-range blocks needed for the sampled frames,
        # accounting for block alignment rather than just raw pixel payload size.
        blocks = set()
        member_offset = self.members["frames"].offset_data
        for frame_index in sample_frame_indices(self.frame_count, sample_interval, max_samples):
            start = member_offset + frame_index * self.frame_size_bytes
            end = start + self.frame_size_bytes - 1
            blocks.update(range(start // block_size, end // block_size + 1))
        return len(blocks) * block_size


class RemoteTarArchive:
    def __init__(self, archive_path: str, budget: ByteBudget, source_group: str,
                 max_candidates: int = 30, session=None):
        self.archive_path = archive_path
        self.source_group = source_group
        self.reader = HTTPRangeFile(BASE_URL + archive_path, budget, session=session)
        self.tar = tarfile.open(fileobj=self.reader, mode="r:")
        self.records = self._index(max_candidates=max_candidates)

    def _read_small_member(self, member: tarfile.TarInfo) -> bytes:
        if member.size > 256:
            raise ValueError(f"Unexpectedly large metadata member: {member.name}")
        source = self.tar.extractfile(member)
        if source is None:
            raise RuntimeError(f"Could not read TAR metadata member {member.name}")
        with source:
            data = source.read(member.size + 1)
        if len(data) != member.size:
            raise IOError(f"Metadata size mismatch for {member.name}")
        return data

    def _index(self, max_candidates: int = 30) -> list[VideoRecord]:
        # Iterate TAR headers lazily and stop after a bounded number of complete
        # video records. getmembers() would scan every record in a multi-GB shard
        # before we can select a tiny portfolio-sized subset.
        grouped: dict[str, dict[str, tarfile.TarInfo]] = defaultdict(dict)
        complete_prefixes: set[str] = set()
        candidate_limit_reached = False
        for member in self.tar:
            if not member.isfile():
                continue
            name = PurePosixPath(member.name).as_posix()
            for suffix, kind in SUFFIXES:
                if name.endswith(suffix):
                    prefix = name[:-len(suffix)]
                    grouped[prefix][kind] = member
                    if REQUIRED_MEMBER_KINDS.issubset(grouped[prefix]):
                        complete_prefixes.add(prefix)
                    break
            if candidate_limit_reached:
                break
            if len(complete_prefixes) >= max_candidates:
                candidate_limit_reached = True
        records = []
        category = Path(self.archive_path).parts[0]
        label = "real" if category == "Real_with_audio" else "fake"
        for prefix, members in grouped.items():
            if not REQUIRED_MEMBER_KINDS.issubset(members):
                continue
            try:
                height = int(self._read_small_member(members["height"]).decode("ascii").strip())
                width = int(self._read_small_member(members["width"]).decode("ascii").strip())
                frame_count = int(self._read_small_member(members["num_frames"]).decode("ascii").strip())
                if not (1 <= height <= 8192 and 1 <= width <= 8192 and 1 <= frame_count <= 100000):
                    continue
                expected_frame_bytes = frame_count * height * width * 3
                if members["frames"].size != expected_frame_bytes:
                    continue
            except (ValueError, UnicodeDecodeError, IOError):
                continue
            basename = PurePosixPath(prefix).name
            video_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{category}_{basename}")
            records.append(VideoRecord(
                video_id=video_id,
                label=label,
                category=category,
                archive_path=self.archive_path,
                prefix=prefix,
                members=members,
                frame_member_size=members["frames"].size,
                height=height,
                width=width,
                frame_count=frame_count,
                source_group=self.source_group,
            ))
        return sorted(records, key=lambda record: record.video_id)

    def read_frame(self, record: VideoRecord, frame_index: int) -> bytes:
        if not 0 <= frame_index < record.frame_count:
            raise IndexError(f"Frame index out of range for {record.video_id}: {frame_index}")
        member = record.members["frames"]
        relative_offset = frame_index * record.frame_size_bytes
        if relative_offset + record.frame_size_bytes > record.frame_member_size:
            raise IOError(f"Frame range exceeds the raw array for {record.video_id}")
        offset = member.offset_data + relative_offset
        self.reader.seek(offset)
        data = self.reader.read(record.frame_size_bytes)
        if len(data) != record.frame_size_bytes:
            raise IOError(f"Short raw-frame range for {record.video_id}, frame {frame_index}")
        return data

    def extract_audio(self, record: VideoRecord, output_path: Path) -> Path | None:
        member = record.members.get("audio")
        if member is None or member.size <= 0:
            return None
        if output_path.is_file() and output_path.stat().st_size == member.size:
            return output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.reader.seek(member.offset_data)
        remaining = member.size
        try:
            with output_path.open("wb") as target:
                while remaining:
                    chunk = self.reader.read(min(FRAME_RANGE_BLOCK_SIZE, remaining))
                    if not chunk:
                        raise IOError(f"Short audio member read for {record.video_id}")
                    target.write(chunk)
                    remaining -= len(chunk)
        except Exception:
            output_path.unlink(missing_ok=True)
            raise
        return output_path

    def close(self) -> None:
        self.tar.close()
        self.reader.close()


def select_balanced_records(
    records_by_group: dict[str, list[VideoRecord]], target_bytes: int, seed: int,
    sample_interval: float, max_samples: int,
) -> list[VideoRecord]:
    """Balance real/fake counts and spread fake examples across every source group."""
    if "real" not in records_by_group:
        raise ValueError("A real-video candidate group is required.")
    fake_groups = sorted(key for key in records_by_group if key != "real")
    if not fake_groups:
        raise ValueError("At least one fake-video candidate group is required.")
    rng = random.Random(seed)
    shuffled = {key: list(value) for key, value in records_by_group.items()}
    for values in shuffled.values():
        rng.shuffle(values)

    group_count = len(fake_groups)
    max_k = min(
        len(shuffled["real"]) // group_count,
        *(len(shuffled[key]) for key in fake_groups),
    )
    min_k = max(1, (3 + group_count - 1) // group_count)
    best: list[VideoRecord] = []
    for k in range(min_k, max_k + 1):
        proposed = shuffled["real"][:group_count * k]
        for key in fake_groups:
            proposed = proposed + shuffled[key][:k]
        real_count = sum(record.label == "real" for record in proposed)
        fake_count = sum(record.label == "fake" for record in proposed)
        if real_count < 3 or fake_count < 3:
            continue
        if sum(record.estimated_sample_bytes(sample_interval, max_samples) for record in proposed) > target_bytes:
            break
        best = proposed

    if not best:
        per_group_minimum = sum(
            min(record.estimated_sample_bytes(sample_interval, max_samples) for record in shuffled[key]) * (group_count if key == "real" else min_k)
            for key in records_by_group if shuffled[key]
        )
        raise ValueError(
            "Not enough budget/candidates for a split-ready balanced set "
            f"(at least {group_count * min_k} real videos and {min_k} from each fake source group). "
            f"Approximate minimum: {per_group_minimum:,} bytes."
        )
    return sorted(best, key=lambda record: record.video_id)


def load_yunet(model_path: Path):
    if not model_path.is_file():
        raise FileNotFoundError(
            f"YuNet weights not found: {model_path}. Keep the existing "
            "models/face_detection_yunet_2023mar.onnx file in place."
        )
    if not hasattr(cv2, "FaceDetectorYN"):
        raise RuntimeError("Installed OpenCV does not expose FaceDetectorYN.")
    return cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), 0.8, 0.3, 5000)


def align_face(frame_bgr: np.ndarray, detection: np.ndarray) -> np.ndarray | None:
    return align_yunet_face(frame_bgr, detection)


def process_record(
    record: VideoRecord,
    archive: RemoteTarArchive,
    project_root: Path,
    output_root: Path,
    detector,
    sample_interval: float,
    max_samples: int,
) -> tuple[list[dict], dict]:
    indices = sample_frame_indices(record.frame_count, sample_interval, max_samples)
    face_dir = output_root / "faces" / record.video_id
    if face_dir.exists():
        shutil.rmtree(face_dir)
    face_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    detections_count = 0
    for frame_index in indices:
        # Only the sampled raw RGB frame bytes are fetched; the full video array is never downloaded.
        raw_frame = archive.read_frame(record, frame_index)
        frame_rgb = np.frombuffer(raw_frame, dtype=np.uint8).reshape(record.height, record.width, 3)
        frame_bgr = np.ascontiguousarray(frame_rgb[:, :, ::-1])
        detector.setInputSize((record.width, record.height))
        _, detections = detector.detect(frame_bgr)
        if detections is None:
            continue
        for face_index, detection in enumerate(detections):
            detections_count += 1
            aligned = align_face(frame_bgr, detection)
            if aligned is None:
                continue
            image_name = f"{record.video_id}_f{frame_index:07d}_face{face_index:02d}.jpg"
            image_path = face_dir / image_name
            if not cv2.imwrite(str(image_path), aligned):
                raise IOError(f"Failed to save aligned face: {image_path}")
            rows.append({
                "image_path": image_path.relative_to(project_root).as_posix(),
                "label": "0" if record.label == "real" else "1",
                "video_id": record.video_id,
                "source_category": record.category,
                "source_group": record.source_group,
            })
    audio_path = (
        archive.extract_audio(
            record, output_root / "audio" / f"{record.video_id}.wav"
        )
        if record.members.get("audio") is not None
        else None
    )
    summary = {
        "video_id": record.video_id,
        "label": record.label,
        "source_category": record.category,
        "source_group": record.source_group,
        "source_archive": record.archive_path,
        "source_bytes": record.estimated_sample_bytes(sample_interval, max_samples),
        "frames_total": record.frame_count,
        "frames_sampled": len(indices),
        "faces_detected": detections_count,
        "aligned_faces_saved": len(rows),
        "audio_bytes": audio_path.stat().st_size if audio_path is not None else 0,
    }
    return rows, summary


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def finalize_dataset(rows: list[dict], summaries: list[dict], output_root: Path,
                     project_root: Path, target_bytes: int, transferred_bytes: int,
                     seed: int, sample_interval: float, max_samples: int) -> dict:
    if not rows:
        raise RuntimeError("No aligned faces were produced; refusing to write a training manifest.")
    from prepare_spatial_manifest import stratified_video_splits

    split_rows = [{"video_id": r["video_id"], "label": r["label"]} for r in rows]
    split_map = stratified_video_splits(split_rows, seed=seed, train_ratio=0.8, val_ratio=0.1)
    for row in rows:
        row["split"] = split_map[row["video_id"]]
        audio_path = output_root / "audio" / f"{row['video_id']}.wav"
        row["audio_path"] = (
            audio_path.relative_to(project_root).as_posix()
            if audio_path.is_file()
            else ""
        )

    raw_csv = output_root / "spatial_manifest_raw.csv"
    split_csv = output_root / "spatial_manifest.csv"
    fields = [
        "image_path", "label", "video_id", "split", "source_category",
        "source_group", "audio_path",
    ]
    raw_fields = [
        "image_path", "label", "video_id", "source_category",
        "source_group", "audio_path",
    ]
    raw_rows = [{key: row[key] for key in raw_fields} for row in rows]
    write_csv(raw_csv, raw_rows, raw_fields)
    write_csv(split_csv, rows, fields)

    split_summary = {}
    for split in ("train", "val", "test"):
        subset = [r for r in rows if r["split"] == split]
        split_summary[split] = {
            "aligned_faces": len(subset),
            "videos": len({r["video_id"] for r in subset}),
            "real_faces": sum(r["label"] == "0" for r in subset),
            "fake_faces": sum(r["label"] == "1" for r in subset),
        }
    aligned_face_bytes = sum((project_root / row["image_path"]).stat().st_size for row in rows)
    report = {
        "dataset": REPO_ID,
        "dataset_revision": DATASET_REVISION,
        "purpose": "DINO-MAC spatial training subset",
        "sampling": {
            "fps_assumption": FPS_ASSUMPTION,
            "sample_interval_seconds": sample_interval,
            "max_samples_per_video": max_samples,
            "frame_sampling": "uniform interval; evenly spaced cap when above max_samples",
        },
        "source_shards": sorted({x["source_archive"] for x in summaries}),
        "target_selected_frame_range_bytes": target_bytes,
        "http_range_bytes_transferred_this_run": transferred_bytes,
        "videos_processed": len(summaries),
        "real_videos": sum(x["label"] == "real" for x in summaries),
        "fake_videos": sum(x["label"] == "fake" for x in summaries),
        "fake_fvra_videos": sum(x["source_category"] == "FVRA" for x in summaries),
        "fake_fvfa_videos": sum(x["source_category"] == "FVFA_with_audio" for x in summaries),
        "fake_source_group_counts": {
            group: sum(x["source_group"] == group for x in summaries)
            for group in sorted({x["source_group"] for x in summaries if x["label"] == "fake"})
        },
        "sampled_frames": sum(x["frames_sampled"] for x in summaries),
        "faces_detected": sum(x["faces_detected"] for x in summaries),
        "aligned_faces": len(rows),
        "aligned_face_storage_bytes": aligned_face_bytes,
        "audio_videos": sum(x.get("audio_bytes", 0) > 0 for x in summaries),
        "audio_storage_bytes": sum(x.get("audio_bytes", 0) for x in summaries),
        "dataset_storage_hard_cap_bytes": MAX_DATASET_BYTES,
        "videos_with_no_aligned_faces": [x["video_id"] for x in summaries if x["aligned_faces_saved"] == 0],
        "split_summary": split_summary,
        "manifest_raw": raw_csv.relative_to(project_root).as_posix(),
        "manifest": split_csv.relative_to(project_root).as_posix(),
        "videos": summaries,
        "quality_notes": [
            "Splits are source-video-disjoint and stratified by real/fake label.",
            "FV-RA and FV-FA are both fake for spatial video analysis.",
            "The selected fake subset is balanced across the configured fake source groups; it is not a complete coverage of every DigiFakeAV generator.",
            "Audio is retained only when the selected source TAR includes a WAV member.",
            "A source video with no aligned face remains in the report but contributes no image rows.",
            "HTTP transfer bytes are for this run; on resume, earlier range traffic is not added to this counter.",
            "The downloader enforces a maximum 3 GB (3,000,000,000 bytes) transfer budget and retained face-image dataset size.",
        ],
    }
    (output_root / "dataset_quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--target-gb", type=float, default=0.25,
                        help="Target sampled-frame range blocks (default: 0.25 GB / 250 MB).")
    parser.add_argument("--max-gb", type=float, default=0.5,
                        help="Hard cap on HTTP range bytes per run, up to 3 GB (default: 0.5 GB / 500 MB).")
    parser.add_argument("--sample-interval-seconds", type=float, default=1.0)
    parser.add_argument("--max-samples-per-video", type=int, default=6)
    parser.add_argument("--max-candidates-per-shard", type=int, default=30,
                        help="Maximum complete video records indexed per TAR shard (default: 30).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        validate_dataset_budgets(args.target_gb, args.max_gb)
    except ValueError as exc:
        parser.error(str(exc))
    if args.sample_interval_seconds <= 0 or args.max_samples_per_video <= 0 or args.max_candidates_per_shard < 3:
        parser.error("Sampling interval and max samples must be positive; candidates per shard must be at least 3.")

    project_root = args.project_root.resolve()
    output_root = project_root / "data" / "processed" / "digifakeav_spatial"
    output_root.mkdir(parents=True, exist_ok=True)
    try:
        ensure_dataset_storage_budget(output_root)
    except DownloadBudgetExceeded as exc:
        parser.error(str(exc))
    model_path = project_root / "models" / "face_detection_yunet_2023mar.onnx"
    detector = load_yunet(model_path)
    max_bytes = int(args.max_gb * 1_000_000_000)
    target_bytes = int(args.target_gb * 1_000_000_000)
    budget = ByteBudget(max_bytes, on_progress=DownloadProgress())
    print(
        f"Starting selective dataset download (HTTP byte ranges; "
        f"transfer cap {args.max_gb:.1f} GB).",
        flush=True,
    )

    archives: dict[str, RemoteTarArchive] = {}
    try:
        records_by_group = {}
        for group, archive_path in ARCHIVES.items():
            print(f"Indexing TAR headers with byte ranges: {archive_path}", flush=True)
            archive = RemoteTarArchive(
                archive_path, budget, source_group=group,
                max_candidates=args.max_candidates_per_shard,
            )
            archives[group] = archive
            records_by_group[group] = archive.records
            print(f"  indexed {len(archive.records)} complete video records", flush=True)

        # Keep frame-range blocks modest: this is a capped portfolio subset, not
        # a bulk dataset mirror. The header scan itself is lazy and candidate-bounded.
        for archive in archives.values():
            archive.reader.block_size = FRAME_RANGE_BLOCK_SIZE
            archive.reader.cache_blocks = 2
            archive.reader.cache.clear()

        selected = select_balanced_records(
            records_by_group, target_bytes, args.seed,
            args.sample_interval_seconds, args.max_samples_per_video,
        )
        selected_frame_range_bytes = sum(
            x.estimated_sample_bytes(args.sample_interval_seconds, args.max_samples_per_video)
            for x in selected
        )
        print(
            f"Selected {len(selected)} videos ({sum(x.label == 'real' for x in selected)} real, "
            f"{sum(x.label == 'fake' for x in selected)} fake); "
            f"{selected_frame_range_bytes / 1_000_000_000:.2f} GB of estimated sampled-frame range blocks.",
            flush=True,
        )

        done_file = output_root / "processing_checkpoint.jsonl"
        completed = {}
        if done_file.is_file():
            for line in done_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    completed[item["video_id"]] = item
        all_rows = []
        for record in selected:
            if record.video_id in completed:
                audio_path = archives[record.source_group].extract_audio(
                    record, output_root / "audio" / f"{record.video_id}.wav"
                )
                if audio_path is not None:
                    completed[record.video_id]["audio_bytes"] = audio_path.stat().st_size
                    try:
                        ensure_dataset_storage_budget(output_root)
                    except DownloadBudgetExceeded:
                        audio_path.unlink(missing_ok=True)
                        raise
                    with done_file.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(completed[record.video_id]) + "\n")
                print(f"Resume: already processed {record.video_id}", flush=True)
                continue
            group = record.source_group
            rows, summary = process_record(
                record, archives[group], project_root, output_root, detector,
                args.sample_interval_seconds, args.max_samples_per_video,
            )
            try:
                ensure_dataset_storage_budget(output_root)
            except DownloadBudgetExceeded:
                shutil.rmtree(output_root / "faces" / record.video_id)
                (output_root / "audio" / f"{record.video_id}.wav").unlink(missing_ok=True)
                raise
            with done_file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(summary) + "\n")
            completed[record.video_id] = summary
            all_rows.extend(rows)
            print(
                f"{record.video_id}: {summary['aligned_faces_saved']} aligned faces "
                f"from {summary['frames_sampled']} sampled frames",
                flush=True,
            )

        # Rebuild rows from all completed video face folders so resume produces a complete manifest.
        all_rows = []
        summaries = []
        for record in selected:
            summary = completed.get(record.video_id)
            if summary is None:
                continue
            summaries.append(summary)
            face_dir = output_root / "faces" / record.video_id
            for image_path in sorted(face_dir.glob("*.jpg")):
                all_rows.append({
                    "image_path": image_path.relative_to(project_root).as_posix(),
                    "label": "0" if record.label == "real" else "1",
                    "video_id": record.video_id,
                    "source_category": record.category,
                    "source_group": record.source_group,
                    "audio_path": (
                        (output_root / "audio" / f"{record.video_id}.wav").relative_to(project_root).as_posix()
                        if (output_root / "audio" / f"{record.video_id}.wav").is_file()
                        else ""
                    ),
                })
        report = finalize_dataset(
            all_rows, summaries, output_root, project_root,
            selected_frame_range_bytes, budget.used_bytes, args.seed,
            args.sample_interval_seconds, args.max_samples_per_video,
        )
        completed = retain_selected_records(
            output_root, completed, {record.video_id for record in selected}
        )
        ensure_dataset_storage_budget(output_root)
        print("\nDataset preparation complete:")
        print(json.dumps({k: v for k, v in report.items() if k != "videos"}, indent=2))
        return 0
    finally:
        for archive in archives.values():
            archive.close()


if __name__ == "__main__":
    raise SystemExit(main())
