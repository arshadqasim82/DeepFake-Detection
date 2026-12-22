import importlib.util
import io
import sys
import tarfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "acquire_digifakeav_spatial.py"
spec = importlib.util.spec_from_file_location("acquire_digifakeav_spatial", SCRIPT)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


class FakeRaw:
    def __init__(self, data):
        self.data = data

    def read(self, size=-1):
        if size < 0:
            size = len(self.data)
        result, self.data = self.data[:size], self.data[size:]
        return result


class FakeResponse:
    def __init__(self, status, headers, data):
        self.status_code = status
        self.headers = headers
        self.raw = FakeRaw(data)

    def close(self):
        pass


class FakeSession:
    def __init__(self, data, status=206):
        self.data = data
        self.status = status
        self.calls = []

    def get(self, url, headers, stream, timeout):
        self.calls.append(headers["Range"])
        start_end = headers["Range"].removeprefix("bytes=")
        start, end = map(int, start_end.split("-"))
        payload = self.data[start:end + 1]
        if self.status == 200:
            return FakeResponse(200, {"Content-Length": str(len(self.data))}, self.data)
        return FakeResponse(206, {
            "Content-Range": f"bytes {start}-{end}/{len(self.data)}"
        }, payload)


def test_http_range_file_reads_seekable_blocks_and_tracks_bytes():
    payload = bytes(range(256)) * 1000
    session = FakeSession(payload)
    progress_updates = []
    budget = module.ByteBudget(
        1024 * 1024,
        on_progress=lambda used, maximum: progress_updates.append((used, maximum)),
    )
    reader = module.HTTPRangeFile(
        "https://example.invalid/archive.tar", budget,
        block_size=1024, cache_blocks=2, session=session,
    )
    reader.seek(900)
    assert reader.read(300) == payload[900:1200]
    reader.seek(-100, 2)
    assert reader.read(100) == payload[-100:]
    assert budget.used_bytes <= 4 * 1024
    assert progress_updates
    assert progress_updates[-1] == (budget.used_bytes, budget.max_bytes)
    assert all(
        previous[0] < current[0]
        for previous, current in zip(progress_updates, progress_updates[1:])
    )


def test_download_progress_reports_start_then_each_100mb(capsys):
    progress = module.DownloadProgress()
    progress(1, 1_000_000_000)
    assert "1 B" in capsys.readouterr().out

    progress(100_000_001, 1_000_000_000)
    assert "100.0 MB" in capsys.readouterr().out

    progress(200_000_000, 1_000_000_000)
    assert capsys.readouterr().out == ""

    progress(200_000_001, 1_000_000_000)
    assert "200.0 MB" in capsys.readouterr().out


def test_dataset_budget_enforces_three_gb_hard_cap():
    module.validate_dataset_budgets(0.25, 3.0)
    for target_gb, max_gb in ((0.25, 3.01), (3.1, 4.0), (0.5, float("inf"))):
        try:
            module.validate_dataset_budgets(target_gb, max_gb)
        except ValueError as exc:
            assert "3 GB" in str(exc)
        else:
            raise AssertionError("Expected the 3 GB dataset hard-cap guard")


def test_dataset_storage_bytes_counts_all_retained_dataset_files(tmp_path):
    import pytest

    output_root = tmp_path / "dataset"
    face = output_root / "faces" / "video-1" / "face.jpg"
    audio = output_root / "audio" / "sample.wav"
    face.parent.mkdir(parents=True)
    audio.parent.mkdir(parents=True)
    face.write_bytes(b"aligned-face")
    audio.write_bytes(b"source-audio")
    (output_root / "dataset_quality_report.json").write_bytes(b"metadata")

    expected_size = len(b"aligned-face") + len(b"source-audio") + len(b"metadata")
    assert module.dataset_storage_bytes(output_root) == expected_size
    module.ensure_dataset_storage_budget(output_root)
    original_cap = module.MAX_DATASET_BYTES
    try:
        module.MAX_DATASET_BYTES = expected_size - 1
        with pytest.raises(module.DownloadBudgetExceeded, match="3 GB hard cap"):
            module.ensure_dataset_storage_budget(output_root)
    finally:
        module.MAX_DATASET_BYTES = original_cap


def test_retain_selected_records_removes_only_unselected_artifacts(tmp_path):
    output_root = tmp_path / "dataset"
    selected_id = "video-1"
    stale_id = "video-2"
    selected_face = output_root / "faces" / selected_id / "face.jpg"
    stale_face = output_root / "faces" / stale_id / "face.jpg"
    selected_audio = output_root / "audio" / f"{selected_id}.wav"
    stale_audio = output_root / "audio" / f"{stale_id}.wav"
    selected_face.parent.mkdir(parents=True)
    stale_face.parent.mkdir(parents=True)
    selected_audio.parent.mkdir(parents=True)
    selected_face.write_bytes(b"selected")
    stale_face.write_bytes(b"stale")
    selected_audio.write_bytes(b"selected")
    stale_audio.write_bytes(b"stale")
    checkpoint = output_root / "processing_checkpoint.jsonl"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    completed = {
        selected_id: {"video_id": selected_id},
        stale_id: {"video_id": stale_id},
    }

    retained = module.retain_selected_records(
        output_root, completed, {selected_id}
    )

    assert retained == {selected_id: {"video_id": selected_id}}
    assert selected_face.is_file()
    assert selected_audio.is_file()
    assert not stale_face.parent.exists()
    assert not stale_audio.exists()
    assert checkpoint.read_text(encoding="utf-8").splitlines() == [
        '{"video_id": "video-1"}'
    ]


def test_http_range_file_refuses_full_download_fallback():
    session = FakeSession(b"whole-file", status=200)
    try:
        module.HTTPRangeFile(
            "https://example.invalid/archive.tar", module.ByteBudget(1024), session=session
        )
    except module.RangeNotSupported as exc:
        assert "Refusing to download the full TAR shard" in str(exc)
    else:
        raise AssertionError("Expected a range-support failure")


def test_tar_index_groups_only_complete_video_records():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:") as archive:
        for suffix, data in (
            (".frames.npy", b"\x00" * 12),
            (".height.txt", b"2"),
            (".width.txt", b"2"),
            (".num_frames.txt", b"1"),
            (".audio.wav", b"audio"),
        ):
            info = tarfile.TarInfo("DigiFakeAV_real_1_500/real_videos_1" + suffix)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        info = tarfile.TarInfo("DigiFakeAV_real_1_500/real_videos_2.frames.npy")
        info.size = 3
        archive.addfile(info, io.BytesIO(b"123"))
    buffer.seek(0)
    archive = tarfile.open(fileobj=buffer, mode="r:")
    grouped = {}
    for member in archive.getmembers():
        if not member.isfile():
            continue
        name = member.name
        for suffix, kind in module.SUFFIXES:
            if name.endswith(suffix):
                grouped.setdefault(name[:-len(suffix)], {})[kind] = member
                break
    complete = [x for x in grouped.values() if module.REQUIRED_MEMBER_KINDS.issubset(x)]
    assert len(complete) == 1
    assert complete[0]["frames"].size == 12
    assert complete[0]["audio"].size == len(b"audio")


def make_record(video_id, label, category, size, source_group=None):
    # One 5x6 RGB frame (90 bytes) plus 10 bytes of metadata gives a 100-byte estimate.
    frame_member = tarfile.TarInfo(video_id + ".frames.npy")
    frame_member.size = 90
    frame_member.offset_data = 0
    return module.VideoRecord(
        video_id=video_id, label=label, category=category,
        archive_path="unused.tar", prefix=video_id, members={"frames": frame_member},
        frame_member_size=90, height=5, width=6, frame_count=1,
        source_group=source_group or category.lower(),
    )


def test_selection_balances_real_and_fake_and_fake_subtypes_under_budget():
    groups = {
        "real": [make_record(f"r{i}", "real", "Real_with_audio", 100) for i in range(10)],
        "fake_fvra": [make_record(f"a{i}", "fake", "FVRA", 100, "fake_fvra") for i in range(5)],
        "fake_fvfa": [make_record(f"b{i}", "fake", "FVFA_with_audio", 100, "fake_fvfa_echomimic") for i in range(5)],
    }
    selected = module.select_balanced_records(groups, target_bytes=8 * 1024 * 1024, seed=7, sample_interval=0.5, max_samples=16)
    real = [x for x in selected if x.label == "real"]
    fake = [x for x in selected if x.label == "fake"]
    assert len(real) == len(fake) == 4
    assert sum(x.category == "FVRA" for x in fake) == 2
    assert sum(x.category == "FVFA_with_audio" for x in fake) == 2


def test_selection_refuses_budget_too_small_for_balanced_minimum():
    groups = {
        "real": [make_record("r", "real", "Real_with_audio", 100)],
        "fake_fvra": [make_record("a", "fake", "FVRA", 100)],
        "fake_fvfa": [make_record("b", "fake", "FVFA_with_audio", 100)],
    }
    try:
        module.select_balanced_records(groups, target_bytes=3 * 1024 * 1024, seed=1, sample_interval=0.5, max_samples=16)
    except ValueError as exc:
        assert "split-ready balanced set" in str(exc)
    else:
        raise AssertionError("Expected too-small-budget failure")


def test_selection_requires_enough_videos_for_three_way_split():
    groups = {
        "real": [make_record(f"r{i}", "real", "Real_with_audio", 10) for i in range(3)],
        "fake_fvra": [make_record(f"a{i}", "fake", "FVRA", 10) for i in range(2)],
        "fake_fvfa": [make_record(f"b{i}", "fake", "FVFA_with_audio", 10) for i in range(2)],
    }
    try:
        module.select_balanced_records(groups, target_bytes=1000, seed=1, sample_interval=0.5, max_samples=16)
    except ValueError as exc:
        assert "at least 4 real" in str(exc)
    else:
        raise AssertionError("Expected the split-readiness guard")


def make_small_tar_bytes():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:") as archive:
        files = {
            "sample.frames.npy": b"\x01" * 12,
            "sample.height.txt": b"2",
            "sample.width.txt": b"2",
            "sample.num_frames.txt": b"1",
            "sample.audio.wav": b"wav-audio",
        }
        for name, data in files.items():
            info = tarfile.TarInfo("root/" + name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_remote_tar_archive_indexes_and_extracts_only_member_bytes(tmp_path):
    payload = make_small_tar_bytes()
    session = FakeSession(payload)
    budget = module.ByteBudget(1024 * 1024)
    archive = module.RemoteTarArchive("Real_with_audio/test.tar", budget, source_group="real", session=session)
    try:
        assert len(archive.records) == 1
        record = archive.records[0]
        assert record.label == "real"
        assert archive.read_frame(record, 0) == b"\x01" * 12
        audio_path = archive.extract_audio(record, tmp_path / "sample.wav")
        assert audio_path is not None and audio_path.read_bytes() == b"wav-audio"
    finally:
        archive.close()


def test_remote_tar_index_respects_candidate_limit():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:") as archive_file:
        for index in range(3):
            prefix = f"root/clip_{index}"
            for suffix, data in (
                (".frames.npy", b"\x01" * 12),
                (".height.txt", b"2"),
                (".width.txt", b"2"),
                (".num_frames.txt", b"1"),
            ):
                info = tarfile.TarInfo(prefix + suffix)
                info.size = len(data)
                archive_file.addfile(info, io.BytesIO(data))
    payload = buffer.getvalue()
    archive = module.RemoteTarArchive(
        "Real_with_audio/test.tar", module.ByteBudget(1024 * 1024),
        source_group="real", max_candidates=1, session=FakeSession(payload),
    )
    try:
        assert len(archive.records) == 1
        assert archive.records[0].video_id.endswith("clip_0")
    finally:
        archive.close()


def test_process_record_samples_raw_rgb_and_writes_aligned_face(tmp_path, monkeypatch):
    import numpy as np
    import sys

    scripts_dir = str(SCRIPT.parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    class FakeArchive:
        def read_frame(self, record, frame_index):
            return frames[frame_index].tobytes()

    class FakeDetector:
        def setInputSize(self, size):
            self.size = size

        def detect(self, frame):
            detection = [
                30, 25, 65, 75,
                48, 48, 78, 48, 63, 62, 50, 82, 76, 82, 0.99,
            ]
            return 1, np.asarray([detection], dtype=np.float32)

    frames = np.full((2, 128, 128, 3), 120, dtype=np.uint8)
    archive = FakeArchive()
    frame_member = tarfile.TarInfo("fake/clip.frames.npy")
    frame_member.size = frames.nbytes
    record = module.VideoRecord(
        video_id="real_clip_1", label="real", category="Real_with_audio",
        archive_path="Real_with_audio/test.tar", prefix="fake/clip",
        members={"frames": frame_member}, frame_member_size=frames.nbytes,
        height=128, width=128, frame_count=2, source_group="real",
    )
    output_root = tmp_path / "processed"
    rows, summary = module.process_record(
        record, archive, tmp_path, output_root, FakeDetector(), 1.0, 2,
    )
    assert summary["frames_sampled"] == 1
    assert summary["aligned_faces_saved"] == 1
    assert rows[0]["label"] == "0"
    assert (tmp_path / rows[0]["image_path"]).is_file()


def test_finalize_dataset_writes_video_disjoint_manifest_and_quality_report(tmp_path):
    import sys

    scripts_dir = str(SCRIPT.parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    output_root = tmp_path / "data" / "processed" / "digifakeav_spatial"
    rows = []
    summaries = []
    for index in range(4):
        video_id = f"real_{index}"
        image = output_root / "faces" / video_id / "face.jpg"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"jpeg")
        rows.append({
            "image_path": image.relative_to(tmp_path).as_posix(),
            "label": "0", "video_id": video_id,
            "source_category": "Real_with_audio", "source_group": "real",
        })
        summaries.append({
            "video_id": video_id, "label": "real",
            "source_category": "Real_with_audio", "source_group": "real",
            "source_archive": "real.tar", "aligned_faces_saved": 1,
            "frames_sampled": 1, "faces_detected": 1,
        })
    fake_groups = ["fake_fvra", "fake_fvfa_echomimic", "fake_fvfa_hallo", "fake_fvfa_sonic"]
    for index, group in enumerate(fake_groups):
        video_id = f"fake_{index}"
        image = output_root / "faces" / video_id / "face.jpg"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"jpeg")
        category = "FVRA" if group == "fake_fvra" else "FVFA_with_audio"
        rows.append({
            "image_path": image.relative_to(tmp_path).as_posix(),
            "label": "1", "video_id": video_id,
            "source_category": category, "source_group": group,
        })
        summaries.append({
            "video_id": video_id, "label": "fake",
            "source_category": category, "source_group": group,
            "source_archive": group + ".tar", "aligned_faces_saved": 1,
            "frames_sampled": 1, "faces_detected": 1,
        })

    report = module.finalize_dataset(
        rows, summaries, output_root, tmp_path,
        target_bytes=1000, transferred_bytes=1200, seed=42,
        sample_interval=0.5, max_samples=16,
    )
    assert report["real_videos"] == report["fake_videos"] == 4
    assert report["aligned_faces"] == 8
    assert report["fake_source_group_counts"]["fake_fvfa_sonic"] == 1
    import csv
    with (output_root / "spatial_manifest.csv").open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    assert len(manifest) == 8
    assert {row["split"] for row in manifest} == {"train", "val", "test"}
    assert all(row["source_group"] for row in manifest)


def test_selection_balances_across_multiple_fake_generator_groups():
    groups = {
        "real": [make_record(f"r{i}", "real", "Real_with_audio", 100) for i in range(20)],
        "fake_fvra": [make_record(f"a{i}", "fake", "FVRA", 100, "fake_fvra") for i in range(5)],
        "fake_fvfa_echomimic": [make_record(f"b{i}", "fake", "FVFA_with_audio", 100, "fake_fvfa_echomimic") for i in range(5)],
        "fake_fvfa_hallo": [make_record(f"c{i}", "fake", "FVFA_with_audio", 100, "fake_fvfa_hallo") for i in range(5)],
        "fake_fvfa_sonic": [make_record(f"d{i}", "fake", "FVFA_with_audio", 100, "fake_fvfa_sonic") for i in range(5)],
    }
    selected = module.select_balanced_records(groups, target_bytes=16 * 1024 * 1024, seed=5, sample_interval=0.5, max_samples=16)
    real = [record for record in selected if record.label == "real"]
    fake = [record for record in selected if record.label == "fake"]
    assert len(real) == len(fake) == 8
    for group in groups:
        if group != "real":
            assert sum(record.source_group == group for record in fake) == 2
