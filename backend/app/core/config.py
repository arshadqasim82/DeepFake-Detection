import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
STORAGE_ROOT = Path(os.getenv("DEEPFAKE_STORAGE", PROJECT_ROOT / "storage")).resolve()
ANALYSIS_ROOT = STORAGE_ROOT / "analyses"
MODEL_ROOT = Path(os.getenv("DEEPFAKE_MODELS", PROJECT_ROOT / "models")).resolve()
FACE_DETECTOR_PATH = MODEL_ROOT / "face_detection_yunet_2023mar.onnx"
DATASET_ROOT = Path(os.getenv("DEEPFAKE_DATASETS", PROJECT_ROOT / "data")).resolve()
DATABASE_PATH = STORAGE_ROOT / "deepfake_detection.sqlite3"

MAX_UPLOAD_BYTES = int(os.getenv("DEEPFAKE_MAX_UPLOAD_BYTES", str(500_000_000)))
MAX_DATASET_BYTES = 3_000_000_000
MAX_VIDEO_SECONDS = int(os.getenv("DEEPFAKE_MAX_VIDEO_SECONDS", "300"))
MAX_SAMPLED_FRAMES = int(os.getenv("DEEPFAKE_MAX_SAMPLED_FRAMES", "24"))
FRAME_SAMPLE_SECONDS = float(os.getenv("DEEPFAKE_FRAME_SAMPLE_SECONDS", "1.0"))
SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
