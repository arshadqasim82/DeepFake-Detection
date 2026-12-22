from pathlib import Path

from app.core.config import MAX_DATASET_BYTES


class DatasetLimitError(ValueError):
    pass


def dataset_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if not path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {path}")
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
            if total > MAX_DATASET_BYTES:
                return total
    return total


def validate_dataset_size(path: Path) -> int:
    total = dataset_size_bytes(path)
    if total > MAX_DATASET_BYTES:
        raise DatasetLimitError(
            f"Dataset is {total:,} bytes; the hard cap is "
            f"{MAX_DATASET_BYTES:,} bytes (3 GB)."
        )
    return total
