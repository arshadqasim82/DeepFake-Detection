import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import UUID

from app import database
from app.core.config import ANALYSIS_ROOT
from app.services.analysis import analyze_video


logger = logging.getLogger(__name__)
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-analysis")


def recover_jobs() -> None:
    for analysis_id in database.recover_interrupted_analyses():
        _executor.submit(_process, analysis_id)


def enqueue(analysis_id: UUID) -> None:
    _executor.submit(_process, str(analysis_id))


def _process(analysis_id: str) -> None:
    record = database.get_analysis(analysis_id)
    if record is None:
        logger.error("Analysis %s disappeared before processing started.", analysis_id)
        return
    database.update_analysis(analysis_id, status="processing", progress=1, error="")
    output_dir = ANALYSIS_ROOT / analysis_id

    def update_progress(value: int) -> None:
        database.update_analysis(analysis_id, progress=max(1, min(value, 99)))

    try:
        report = analyze_video(
            analysis_id,
            Path(record["file_path"]),
            output_dir,
            update_progress,
        )
    except Exception as exc:
        logger.exception("Analysis %s failed.", analysis_id)
        database.update_analysis(
            analysis_id,
            status="failed",
            progress=100,
            error=str(exc)[:1000] or exc.__class__.__name__,
        )
        return
    database.update_analysis(
        analysis_id,
        status="completed",
        progress=100,
        report=report,
        error="",
    )
