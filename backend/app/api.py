import logging
import mimetypes
import sqlite3
import shutil
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse

from app import database
from app.core.config import (
    ANALYSIS_ROOT,
    MAX_UPLOAD_BYTES,
    SUPPORTED_EXTENSIONS,
)
from app.schemas import AnalysisDetail, AnalysisSummary
from app.services.jobs import enqueue


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")
UPLOAD_CHUNK_BYTES = 1024 * 1024


@router.get("/health")
async def health():
    from app.services.inference import model_readiness

    return {"status": "ok", "model_readiness": model_readiness()}


@router.post(
    "/analyses",
    response_model=AnalysisSummary,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_analysis(file: UploadFile = File(...)):
    original_name = Path(file.filename or "").name
    extension = Path(original_name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        await file.close()
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format. Use: {', '.join(sorted(SUPPORTED_EXTENSIONS))}.",
        )

    analysis_id = uuid4()
    analysis_dir = ANALYSIS_ROOT / str(analysis_id)
    analysis_dir.mkdir(parents=True, exist_ok=False)
    destination = analysis_dir / f"source{extension}"
    total_bytes = 0
    try:
        with destination.open("wb") as target:
            while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Video exceeds the {MAX_UPLOAD_BYTES // 1_000_000} MB upload limit.",
                    )
                target.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        record = database.create_analysis(analysis_id, original_name, destination)
    except HTTPException:
        shutil.rmtree(analysis_dir, ignore_errors=True)
        raise
    except OSError as exc:
        shutil.rmtree(analysis_dir, ignore_errors=True)
        logger.exception("Could not save uploaded video.")
        raise HTTPException(status_code=500, detail="Could not store the uploaded video.") from exc
    except sqlite3.Error as exc:
        shutil.rmtree(analysis_dir, ignore_errors=True)
        logger.exception("Could not record uploaded video.")
        raise HTTPException(status_code=500, detail="Could not record the uploaded video.") from exc
    finally:
        await file.close()
    enqueue(analysis_id)
    return record


@router.get("/analyses", response_model=list[AnalysisSummary])
async def list_analyses(limit: int = 50):
    if limit < 1 or limit > 100:
        raise HTTPException(status_code=400, detail="Limit must be between 1 and 100.")
    return database.list_analyses(limit)


@router.get("/analyses/{analysis_id}", response_model=AnalysisDetail)
async def get_analysis(analysis_id: str):
    record = _get_record(analysis_id)
    return record


@router.get("/analyses/{analysis_id}/report")
async def get_report(analysis_id: str):
    record = _get_record(analysis_id)
    if record["status"] != "completed":
        raise HTTPException(status_code=409, detail="The analysis report is not ready yet.")
    return record["report"]


@router.get("/analyses/{analysis_id}/video")
async def get_video(analysis_id: str):
    record = _get_record(analysis_id)
    video_path = Path(record["file_path"])
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Stored video was not found.")
    return FileResponse(
        video_path,
        media_type=mimetypes.guess_type(record["original_name"])[0] or "application/octet-stream",
        filename=record["original_name"],
        content_disposition_type="inline",
    )


@router.delete("/analyses/{analysis_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_analysis(analysis_id: str):
    record = _get_record(analysis_id)
    if record["status"] in {"queued", "processing"}:
        raise HTTPException(status_code=409, detail="Wait for this analysis to finish before deleting it.")
    analysis_dir = Path(record["file_path"]).parent
    try:
        if analysis_dir.exists():
            shutil.rmtree(analysis_dir)
    except OSError as exc:
        logger.exception("Stored media cleanup failed for analysis %s.", analysis_id)
        raise HTTPException(
            status_code=500,
            detail="Stored media could not be removed; the analysis record was kept.",
        ) from exc
    if not database.delete_analysis(analysis_id):
        raise HTTPException(status_code=404, detail="Analysis was not found.")
    return None


def _get_record(analysis_id: str) -> dict:
    try:
        normalized_id = str(UUID(analysis_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Analysis was not found.") from exc
    record = database.get_analysis(normalized_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Analysis was not found.")
    return record
