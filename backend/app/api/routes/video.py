from fastapi import APIRouter, File, HTTPException, UploadFile, status
from app.schemas.video import VideoUploadResponse
from app.services.video_upload import save_uploaded_video

router = APIRouter(prefix="/api/videos", tags=["Videos"])

@router.post(
    "/upload",
    response_model=VideoUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_video(file: UploadFile = File(...)):
    try:
        video_id, stored_filename = await save_uploaded_video(file)

        return VideoUploadResponse(
            video_id=video_id,
            filename=file.filename,
            status="uploaded",
        )

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Video upload failed.",
        ) from exc
