from fastapi import APIRouter, File, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool
from app.schemas.video import VideoUploadResponse
from app.services import video_upload, video_frame_extraction

from app.services.video_validation import (
    VideoValidationError,
    validate_file_extension,
    validate_video_file,
    validate_video_integrity,
)

from app.services.video_metadata import (
    VideoMetadataError,
    extract_video_metadata,
)

from app.services.video_frame_extraction import (
    FrameExtractionError,
    extract_video_frames,
)

from app.services.audio_extraction import (
    AudioExtractionError,
    extract_audio_track,
)

from app.services.frame_sampling import (
    FrameSamplingError,
    sample_video_frames,
)

from app.services.preprocessing_output import (
    PreprocessingOutputError,
    create_preprocessing_manifest,
)


router = APIRouter(prefix="/api/videos", tags=["Videos"])


@router.post(
    "/upload",
    response_model=VideoUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_video(file: UploadFile = File(...)):

    try:
        validate_file_extension(file.filename)
    except VideoValidationError as exc:
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )

    try:
        video_id, stored_filename = await video_upload.save_uploaded_video(file)
        stored_path = video_upload.upload_dir / stored_filename
        try:
            await run_in_threadpool(validate_video_file, stored_path)
            await run_in_threadpool( validate_video_integrity,stored_path)
        except VideoValidationError as exc:
            stored_path.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            )

        try:
            metadata = await run_in_threadpool(
                extract_video_metadata,
                stored_path,
            )
        except VideoMetadataError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

        try:
            frame_data = await run_in_threadpool(
                extract_video_frames,
                stored_path,
                video_id,
            )
        except FrameExtractionError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

        audio_data = {
            "audio_extracted": False,
            "audio_file": None,
            "audio_sample_rate": None,
            "audio_channels": None,
            "audio_duration_seconds": None,
            "audio_size_bytes": None,
        }

        if metadata["audio_available"]:
            try:
                audio_data = await run_in_threadpool(
                    extract_audio_track,
                    stored_path,
                    video_id,
                )
            except AudioExtractionError as exc:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=str(exc),
                )

        frames_directory = (
            video_frame_extraction.frame_output_dir / str(video_id)
        )

        try:
            sampling_data = await run_in_threadpool(
                sample_video_frames,
                frames_directory,
                video_id,
            )
        except FrameSamplingError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )
        
        try:
            preprocessing_data = await run_in_threadpool(
                create_preprocessing_manifest,
                video_id,
                file.filename,
                stored_filename,
                metadata,
                frame_data,
                audio_data,
                sampling_data,
            )
        except PreprocessingOutputError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )
        return VideoUploadResponse(
            video_id=video_id,
            filename=file.filename,
            status="uploaded",
            **metadata,
            **frame_data,
            **audio_data,
            **sampling_data,
            **preprocessing_data,
        )
        try:
            preprocessing_data = await run_in_threadpool(
                create_preprocessing_manifest,
                video_id,
                file.filename,
                stored_filename,
                metadata,
                frame_data,
                audio_data,
                sampling_data,
            )
        except PreprocessingOutputError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Video upload failed.",
        ) from exc
