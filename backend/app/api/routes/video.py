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
from app.services.video_frame_extraction import (
    FrameExtractionError,
    extract_video_frames,
    project_root as PROJECT_ROOT,
)

from app.services.face_detection import ( 
    FaceDetectionError,
    detect_faces_in_directory,
)
from app.services.face_bounding_boxes import (
    FaceBoundingBoxError,
    identify_face_bounding_boxes,
)
from app.services.face_landmarks import (
    FaceLandmarkError,
    extract_face_landmarks,
)
from app.services.face_alignment import (
    FaceAlignmentError,
    align_faces_from_manifest,
)
from app.services.face_crops import (
    FaceCropError,
    extract_face_crops,
)
from app.services.face_tracking import FaceTrackingError, track_faces
from app.services.face_timestamps import (
    FaceTimestampError,
    associate_face_timestamps,
)
from app.services.multiple_faces import (
    MultipleFacesError,
    process_multiple_faces,
)
from app.services.face_occlusion import (
    FaceOcclusionError,
    process_face_occlusion,
)
from app.services.face_tracking_report import (
    FaceTrackingReportError,
    build_face_tracking_report,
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
            face_detection_data = await run_in_threadpool(
                detect_faces_in_directory,
                frames_directory,
                video_id,
            )

        except FaceDetectionError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )
        try:
            bounding_box_data = await run_in_threadpool(
                identify_face_bounding_boxes,
                face_detection_manifest=(
                    PROJECT_ROOT
                    / face_detection_data["face_detection_manifest_file"]
                ),
                frames_directory=frames_directory,
                video_id=video_id,
            )
        except FaceBoundingBoxError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

        try:
            face_crop_data = await run_in_threadpool(
                extract_face_crops,
                face_bounding_boxes_manifest=(
                    PROJECT_ROOT
                    / bounding_box_data["face_bounding_boxes_file"]
                ),
                frames_directory=frames_directory,
                video_id=video_id,
            )
        except FaceCropError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

        try:
            landmark_data = await run_in_threadpool(
                extract_face_landmarks,
                face_detection_manifest=(
                    PROJECT_ROOT
                    / face_detection_data["face_detection_manifest_file"]
                ),
                frames_directory=frames_directory,
                video_id=video_id,
            )
        except FaceLandmarkError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

        try:
            alignment_data = await run_in_threadpool(
                align_faces_from_manifest,
                face_landmarks_manifest=(
                    PROJECT_ROOT / landmark_data["face_landmarks_file"]
                ),
                frames_directory=frames_directory,
                video_id=video_id,
            )
        except FaceAlignmentError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

        try:
            tracking_data = await run_in_threadpool(
                track_faces,
                PROJECT_ROOT / bounding_box_data["face_bounding_boxes_file"],
                video_id,
            )
        except FaceTrackingError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

        try:
            face_timestamps_data = await run_in_threadpool(
                associate_face_timestamps,
                PROJECT_ROOT / tracking_data["face_tracking_file"],
                frames_directory / "timestamps.json",
                video_id,
            )
        except FaceTimestampError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

        try:
            multiple_faces_data = await run_in_threadpool(
                process_multiple_faces,
                PROJECT_ROOT / face_timestamps_data["face_timestamps_file"],
                video_id,
            )
        except MultipleFacesError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

        try:
            face_occlusion_data = await run_in_threadpool(
                process_face_occlusion,
                PROJECT_ROOT / multiple_faces_data["multiple_faces_file"],
                PROJECT_ROOT / landmark_data["face_landmarks_file"],
                video_id,
            )
        except FaceOcclusionError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

        try:
            face_tracking_report_data = await run_in_threadpool(
                build_face_tracking_report,
                PROJECT_ROOT / tracking_data["face_tracking_file"],
                PROJECT_ROOT / face_occlusion_data["face_occlusion_file"],
                video_id,
            )
        except FaceTrackingReportError as exc:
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
                face_detection_data,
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
            **face_detection_data,
            **preprocessing_data,
            **bounding_box_data,
            **landmark_data,
            **alignment_data,
            **face_crop_data,
            **tracking_data,
            **face_timestamps_data,
            **multiple_faces_data,
            **face_occlusion_data,
            **face_tracking_report_data,
        )
    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Video upload failed.",
        ) from exc
