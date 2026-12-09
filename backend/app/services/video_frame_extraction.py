
import shutil
from pathlib import Path
from uuid import UUID
import cv2


project_root = Path(__file__).resolve().parents[3]

frame_output_dir = project_root / "storage" / "extracted_frames"


class FrameExtractionError(Exception):
    """Raised when video frame extraction fails."""


def extract_video_frames(file_path: Path, video_id: UUID) -> dict:
    if not file_path.exists():
        raise FrameExtractionError("The source video could not be found.")
    output_dir = frame_output_dir / str(video_id)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(file_path))
    if not capture.isOpened():
        shutil.rmtree(output_dir, ignore_errors=True)
        raise FrameExtractionError("Unable to open the video.")

    frame_count = 0
    frame_width = None
    frame_height = None
    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            if frame is None or frame.size == 0:
                raise FrameExtractionError(
                    f"Failed to decode frame {frame_count}."
                )

            height, width = frame.shape[:2]

            if frame_width is None:
                frame_width = width
                frame_height = height

            frame_filename = f"frame_{frame_count:06d}.jpg"
            frame_path = output_dir / frame_filename

            saved = cv2.imwrite(str(frame_path), frame)

            if not saved:
                raise FrameExtractionError(
                    f"Failed to save frame {frame_count}."
                )

            frame_count += 1

    except FrameExtractionError:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise

    except Exception as exc:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise FrameExtractionError(
            "An unexpected error occurred during frame extraction."
        ) from exc

    finally:
        capture.release()

    if frame_count == 0:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise FrameExtractionError(
            "No video frames could be extracted."
        )

    return {
        "frame_count": frame_count,
        "frame_width": frame_width,
        "frame_height": frame_height,
        "frames_directory": output_dir.relative_to(
            project_root
        ).as_posix(),
    }
