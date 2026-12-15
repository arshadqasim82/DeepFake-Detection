
import hashlib
import json
import shutil
from pathlib import Path
from uuid import UUID
import cv2

project_root = Path(__file__).resolve().parents[3]

face_model_path = (
    project_root / "models" / "face_detection_yunet_2023mar.onnx"
)

face_detection_output_dir = (
    project_root / "storage" / "face_detections"
)

model_sha256 = (
    "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
)

SCORE_THRESHOLD = 0.8
NMS_THRESHOLD = 0.3
TOP_K = 5000


class FaceDetectionError(Exception):
    """Raised when face detection cannot be completed."""


def load_face_detector():
    if not face_model_path.is_file():
        raise FaceDetectionError(
            "YuNet model file was not found. Download "
            "face_detection_yunet_2023mar.onnx into the project models directory."
        )

    if not hasattr(cv2, "FaceDetectorYN"):
        raise FaceDetectionError(
            "The installed OpenCV version does not provide FaceDetectorYN. "
            "Upgrade the existing opencv-python installation."
        )
    digest = hashlib.sha256()
    with face_model_path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)

    if digest.hexdigest() != model_sha256:
        raise FaceDetectionError(
            "The YuNet model checksum is invalid. "
            "Download the official model again."
        )

    try:
        detector = cv2.FaceDetectorYN.create(
            str(face_model_path),
            "",
            (320, 320),
            SCORE_THRESHOLD,
            NMS_THRESHOLD,
            TOP_K,
        )

        if detector is None:
            raise FaceDetectionError(
                "OpenCV could not initialize the YuNet detector."
            )

        return detector

    except FaceDetectionError:
        raise

    except cv2.error as exc:
        raise FaceDetectionError(
            "OpenCV failed to load the YuNet face-detection model."
        ) from exc


def get_output_path(path: Path) -> str:
    try:
        return path.relative_to(project_root).as_posix()
    except ValueError:
        return path.as_posix()


def detect_faces_in_directory(
    frames_directory: Path,
    video_id: UUID,
) -> dict:
    if not frames_directory.is_dir():
        raise FaceDetectionError(
            "The extracted frames directory could not be found."
        )

    frame_paths = sorted(frames_directory.glob("frame_*.jpg"))

    if not frame_paths:
        raise FaceDetectionError(
            "No extracted frames were available for face detection."
        )

    detector = load_face_detector()

    output_dir = face_detection_output_dir / str(video_id)

    if output_dir.exists():
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "face_detections.json"

    frames_analyzed = 0
    total_faces = 0

    try:
        with manifest_path.open("w", encoding="utf-8") as manifest_file:

            manifest_file.write(
                "{"
                f'"video_id": {json.dumps(str(video_id))},'
                '"model": "YuNet",'
                f'"score_threshold": {SCORE_THRESHOLD},'
                f'"nms_threshold": {NMS_THRESHOLD},'
                '"frames": ['
            )

            for frame_path in frame_paths:

                image = cv2.imread(str(frame_path))

                if image is None:
                    raise FaceDetectionError(
                        f"Could not read extracted frame: {frame_path.name}"
                    )

                height, width = image.shape[:2]

                detector.setInputSize((width, height))

                _, faces = detector.detect(image)

                frame_detections = []

                if faces is not None:
                    for detection in faces:
                        landmark_names = [
                            "right_eye",
                            "left_eye",
                            "nose_tip",
                            "right_mouth_corner",
                            "left_mouth_corner",
                        ]
                        landmark_values = detection[4:14]
                        landmarks = {
                            name: [
                                round(float(landmark_values[index * 2]), 3),
                                round(float(landmark_values[index * 2 + 1]), 3),
                            ]
                            for index, name in enumerate(landmark_names)
                        }

                        frame_detections.append({
                            "bbox_xywh": [
                                round(float(detection[0]), 3),
                                round(float(detection[1]), 3),
                                round(float(detection[2]), 3),
                                round(float(detection[3]), 3),
                            ],
                            "confidence": round(float(detection[14]), 6),
                            "landmarks": landmarks,
                        })

                frame_record = {
                    "frame_filename": frame_path.name,
                    "face_count": len(frame_detections),
                    "detections": frame_detections,
                }

                if frames_analyzed > 0:
                    manifest_file.write(",")

                json.dump(frame_record, manifest_file)

                frames_analyzed += 1
                total_faces += len(frame_detections)

                del image

            manifest_file.write(
                f'],"frames_analyzed": {frames_analyzed},'
                f'"total_faces": {total_faces}'
                "}"
            )

        return {
            "face_detection_manifest_file": get_output_path(manifest_path),
            "face_detection_frames_analyzed": frames_analyzed,
            "face_detection_total_faces": total_faces,
            "face_detection_status": "completed",
        }

    except FaceDetectionError:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise

    except Exception as exc:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise FaceDetectionError(
            "An unexpected error occurred during face detection."
        ) from exc
