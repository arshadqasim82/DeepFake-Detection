# Face Detection Model — YuNet

## Purpose

Initial face detection for the facial analysis preprocessing component.

## Selected model

YuNet — face_detection_yunet_2023mar.onnx

## Source

https://huggingface.co/opencv/face_detection_yunet

Upstream project: OpenCV Zoo

## Licence

MIT

## Model integrity

SHA-256:
8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4

## Runtime

OpenCV FaceDetectorYN

## Initial configuration

- Score threshold: 0.8
- NMS threshold: 0.3
- Top K: 5000
- Processing: sequential CPU inference
- Input: extracted JPEG frames

## Output

- Face detections per frame
- Raw rectangle coordinates
- Detection confidence
- JSON detection manifest

## Limitations

- Small, blurred, profile or partially obscured faces may be missed.
- Detection confidence is not a deepfake probability.
- Detection count across frames is not a count of unique people.
- No persistent identity tracking is implemented in this task.
- Facial landmarks are not yet processed.

## Future work

Evaluate detection performance on representative project videos and
consider alternative detectors if the results are insufficient.
