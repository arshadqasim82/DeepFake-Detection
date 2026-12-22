# DeepTrace

**A local, multimodal video authenticity review application built with PyTorch, FastAPI, and React.**

DeepTrace combines spatial, temporal, audio, audiovisual-sync, forensic, and learned fusion analysis to help users review suspicious video evidence. It is designed as a portfolio quality full stack system, not as a production authority on whether a video is genuine.

The application accepts a video, extracts frames and audio, analyzes aligned faces and available media signals, stores a reviewable report locally, and presents an experimental fake/real estimate together with moments for closer review.

## Table of Contents

- [Introduction](#1-introduction)
- [Demo](#2-demo--screenshots)
- [Technology Stack](#4-technology-stack)
- [System Overview](#3-system-overview)
- [Limitations & Evaluation](#5-limitations--evaluation)
- [Installation & Setup](#6-installation--setup)

## 1. Introduction

DeepTrace implements an end to end detection and review workflow:

- Upload MP4, MOV, MKV, AVI, WebM, or M4V media through a React interface.
- Process the video with FFprobe, FFmpeg, OpenCV, and YuNet face detection.
- Run independent PyTorch detection branches for face content, frame sequences, audio, and audio visual synchronisation.
- Combine modality scores and availability flags with a learned fusion network.
- Store the source video, extracted evidence, report, and processing state in local SQLite backed storage.
- Display an overall `Likely real` or `Likely fake` label, while clearly identifying it as an experimental model estimate rather than a verified conclusion.

The project also includes bounded dataset acquisition, feature preparation, video-disjoint training, out of fold fusion training, held out evaluation, and a resumable local inference service.

## 2. DeepTrace in Action

A look at the application from the workspace dashboard through to the video assessment and supporting model evidence.

![DeepTrace end-to-end demo](docs/deeptrace-demo.gif)

The short walkthrough shows the local video upload, analysis progress, completed assessment, and supporting model findings.

### Workspace dashboard

The main workspace provides the video upload flow, recent check navigation, and a quick overview of local analysis.

![DeepTrace workspace dashboard](docs/main-application.png)

### Video assessment

The review screen presents the overall experimental estimate, timestamped moments for closer inspection, and source video playback.

![DeepTrace video assessment](docs/detection-result.png)

### Model findings and media details

Individual model signals and technical video observations are available to help explain what contributed to the assessment.

![DeepTrace model findings and video details](docs/evidence.png)

## 3. Technology Stack

| Area             | Technologies                                                               |
| ---------------- | -------------------------------------------------------------------------- |
| Frontend         | React 18, TypeScript, Vite                                                 |
| Backend and API  | Python, FastAPI, Uvicorn, Pydantic                                         |
| Persistence      | SQLite with a local WAL database                                           |
| Machine learning | PyTorch, NumPy                                                             |
| Computer vision  | OpenCV, YuNet face detection                                               |
| Video and audio  | FFmpeg, FFprobe, 16 kHz mono PCM WAV extraction                            |
| Training         | PyTorch `DataLoader`, AdamW, cross-entropy loss, video-disjoint evaluation |
| Testing          | Pytest, FastAPI `TestClient`, HTTPX                                        |
| Development      | Windows PowerShell workflow, Python virtual environment, npm               |

## 4. System Overview

### Features

- Drag and drop or file picker video upload with an enforced 500 MB limit.
- Supported formats: MP4, MOV, MKV, AVI, WebM, and M4V.
- FFprobe metadata inspection and FFmpeg audio extraction.
- YuNet face detection with aligned 112 pixel face crops.
- Independent spatial, temporal, audio, and A/V-sync model branches.
- Conventional technical findings for low resolution and repeated sampled frames.
- Learned fusion of branch probabilities and modality availability flags.
- Timestamped, spatial score-based suspicious moment hints.
- Local source video playback, expandable evidence details, and JSON report download.
- Recent check history, queue status, report loading, and media deletion.
- SQLite persistence and recovery of interrupted analysis records.
- Automatic CPU or CUDA device selection for trained PyTorch models.

### Architecture

```mermaid
flowchart LR
    U[User] --> FE[React and Vite UI]
    FE -->|POST video| API[FastAPI API]
    API --> DB[(SQLite)]
    API --> Q[Single-worker analysis queue]
    Q --> P[FFprobe and FFmpeg]
    P --> V[Sampled frames]
    P --> A[16 kHz mono WAV]
    V --> Y[YuNet face detection]
    Y --> S[112 px aligned faces]
    S --> SP[Spatial CNN]
    S --> TP[Frame sequence plus bidirectional GRU]
    A --> AU[Log-mel CNN]
    A --> AVA[Audio envelope]
    S --> AVV[Mouth-motion features]
    AVA --> AV[2x128 MLP]
    AVV --> AV
    DB --> R[Stored report]
    SP --> F[Fusion MLP]
    TP --> F
    AU --> F
    AV --> F
    V --> FOR[Resolution and duplicate-frame findings]
    FOR --> R
    F --> R
    R --> FE
```

The API saves the upload in `storage/analyses/<analysis-id>/`, creates a queued SQLite record, and submits the job to a one thread executor. Processing is reported through queued, processing, completed, or failed states.

Video processing is limited to 300 seconds per upload and samples up to 24 frames at a default one second interval. The video is resized for processing when its longest dimension exceeds 960 pixels. YuNet produces up to five detections per frame, and the largest-face sequence is associated with the dominant `face_index == 0` detection.

If a modality is unavailable or a required checkpoint is missing, the report preserves that state and does not fabricate a score. The fusion network receives five probabilities, replacing unavailable branch scores with `0.0`, and five availability flags.

### Models

| Component           | Implementation                                                                                  | Input                                                                                    | Output and role                                             |
| ------------------- | ----------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| Spatial CNN         | `SpatialDetector`: 4 convolutional stages, adaptive pooling, dropout, and a 128-to-2 classifier | 224 x 224 RGB aligned face images                                                        | Mean face probability across detected face crops            |
| Temporal detector   | `FrameEncoder` plus a bidirectional GRU with 128 hidden units                                   | Up to 24 dominant-face frames; shorter sequences are padded by repeating the final frame | One sequence-level fake probability                         |
| Audio CNN           | 3-stage 2D convolutional network on log-mel features                                            | 1 x 128 x time log-mel tensor                                                            | Mean-segment or segment-derived fake probability            |
| A/V-sync MLP        | Flattened linear network with 256 inputs, 128 hidden units, GELU, dropout                       | `[2, 128]`: standardized audio envelope and mouth-motion features                        | Learned audio/visual relationship score                     |
| Fusion MLP          | Linear 10 -> 32 -> 16 -> 2 network                                                              | Five branch probabilities plus five availability flags                                   | Combined fake probability                                   |
| YuNet face detector | Conventional OpenCV `FaceDetectorYN` preprocessing model                                        | Video frames                                                                             | Aligned face crops and face detection confidence            |
| Forensic analysis   | Conventional metadata and duplicate-frame checks                                                | FFprobe metadata, brightness, and sampled-frame hashes                                   | Technical findings only; no independent fake classification |

The spatial, temporal, audio, A/V-sync, and fusion classes are PyTorch neural models. YuNet is used only for face localization and alignment. The forensic component is not a learned deepfake classifier.

## 5. Limitations & Evaluation

### Current limitations

- The development dataset is a compact, bounded DigiFakeAV subset: 176 source videos, balanced at 88 real and 88 fake. It is not a broad representation of real-world capture conditions or every manipulation method.
- The implemented branches and fusion network were trained on CPU in the development environment. This limits the number of epochs and the practical scale of training; the project does not claim high-confidence generalisation.
- The held-out test sets are small and include 17–18 videos per relevant branch. Metrics have substantial uncertainty and should not be presented as production performance estimates.
- Independent validation across devices, languages, lighting conditions, compression levels, social-media re-encoding, and unseen generators is limited.
- Spatial and temporal branches depend on usable face detections. Low resolution, profile views, occlusion, multiple faces, or no detected face can reduce or disable available evidence.
- Audio analysis depends on an extractable audio stream and meaningful speech or voice signal. Silent or heavily compressed audio may provide weak evidence.
- A/V-sync features combine a standardized audio envelope with approximate mouth motion; they are not direct lip-reading or a calibrated synchronization model.
- Scores are model outputs, not calibrated probabilities or confirmed authenticity labels.
- Fusion performance depends on modality availability and can differ sharply when audio or face evidence is missing.
- Model checkpoints are not committed to GitHub. A clone includes the model architecture code and YuNet weights, but the trained branch checkpoints must be obtained separately or reproduced locally.

### Verified evaluation

After a local training run, the repository stores held-out video-level metrics in `models/training_summary.json` and branch-specific `models/*.metrics.json` files. These generated files are ignored by Git along with trained checkpoints. The compact development result is:

| Branch   | Held-out videos | Accuracy |     F1 | ROC-AUC |
| -------- | --------------: | -------: | -----: | ------: |
| Spatial  |              18 |   0.4444 | 0.4444 |  0.5309 |
| Temporal |              18 |   0.6111 | 0.5882 |  0.4815 |
| Audio    |              17 |   0.7647 | 0.6667 |  0.8750 |
| A/V sync |              17 |   0.3529 | 0.2667 |  0.2222 |
| Fusion   |              18 |   0.5000 | 0.0000 |  0.4568 |

These values are retained as pilot evaluation evidence. They describe only the bounded development subset and do not establish real-world reliability.

The training workflow uses source-video-disjoint splits, checkpoint selection by validation loss, and one held-out test evaluation after checkpoint selection. Fusion training uses stratified three-fold out-of-fold predictions for the base-model training rows. The fusion test uses the canonical held-out video split.

## 6. Installation & Setup

### Prerequisites

- Git
- Python 3.14 or another installed Python version supported by the project dependencies
- Node.js and npm
- FFmpeg and FFprobe available on `PATH`
- Windows PowerShell commands below; the application can be adapted to other platforms

Verify FFmpeg availability:

```powershell
ffmpeg -version
ffprobe -version
```

On Windows, FFmpeg can be installed with:

```powershell
winget install Gyan.FFmpeg.Shared
```

### Clone the repository

```powershell
git clone https://github.com/arshadqasim82/DeepFake-Detection.git
cd "DeepFake-Detection"
```

### Backend setup

Create and activate a virtual environment:

```powershell
py -3.14 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install PyTorch. The CPU build is suitable for local inference and development:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r .\backend\requirements.txt
```

If a CUDA-enabled PyTorch build is already available, it will be detected at runtime. A CUDA build is optional.

### Frontend setup

```powershell
cd .\frontend
npm install
cd ..
```

### Checkpoint setup

The repository includes the YuNet face detector:

```text
models/face_detection_yunet_2023mar.onnx
```

The YuNet file is required for inference and is checked by a SHA-256 digest in `backend/app/services/media.py`.

The trained PyTorch checkpoints are not committed because `*.pt` and `*.pth` files are excluded by `.gitignore`. Place the following files in `models/` after training them or obtaining them through a private distribution process:

```text
models/spatial.pt
models/temporal.pt
models/audio.pt
models/av_sync.pt
models/fusion.pt
```

Checkpoint loading expects each `.pt` file to be a dictionary containing `state_dict`, loads with `weights_only=True`, and strict-loads it into the architecture from `backend/app/models.py`. The service starts without missing checkpoints, but it marks unavailable branches as unavailable and does not generate synthetic scores.

You can override storage and checkpoint locations with environment variables:

| Variable                        | Default             | Purpose                                                  |
| ------------------------------- | ------------------- | -------------------------------------------------------- |
| `DEEPFAKE_STORAGE`              | `<project>/storage` | SQLite database, uploaded videos, and extracted evidence |
| `DEEPFAKE_MODELS`               | `<project>/models`  | Checkpoints and YuNet model                              |
| `DEEPFAKE_DATASETS`             | `<project>/data`    | Dataset reference root                                   |
| `DEEPFAKE_MAX_UPLOAD_BYTES`     | `500000000`         | Maximum upload size                                      |
| `DEEPFAKE_MAX_VIDEO_SECONDS`    | `300`               | Maximum processed video duration                         |
| `DEEPFAKE_MAX_SAMPLED_FRAMES`   | `24`                | Maximum sampled frame count                              |
| `DEEPFAKE_FRAME_SAMPLE_SECONDS` | `1.0`               | Default frame sampling interval                          |

No API key or secret is required for the local application.

### Start the application

Start the backend from the `backend` directory:

```powershell
.\.venv\Scripts\Activate.ps1
cd .\backend
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Keep the backend terminal running. In a second terminal, start the frontend:

```powershell
cd .\frontend
npm run dev
```

Open:

- Application: `http://127.0.0.1:5173`
- API health: `http://127.0.0.1:8000/api/health`
- API documentation: `http://127.0.0.1:8000/docs`

The API and UI bind to loopback for local use. Do not expose this unauthenticated development installation directly to an untrusted public network.

### Optional dataset and training workflow

The repository includes scripts for the bounded DigiFakeAV acquisition workflow:

```powershell
python .\scripts\acquire_digifakeav_spatial.py
python .\scripts\prepare_multimodal_features.py --branch temporal
python .\scripts\prepare_multimodal_features.py --branch audio
python .\scripts\prepare_multimodal_features.py --branch av_sync
python .\scripts\train_all_models.py --epochs 5
```

The scripts enforce source-video-disjoint splits and the 3 GB dataset limit. Dataset download and training remain optional because they require the relevant source data and sufficient local storage.

### API summary

| Method   | Route                       | Purpose                                    |
| -------- | --------------------------- | ------------------------------------------ |
| `GET`    | `/api/health`               | Service status and checkpoint readiness    |
| `POST`   | `/api/analyses`             | Upload and enqueue a video                 |
| `GET`    | `/api/analyses`             | List recent analysis records               |
| `GET`    | `/api/analyses/{id}`        | Retrieve status or completed report        |
| `GET`    | `/api/analyses/{id}/report` | Retrieve a completed JSON report           |
| `GET`    | `/api/analyses/{id}/video`  | Stream the locally stored source video     |
| `DELETE` | `/api/analyses/{id}`        | Delete a completed record and stored media |

## Responsible Use & Disclaimer

DeepTrace is an experimental video analysis tool intended for educational, research, and demonstration purposes.

- Its predictions are model generated estimates, not definitive proof of authenticity or manipulation.
- Results should be interpreted alongside the supporting visual, audio, temporal, and forensic evidence.
- Do not use DeepTrace as the sole basis for legal, professional, or other high impact decisions.
- Only analyse media you have the right or permission to process, and handle potentially sensitive video and audio responsibly.

**DeepTrace is designed to support human review, not replace human judgement.**
