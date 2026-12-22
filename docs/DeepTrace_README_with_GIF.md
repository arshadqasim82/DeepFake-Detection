# DeepTrace — Video Authenticity Review

A locally run full-stack video analysis application built with React, FastAPI, and PyTorch. DeepTrace brings together visual, temporal, audio, audiovisual-sync, and forensic signals to help people review suspicious videos. Its output is an experimental assessment for human review, not a definitive authenticity verdict.

## DeepTrace in Action

A look at the application from the workspace dashboard through to the video assessment and supporting model evidence.

![DeepTrace end-to-end demo](docs/images/deeptrace-demo.gif)

The short walkthrough shows the local video upload, analysis progress, completed assessment, and supporting model findings.

### Workspace dashboard

The main workspace provides the video upload flow, recent-check navigation, and a quick overview of local analysis.

![DeepTrace workspace dashboard](docs/images/main-application.webp)

### Video assessment

The review screen presents the overall experimental estimate, timestamped moments for closer inspection, and source-video playback.

![DeepTrace video assessment](docs/images/detection-result.webp)

### Model findings and media details

Individual model signals and technical video observations are available to help explain what contributed to the assessment.

![DeepTrace model findings and video details](docs/images/model-findings.webp)

## What is implemented

- **Video workflow:** local upload, format checks, persistent SQLite analysis
  jobs, progress updates, processing history and media/report deletion.
- **Media preprocessing:** FFprobe metadata, sampled frames, audio extraction,
  OpenCV face crops, and timestamped per-face outputs.
- **Trainable PyTorch branches:** spatial face classification, temporal frame
  sequences, audio log-mel segments, audiovisual synchronization features,
  and evidence fusion.
- **Evidence reporting:** per-branch readiness/scores, technical media
  observations, suspicious frame timestamps when a spatial model is available,
  limitations and downloadable JSON reports.
- **Small-data workflow:** one DigiFakeAV spatial subset can be reused for
  development; dataset acquisition and training enforce a strict **3 GB
  (3,000,000,000 bytes) dataset ceiling**. The acquisition script defaults to
  250 MB of sampled-frame ranges and a 500 MB transfer ceiling.
- **Privacy controls:** analysis is stored locally, uploaded files are limited
  to 500 MB, and a user can delete an analysis and its media from the UI.

The included YuNet model is used only to locate and align faces for
preprocessing. It is not a deepfake detector. Model scores are not calibrated
probabilities and are not proof of authenticity. A compact portfolio dataset
is not sufficient to make reliable real-world or cross-dataset claims.
The bundled face detector is the YuNet model from the
[OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet);
its SHA-256 is checked before use.

## Requirements

- Windows 10/11, PowerShell, Python 3.11 or newer, and Node.js 20 or newer.
- FFmpeg and FFprobe available on `PATH` for video validation and audio
  extraction. For example, install FFmpeg with `winget install
Gyan.FFmpeg.Shared`.
- Python virtual environment (`.venv`), FastAPI, OpenCV, and PyTorch.
- A free Google Colab GPU is optional for training; local API inference runs
  on CPU when CUDA is unavailable.

## Install

Run these commands from the `DeepFake Detection` project folder:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# CPU-only PyTorch keeps local development from pulling a CUDA runtime.
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r .\backend\requirements.txt

Set-Location .\frontend
npm install
Set-Location ..
```

If you use another installed Python version, replace `py -3.14` with its
launcher selector (for example `py -3.12`). For Colab, use its existing
CUDA-enabled PyTorch build instead of the CPU-only install command.

## Run the application

Open two PowerShell terminals in this project folder.

**Terminal 1 — backend API and analysis worker:**

```powershell
.\.venv\Scripts\Activate.ps1
Set-Location .\backend
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

**Terminal 2 — web application:**

```powershell
Set-Location .\frontend
npm run dev
```

Open `http://127.0.0.1:5173`. FastAPI's interactive API reference is at
`http://127.0.0.1:8000/docs`. The API binds to loopback by default; do not
expose this unauthenticated portfolio installation to a public network.

## Dataset and model training

### Prepare a compact audiovisual dataset

Install the base Python dependencies first, then run the selective DigiFakeAV
acquisition from the project root:

```powershell
.\.venv\Scripts\Activate.ps1
python .\scripts\acquire_digifakeav_spatial.py `
  --target-gb 1.5 `
  --max-gb 3 `
  --max-candidates-per-shard 100
```

The script uses HTTP byte ranges and refuses to fall back to full TAR downloads.
Its defaults target about 250 MB of sampled-frame ranges, with a 500 MB cap on
transferred bytes. Increase `--target-gb` and `--max-candidates-per-shard` to
select more videos; `--max-gb` cannot exceed 3 GB. Available `.audio.wav`
members are retained alongside aligned faces, and all retained dataset files
share the 3 GB storage ceiling. Audio availability depends on the selected source
shards. The script reuses the included YuNet face-alignment weights. Keep the
upstream dataset attribution and review the dataset terms before redistribution.
The source dataset is
[DigiFakeAV on Hugging Face](https://huggingface.co/datasets/cambrain/DigiFakeAV);
the acquisition script pins a source revision for reproducibility.

The output includes aligned faces, a video-disjoint `spatial_manifest.csv`, and
a video-disjoint `spatial_manifest.csv`, available source WAVs, and a quality
report under `data/processed/digifakeav_spatial/`. The public
`few_examples/` bundle is only a preprocessing smoke test; it is not suitable
for a defensible train/validation/test evaluation.

### Prepare multimodal features and train every branch

Generate video-level temporal, audio, and sync features from the same spatial
manifest. Temporal sequences use aligned face crops; audio features are made
only for videos with an available source WAV. The split remains source-video
disjoint.

```powershell
python .\scripts\prepare_multimodal_features.py --branch temporal
python .\scripts\prepare_multimodal_features.py --branch audio
python .\scripts\prepare_multimodal_features.py --branch av_sync
python .\scripts\train_all_models.py --epochs 5 --oof-folds 3
```

The all-branch trainer fits spatial, temporal, audio, and sync checkpoints,
then builds fusion training rows from video-level out-of-fold predictions so
base models do not score training videos they saw. Validation selects each
checkpoint; the held-out test split is evaluated once. Metrics are aggregated
by source video (with face-level diagnostics for spatial data) and saved in
`models/<branch>.metrics.json`; `models/training_summary.json` records the full
run. Epoch checkpoints are resumable with the single-branch trainer if a run is
interrupted.

Aggregate benchmark metrics are kept separate from individual video reports;
the reports show the model outputs for that upload and their limitations. The
saved training metrics are real pilot results, but this compact subset is too
small to support broad accuracy or real-world reliability claims.

The five checkpoints are `models/spatial.pt`, `temporal.pt`, `audio.pt`,
`av_sync.pt`, and `fusion.pt`. The application loads available checkpoints
automatically. Restart the backend after adding or replacing model files.

For manual training, `scripts/train_model.py` supports each branch. Non-spatial
manifests require `feature_path,label,video_id,split`; each feature path is a
numeric `.npy` tensor with these shapes:

| Branch   | Feature tensor                                                    |
| -------- | ----------------------------------------------------------------- |
| temporal | `[frames, 3, 224, 224]` RGB sequence                              |
| audio    | `[1, 128, time]` log-mel spectrogram                              |
| av_sync  | `[2, 128]` audio-envelope and mouth-motion features               |
| fusion   | `[10]` — five scores followed by five modality-availability flags |

The separate `scripts/prepare_feature_dataset.py` command remains available for
custom source-video manifests with `video_path,label,video_id,split`:

```powershell
python .\scripts\prepare_feature_dataset.py --branch temporal --manifest .\data\raw\source_videos.csv
python .\scripts\train_model.py --branch temporal --manifest .\data\processed\temporal_features\manifest.csv --epochs 5
```

Each generated feature set is checked against the 3 GB limit. It samples video
frames and extracts audio locally; source videos are not copied into the
feature dataset.

For custom fusion training, use out-of-fold predictions for training rows and a
single row per source video with probability/availability columns for each
modality:

```powershell
python .\scripts\prepare_fusion_dataset.py --scores-csv .\data\raw\out_of_fold_scores.csv
python .\scripts\train_model.py --branch fusion --manifest .\data\processed\fusion_features\manifest.csv
```

Train/validation/test examples must use source-video-disjoint splits. Keep each
dataset directory at or below 3 GB; the acquisition, feature-preparation and
training paths enforce this cap.

The included architectures are compact trainable baselines, not pretrained or
research-grade weights.

## API overview

| Method   | Route                       | Purpose                                      |
| -------- | --------------------------- | -------------------------------------------- |
| `GET`    | `/api/health`               | Service and checkpoint readiness             |
| `POST`   | `/api/analyses`             | Upload a video and enqueue analysis          |
| `GET`    | `/api/analyses`             | List recent analysis records                 |
| `GET`    | `/api/analyses/{id}`        | Job status and available report              |
| `GET`    | `/api/analyses/{id}/report` | Retrieve a completed JSON report             |
| `GET`    | `/api/analyses/{id}/video`  | Stream the source video for timestamp review |
| `DELETE` | `/api/analyses/{id}`        | Delete the record and local media            |

Upload returns `202 Accepted`; poll the analysis resource until the job is
completed or failed.

## Tests

From the project root with the virtual environment active:

```powershell
Set-Location .\backend
python -m pytest -q
Set-Location ..\frontend
npm run build
```

## Current limitations

- Model scores only become available after training the corresponding model.
- The compact spatial subset is for demonstrating a reproducible workflow, not
  establishing reliable accuracy or generalization.
- Face association uses sampled largest-face crops rather than robust identity
  tracking; multi-person clips can confuse the temporal branch.
- The audio/video-sync branch uses learned features, not a speech-recognition or
  phoneme-level lip-reading model.
- Metadata observations are not authenticity classifications. The fusion
  checkpoint must be trained on held-out, aligned modality examples.
- This is a local, single-user application without authentication, managed
  cloud storage, or a production job queue.
# DeepFake-Detection
