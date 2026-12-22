import torch
from torch import nn


class FrameEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.features(frames)


class SpatialDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = FrameEncoder()
        self.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(128, 2))

    def forward(self, face_images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(face_images))


class TemporalDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = FrameEncoder()
        self.sequence = nn.GRU(128, 128, batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(256, 2))

    def forward(self, frame_sequences: torch.Tensor) -> torch.Tensor:
        batch, steps, channels, height, width = frame_sequences.shape
        encoded = self.encoder(frame_sequences.reshape(batch * steps, channels, height, width))
        sequence, _ = self.sequence(encoded.reshape(batch, steps, -1))
        return self.classifier(sequence[:, -1])


class AudioDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(96, 2),
        )

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        return self.network(log_mel)


class AVSyncDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 2),
        )

    def forward(self, modality_features: torch.Tensor) -> torch.Tensor:
        return self.classifier(modality_features)


class FusionDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(10, 32),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 2),
        )

    def forward(self, evidence: torch.Tensor) -> torch.Tensor:
        return self.classifier(evidence)


MODEL_TYPES: dict[str, type[nn.Module]] = {
    "spatial": SpatialDetector,
    "temporal": TemporalDetector,
    "audio": AudioDetector,
    "av_sync": AVSyncDetector,
    "fusion": FusionDetector,
}
