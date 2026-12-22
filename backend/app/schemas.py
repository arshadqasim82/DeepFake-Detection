from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


AnalysisStatus = Literal["queued", "processing", "completed", "failed"]


class AnalysisSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    original_name: str
    status: AnalysisStatus
    progress: int
    created_at: str
    updated_at: str
    error: str | None = None


class AnalysisDetail(AnalysisSummary):
    report: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    status: str
    model_readiness: dict[str, bool]
