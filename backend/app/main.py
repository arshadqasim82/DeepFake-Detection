from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import database
from app.api import router
from app.core.config import ANALYSIS_ROOT, MODEL_ROOT, STORAGE_ROOT
from app.services.jobs import recover_jobs


@asynccontextmanager
async def lifespan(_: FastAPI):
    STORAGE_ROOT.mkdir(parents=True, exist_ok=True)
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    database.initialize()
    recover_jobs()
    yield


app = FastAPI(
    title="DeepFake Detection Platform",
    description="Local video ingestion, multimodal evidence analysis, trainable PyTorch detectors, and explainable reports.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/")
async def root():
    return {
        "name": "DeepFake Detection Platform",
        "api": "/docs",
        "application": "Open the Vite frontend at http://127.0.0.1:5173.",
    }
