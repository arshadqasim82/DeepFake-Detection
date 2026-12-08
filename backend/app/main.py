from fastapi import FastAPI
from app.api.routes.video import router as video_router

app = FastAPI(
    title="Deepfake Detection System",
    description="Video deepfake detection API",
    version="1.0.0",
)

app.include_router(video_router)

@app.get("/")
async def root():
    return {"message": "Deepfake Detection API is running"}
