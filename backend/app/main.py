from fastapi import FastAPI

from app.api.routes.video import router as video_router

app = FastAPI(title="DeepTrace API")
app.include_router(video_router, prefix="/api")
