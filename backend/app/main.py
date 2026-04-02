from fastapi import FastAPI
from backend.app.api.routes import router
from ai_engine.pipeline.pipeline import run_pipeline

app = FastAPI(title="TrackIQ API")

app.include_router(router)

@app.get("/")
def root():
    return {"message": "TrackIQ API Running"}

if __name__ == "__main__":
    run_pipeline("data/clip.mp4", "data/output/output.mp4")