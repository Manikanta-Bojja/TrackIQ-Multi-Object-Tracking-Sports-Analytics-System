from fastapi import FastAPI
from backend.app.api.routes import router

app = FastAPI(title="TrackIQ API")

app.include_router(router)

@app.get("/")
def root():
    return {"message": "TrackIQ API Running"}