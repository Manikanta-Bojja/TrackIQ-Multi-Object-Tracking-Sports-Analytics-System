from fastapi import APIRouter, UploadFile, File
import shutil
import os
from backend.app.services.video_service import process_video

router = APIRouter()

UPLOAD_DIR = "data/input"

@router.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {"filename": file.filename, "path": file_path}


@router.post("/process")
async def process(filename: str):
    input_path = f"data/input/{filename}"
    output_path = process_video(input_path)

    return {"output_video": output_path}