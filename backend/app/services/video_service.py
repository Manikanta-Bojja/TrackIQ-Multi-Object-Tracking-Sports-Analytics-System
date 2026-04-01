from ai_engine.pipeline.pipeline import run_pipeline

def process_video(video_path: str):
    output_path = video_path.replace("input", "output")
    run_pipeline(video_path, output_path)
    return output_path