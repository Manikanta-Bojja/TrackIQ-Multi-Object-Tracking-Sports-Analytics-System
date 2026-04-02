import gradio as gr
from ai_engine.pipeline.pipeline import run_pipeline

def process_video(video):
    output_path = "data/output/output.mp4"
    run_pipeline(video, output_path)
    return output_path

demo = gr.Interface(
    fn=process_video,
    inputs=gr.Video(),
    outputs=gr.Video(),
    title="TrackIQ - Sports Player Tracking"
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)