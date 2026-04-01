from ultralytics import YOLO

model = YOLO("yolov8n.pt")

def detect(frame):
    results = model(frame)[0]
    detections = []

    for r in results.boxes.data:
        x1, y1, x2, y2, conf, cls = r
        if int(cls) == 0 and conf > 0.4:
            detections.append(([x1, y1, x2-x1, y2-y1], conf, "person"))

    return detections