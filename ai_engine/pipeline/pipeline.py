import cv2
import numpy as np
from collections import defaultdict
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# -----------------------------
# INIT MODEL
# -----------------------------
model = YOLO("yolov8n.pt")


# -----------------------------
# UTILS
# -----------------------------
def is_scene_change(prev_frame, curr_frame, threshold=30):
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(prev_gray, curr_gray)
    return np.mean(diff) > threshold


def get_dominant_color(image):
    if image is None or image.size == 0:
        return np.array([0, 0, 0])

    # 🔥 FAST VERSION (no KMeans)
    avg_color = np.mean(image.reshape(-1, 3), axis=0)
    return avg_color


def classify_team(color):
    return "A" if color[0] > color[2] else "B"


# -----------------------------
# TRAJECTORY
# -----------------------------
class Trajectory:
    def __init__(self, max_len=30):
        self.paths = defaultdict(list)
        self.max_len = max_len

    def update(self, track_id, point):
        self.paths[track_id].append(point)

        if len(self.paths[track_id]) > self.max_len:
            self.paths[track_id].pop(0)

    def draw(self, frame):
        for pts in self.paths.values():
            for i in range(1, len(pts)):
                cv2.line(frame, pts[i - 1], pts[i], (0, 0, 255), 2)


# -----------------------------
# MAIN PIPELINE
# -----------------------------
def run_pipeline(input_path, output_path):
    cap = cv2.VideoCapture(input_path)

    width = 640
    height = 360
    fps = int(cap.get(5)) or 25

    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    tracker = DeepSort(max_age=20)
    trajectory = Trajectory()

    prev_frame = None
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

       
        if frame_count % 3 != 0:
            continue

        frame = cv2.resize(frame, (width, height))

        # -----------------------------
        # SCENE CHANGE
        # -----------------------------
        if prev_frame is not None and is_scene_change(prev_frame, frame):
            tracker = DeepSort(max_age=20)
            trajectory = Trajectory()

        prev_frame = frame.copy()

        # -----------------------------
        # DETECTION
        # -----------------------------
        results = model(frame)[0]
        detections = []

        for r in results.boxes.data:
            x1, y1, x2, y2, conf, cls = r
            if int(cls) == 0 and conf > 0.4:
                detections.append(
                    ([x1, y1, x2 - x1, y2 - y1], conf, "person")
                )

        # -----------------------------
        # TRACKING
        # -----------------------------
        tracks = tracker.update_tracks(detections, frame=frame)

        h, w, _ = frame.shape

        for t in tracks:
            if not t.is_confirmed():
                continue

            x1, y1, x2, y2 = map(int, t.to_ltrb())

          
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            track_id = t.track_id

            # -----------------------------
            # TEAM CLASSIFICATION
            # -----------------------------
            crop = frame[y1:y2, x1:x2]
            color = get_dominant_color(crop)
            team = classify_team(color)

            # -----------------------------
            # TRAJECTORY
            # -----------------------------
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            trajectory.update(track_id, (cx, cy))

            # -----------------------------
            # DRAW
            # -----------------------------
            color_box = (255, 0, 0) if team == "A" else (0, 255, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color_box, 2)
            cv2.putText(
                frame,
                f"{team}-ID {track_id}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color_box,
                2
            )

        trajectory.draw(frame)
        out.write(frame)

    cap.release()
    out.release()

    return output_path