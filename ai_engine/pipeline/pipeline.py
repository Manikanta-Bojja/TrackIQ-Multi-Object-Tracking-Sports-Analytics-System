import cv2
import numpy as np
from collections import defaultdict
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from sklearn.cluster import KMeans

# -----------------------------
# INIT MODELS
# -----------------------------
model = YOLO("yolov8n.pt")
tracker = DeepSort(max_age=20)

# -----------------------------
# UTILS
# -----------------------------
def is_scene_change(prev_frame, curr_frame, threshold=30):
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(prev_gray, curr_gray)
    return np.mean(diff) > threshold


def get_dominant_color(image):
    if image.size == 0:
        return np.array([0, 0, 0])
    pixels = image.reshape(-1, 3)
    kmeans = KMeans(n_clusters=2, n_init=10)
    kmeans.fit(pixels)
    return kmeans.cluster_centers_[0]


def classify_team(color):
    # simple heuristic (can refine)
    if color[0] > color[2]:
        return "A"
    return "B"


# -----------------------------
# TRAJECTORY CLASS
# -----------------------------
class Trajectory:
    def __init__(self):
        self.paths = defaultdict(list)

    def update(self, track_id, point):
        self.paths[track_id].append(point)

    def draw(self, frame):
        for track_id, pts in self.paths.items():
            for i in range(1, len(pts)):
                cv2.line(frame, pts[i - 1], pts[i], (0, 0, 255), 2)


# -----------------------------
# MAIN PIPELINE
# -----------------------------
def run_pipeline(input_path, output_path):
    global tracker

    cap = cv2.VideoCapture(input_path)

    width = int(cap.get(3))
    height = int(cap.get(4))
    fps = int(cap.get(5))

    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    trajectory = Trajectory()
    prev_frame = None
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # -----------------------------
        # PERFORMANCE OPTIMIZATION
        # -----------------------------
        if frame_count % 2 != 0:
            continue

        frame = cv2.resize(frame, (width, height))

        # -----------------------------
        # SCENE CHANGE DETECTION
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

        for t in tracks:
            if not t.is_confirmed():
                continue

            x1, y1, x2, y2 = map(int, t.to_ltrb())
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
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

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
                0.6,
                color_box,
                2
            )

        # draw trajectories
        trajectory.draw(frame)

        out.write(frame)

    cap.release()
    out.release()

    print("Processing complete:", output_path)