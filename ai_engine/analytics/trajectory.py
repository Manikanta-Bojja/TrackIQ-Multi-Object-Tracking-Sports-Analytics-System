from collections import defaultdict
import cv2

class Trajectory:
    def __init__(self, max_length=30):
        self.paths = defaultdict(list)
        self.max_length = max_length  # limit trail size

    def update(self, track_id, x, y):
        self.paths[track_id].append((x, y))

        # keep only last N points
        if len(self.paths[track_id]) > self.max_length:
            self.paths[track_id].pop(0)

    def draw(self, frame):
        for track_id, points in self.paths.items():
            if len(points) < 2:
                continue

            for i in range(1, len(points)):
                cv2.line(frame, points[i-1], points[i], (0, 0, 255), 2)