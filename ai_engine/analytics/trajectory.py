from collections import defaultdict

class Trajectory:
    def __init__(self):
        self.paths = defaultdict(list)

    def update(self, track_id, x, y):
        self.paths[track_id].append((x, y))

    def draw(self, frame):
        for track_id, points in self.paths.items():
            for i in range(1, len(points)):
                cv2.line(frame, points[i-1], points[i], (0,0,255), 2)