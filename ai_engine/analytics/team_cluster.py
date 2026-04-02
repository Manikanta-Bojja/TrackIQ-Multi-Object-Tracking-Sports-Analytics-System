import numpy as np
from sklearn.cluster import KMeans

def get_dominant_color(image):
    pixels = image.reshape(-1, 3)
    kmeans = KMeans(n_clusters=2, n_init=10)
    kmeans.fit(pixels)
    return kmeans.cluster_centers_[0]

def classify_team(color):
    # Simple rule-based (can improve later)
    if color[0] > color[2]:  # more blue
        return "Team A"
    return "Team B"