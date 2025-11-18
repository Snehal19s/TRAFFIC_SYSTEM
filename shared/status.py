# shared/status.py
import numpy as np
from collections import defaultdict, deque

class MovementStatus:
    def __init__(self, history_len=30, dist_thresh=15):
        self.history_len = history_len
        self.dist_thresh = dist_thresh
        self.history = defaultdict(lambda: deque(maxlen=self.history_len))

    def update_track(self, track):
        l,t,r,b = track.to_ltrb()
        cx = int((l + r) / 2)
        cy = int((t + b) / 2)
        tid = track.track_id
        self.history[tid].append((cx,cy))
        return self.get_status(tid)

    def get_status(self, track_id):
        pts = list(self.history[track_id])
        if len(pts) < 2:
            return "UNKNOWN"
        start = np.array(pts[0])
        end = np.array(pts[-1])
        disp = np.linalg.norm(end - start)
        return "PARKED" if disp <= self.dist_thresh else "MOVING"
