# shared/wrongway_logic.py
import numpy as np
import os
import cv2
from wrong_way_detection.utils import intersects

class WrongWayDetector:
    def __init__(self, p1, p2, flow_normal, tolerance=-0.3, save_dir="wrong-way-detection/violations"):
        self.p1 = p1
        self.p2 = p2
        self.flow_normal = np.array(flow_normal)
        self.tolerance = tolerance
        self.violators = set()
        self.save_dir = save_dir
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

    def check_track(self, track, track_history, frame, frame_id):
        tid = track.track_id
        vals = track_history.get(tid, [])
        if len(vals) < 2:
            return None
        pt1 = vals[-2]
        pt2 = vals[-1]
        if intersects(self.p1, self.p2, pt1, pt2) and tid not in self.violators:
            mv = np.array([pt2[0]-pt1[0], pt2[1]-pt1[1]])
            dot = np.dot(mv, self.flow_normal)
            if dot < self.tolerance:
                self.violators.add(tid)
                bbox = [int(i) for i in track.to_ltrb()]
                snap = frame.copy()
                cv2.rectangle(snap, (bbox[0],bbox[1]), (bbox[2],bbox[3]), (0,0,255), 2)
                fname = f"{self.save_dir}/violation_frame_{frame_id}_id_{tid}.jpg"
                cv2.putText(snap, f"VIOLATOR ID: {tid}", (bbox[0], bbox[1]-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
                cv2.imwrite(fname, snap)
                return tid, fname
        return None
