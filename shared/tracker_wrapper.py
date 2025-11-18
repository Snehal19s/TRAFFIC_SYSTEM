# shared/tracker_wrapper.py
from wrong_way_detection.tracker import DeepSortTracker

class TrackerWrapper:
    def __init__(self):
        self.tracker = DeepSortTracker()

    def update(self, frame, detections):
        """
        detections: list of (x1,y1,x2,y2,score,class_id)
        Returns: list of track objects from DeepSortTracker.update(frame, formatted_detections)
        """
        formatted = []
        for (x1,y1,x2,y2,score,cls) in detections:
            formatted.append(((x1,y1,x2,y2), score, cls))
        tracks = self.tracker.update(frame, formatted)
        return tracks
