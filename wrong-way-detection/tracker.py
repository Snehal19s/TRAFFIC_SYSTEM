from deep_sort_realtime.deepsort_tracker import DeepSort

# tracker.py (New and Improved)
class DeepSortTracker:
    def __init__(self):
        self.tracker = DeepSort(
            # --- KEY PARAMETERS TO TUNE ---
            
            # How long to keep a track alive without new detections (in frames).
            # If a car is occluded, it gives the tracker more time to find it again.
            # Let's increase this significantly.
            max_age=70,

            # How many consecutive detections are needed to start a new track.
            # This helps prevent creating new tracks from random false detections.
            n_init=3,

            # The distance threshold for appearance matching. Lower means stricter matching.
            # Let's make it slightly easier to match by increasing it a bit.
            # The default is 0.3. Let's try 0.5.
            max_cosine_distance=0.5,

            # --- STANDARD PARAMETERS ---
            nms_max_overlap=1.0,
            nn_budget=None,
            override_track_class=None,
            embedder="mobilenet",
            half=True,
            bgr=True,
            embedder_gpu=False,
            embedder_model_name=None,
            embedder_wts=None,
            polygon=False,
            today=None
        )

    # ... The 'update' method stays exactly the same ...

    def update(self, frame, detections):
        """
        Updates the tracker with new detections.

        Args:
            frame: The current video frame.
            detections: A list of detections from the YOLO model,
                        in the format [(bbox, score, class_name), ...].
                        bbox is [x1, y1, x2, y2].

        Returns:
            A list of track objects from deep-sort-realtime.
        """
        # deep-sort-realtime expects detections in format:
        # ( [left, top, width, height], confidence, class_id )
        formatted_detections = []
        if detections:
            for (x1, y1, x2, y2), score, class_name in detections:
                w, h = x2 - x1, y2 - y1
                formatted_detections.append(([x1, y1, w, h], score, class_name))

        # The update_tracks method handles empty detections internally.
        tracks = self.tracker.update_tracks(formatted_detections, frame=frame)
        return tracks