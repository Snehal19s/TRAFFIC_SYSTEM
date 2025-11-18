# wrong-way-detector/utils.py

import cv2
import numpy as np

# --- Intersection Logic (Core of the Tripwire Concept) ---

def on_segment(p, q, r):
    """Given three collinear points p, q, r, check if point q lies on line segment 'pr'"""
    if (q[0] <= max(p[0], r[0]) and q[0] >= min(p[0], r[0]) and
            q[1] <= max(p[1], r[1]) and q[1] >= min(p[1], r[1])):
        return True
    return False

def orientation(p, q, r):
    """Find orientation of ordered triplet (p, q, r).
    Returns:
        0 --> p, q and r are collinear
        1 --> Clockwise
        2 --> Counterclockwise
    """
    val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
    if val == 0: return 0  # Collinear
    return 1 if val > 0 else 2  # Clockwise or Counterclockwise

def intersects(p1, q1, p2, q2):
    """Return true if line segment 'p1q1' and 'p2q2' intersect."""
    o1 = orientation(p1, q1, p2)
    o2 = orientation(p1, q1, q2)
    o3 = orientation(p2, q2, p1)
    o4 = orientation(p2, q2, q1)

    # General case
    if o1 != o2 and o3 != o4:
        return True

    # Special Cases for collinear points
    if o1 == 0 and on_segment(p1, p2, q1): return True
    if o2 == 0 and on_segment(p1, q2, q1): return True
    if o3 == 0 and on_segment(p2, p1, q2): return True
    if o4 == 0 and on_segment(p2, q1, q2): return True

    return False

# --- Drawing and Visualization Functions ---

def draw_tripwire(frame, p1, p2):
    """Draws the tripwire on the frame."""
    cv2.line(frame, p1, p2, (0, 0, 255), 2)

def draw_flow_arrow(frame, p1, p2, normal_vector):
    """Draws an arrow indicating the correct direction of flow."""
    mid_point = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
    arrow_end = (int(mid_point[0] + normal_vector[0] * 50), int(mid_point[1] + normal_vector[1] * 50))
    cv2.arrowedLine(frame, mid_point, arrow_end, (0, 255, 0), 3, tipLength=0.5)

def draw_tracks(frame, tracks, track_history, violators):
    """Draws bounding boxes, IDs, and trails for tracked objects."""
    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        ltrb = track.to_ltrb()
        bbox = [int(i) for i in ltrb]

        # Determine color
        color = (0, 0, 255) if track_id in violators else (0, 255, 0) # Red for violators, Green for others

        # Draw bounding box and ID
        cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
        cv2.putText(frame, f"ID: {track_id}", (bbox[0], bbox[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Draw trail
        if track_id in track_history and len(track_history[track_id]) > 1:
            trail = np.array(track_history[track_id], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [trail], isClosed=False, color=color, thickness=2)