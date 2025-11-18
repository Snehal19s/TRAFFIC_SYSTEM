# wrong-way-detector/main.py

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from collections import defaultdict
import argparse
import os

from tracker import DeepSortTracker
from utils import intersects, draw_tripwire, draw_flow_arrow, draw_tracks

# --- CONFIGURATION ---
# Correct tripwire placement for the second video.
# This line is placed across the middle of the road where cars will cross it.
TRIPWIRE_P1 = (150, 500)      # Start point on the left
TRIPWIRE_P2 = (1200, 520)     # End point on the right

# The normal vector must point 'UP' (negative Y) to match the traffic moving away.
CORRECT_FLOW_NORMAL = np.array([0.02, -1.0])

# --- NEW: Add a tolerance for the dot product to avoid false positives from jitter ---
# A value of 0 is very strict. A negative value provides a buffer against jitter.
# A good starting value is -0.3. You can make it more negative (e.g., -0.5) for more tolerance.
VIOLATION_TOLERANCE = -0.3
# ---------------------------------------------------------------------------------

# --- Main Processing Function ---
def process_video(video_path, output_path, conf_threshold=0.5):
    # Initialize YOLOv8 model
    device = "cpu"   # 🔴 Force CPU always
    print(f"Using device: {device}")
    model = YOLO("yolov8n.pt").to(device)
    TARGET_CLASSES = ['car', 'truck', 'bus', 'motorcycle', 'bicycle'] # Added 'bicycle' for better detection

    # Initialize DeepSort Tracker
    tracker = DeepSortTracker()

    # Create a directory to save violation snapshots
    VIOLATION_DIR = "violations"
    if not os.path.exists(VIOLATION_DIR):
        os.makedirs(VIOLATION_DIR)

    # Open video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    # Get video properties for output
    output_width = 640
    output_height = 480
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (output_width, output_height))

    # Data storage
    track_history = defaultdict(list)
    violators = set()
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Resize the frame for faster processing
        frame = cv2.resize(frame, (output_width, output_height))
        
        frame_count += 1
        if frame_count % 10 == 0:
            print(f"Processing frame {frame_count}...")

        # --- Detection ---
        results = model(frame, verbose=False)
        detections = []
        for result in results:
            for box in result.boxes:
                if box.conf > conf_threshold:
                    class_id = int(box.cls)
                    class_name = model.names[class_id]
                    if class_name in TARGET_CLASSES:
                        bbox = box.xyxy[0].cpu().numpy().astype(int)
                        detections.append((bbox, box.conf.item(), class_name))

        # --- Tracking ---
        tracks = tracker.update(frame, detections)

        # --- Wrong-Way Logic ---
        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            ltrb = track.to_ltrb()
            center_x = int((ltrb[0] + ltrb[2]) / 2)
            center_y = int((ltrb[1] + ltrb[3]) / 2)

            track_history[track_id].append((center_x, center_y))
            if len(track_history[track_id]) > 20:
                track_history[track_id].pop(0)

            # Check for tripwire intersection
            if len(track_history[track_id]) > 1:
                pt1 = track_history[track_id][-2]
                pt2 = track_history[track_id][-1]

                if intersects(TRIPWIRE_P1, TRIPWIRE_P2, pt1, pt2) and track_id not in violators:
                    movement_vector = np.array([pt2[0] - pt1[0], pt2[1] - pt1[1]])
                    dot_product = np.dot(movement_vector, CORRECT_FLOW_NORMAL)

                    # --- UPDATED: Check if the movement is clearly against the flow using the tolerance ---
                    if dot_product < VIOLATION_TOLERANCE:
                        # --- VIOLATION RECORDING LOGIC ---
                        violators.add(track_id)
                        print(f"!!! VIOLATION DETECTED !!! Vehicle ID: {track_id}")

                        snapshot_path = os.path.join(VIOLATION_DIR, f"violation_frame_{frame_count}_id_{track_id}.jpg")
                        snapshot_frame = frame.copy()
                        violator_bbox = [int(i) for i in ltrb]
                        cv2.rectangle(snapshot_frame, (violator_bbox[0], violator_bbox[1]), (violator_bbox[2], violator_bbox[3]), (0, 0, 255), 2)
                        cv2.putText(snapshot_frame, f"VIOLATOR ID: {track_id}", (violator_bbox[0], violator_bbox[1] - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        
                        cv2.imwrite(snapshot_path, snapshot_frame)
                        print(f"Saved violation snapshot to: {snapshot_path}")

        # --- Visualization ---
        draw_tripwire(frame, TRIPWIRE_P1, TRIPWIRE_P2)
        draw_flow_arrow(frame, TRIPWIRE_P1, TRIPWIRE_P2, CORRECT_FLOW_NORMAL)
        draw_tracks(frame, tracks, track_history, violators)
        
        violation_text = f"Violations: {len(violators)}"
        cv2.putText(frame, violation_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

        cv2.imshow('Wrong-Way Vehicle Detection', frame)
        out.write(frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    print("Processing finished.")
    
    # --- FINAL VIOLATION SUMMARY ---
    print("-" * 30)
    print("VIOLATION SUMMARY")
    print(f"Total unique violations detected: {len(violators)}")
    if violators:
        print("Violating Vehicle IDs:", sorted(list(violators)))
    print("-" * 30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Wrong-Way Vehicle Detection")
    parser.add_argument("--video", type=str, required=True, help="Path to the input video file.")
    parser.add_argument("--output", type=str, default="output/output_video.mp4", help="Path to save the output video.")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold for YOLO detection.")
    args = parser.parse_args()

    process_video(args.video, args.output, args.conf)