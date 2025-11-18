from ultralytics import YOLO
import cv2
from collections import defaultdict
import numpy as np

# --- CONFIGURATION ---
VIDEO_IN_PATH = "traffic.mp4"       # Your input video file
VIDEO_OUT_PATH = "traffic_output_parked_only.mp4" # The file to save the output video
HISTORY_LENGTH = 30                 # Use 30 frames of history for a smoother decision
DISTANCE_THRESHOLD = 15             # Min pixel distance to be considered "MOVING"

def main():
    # Load the YOLOv8 model
    model = YOLO('yolov8n.pt')

    # Open the video file
    cap = cv2.VideoCapture(VIDEO_IN_PATH)
    if not cap.isOpened():
        print(f"Error: Could not open video {VIDEO_IN_PATH}")
        return

    # Get video properties for the writer
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for .mp4 files
    out = cv2.VideoWriter(VIDEO_OUT_PATH, fourcc, fps, (frame_width, frame_height))

    # Store the track history
    track_history = defaultdict(lambda: [])
    
    print("Processing video... Press 'q' in the display window to stop early.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("End of video or failed to read frame.")
            break

        # Run YOLOv8 tracking on the frame, persisting tracks between frames
        results = model.track(frame, persist=True, classes=[2, 5, 7])

        # The .plot() function draws the bounding boxes and track lines.
        # We will draw our custom text on top of this.
        annotated_frame = results[0].plot()

        try:
            boxes = results[0].boxes.xywh.cpu()
            track_ids = results[0].boxes.id.int().cpu().tolist()

            for box, track_id in zip(boxes, track_ids):
                x, y, w, h = box
                center_point = (float(x), float(y))

                track = track_history[track_id]
                track.append(center_point)
                if len(track) > HISTORY_LENGTH:
                    track.pop(0)

                status = "MOVING" # Default to moving
                if len(track) > 1:
                    start_point = np.array(track[0])
                    end_point = np.array(track[-1])
                    displacement = np.linalg.norm(end_point - start_point)

                    if displacement <= DISTANCE_THRESHOLD:
                        status = "PARKED"

                # --- THIS IS THE MODIFIED BLOCK ---
                # Only draw the "PARKED" status text if the car is determined to be parked.
                if status == "PARKED":
                    color = (0, 0, 255) # Red for Parked
                    text_pos = (int(x - w / 2), int(y - h / 2) - 10)
                    cv2.putText(annotated_frame, f"ID {track_id}: PARKED", text_pos, 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        except (AttributeError, IndexError):
            pass

        out.write(annotated_frame)
        cv2.imshow("Car Status Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Processing stopped by user.")
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Finished! Output video saved to {VIDEO_OUT_PATH}")

if __name__ == "__main__":
    main()