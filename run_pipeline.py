# run_pipeline.py
import argparse
import cv2
from shared.detector import YOLODetector
from shared.tracker_wrapper import TrackerWrapper
from shared.status import MovementStatus
from shared.wrongway_logic import WrongWayDetector

def run_video_pipeline(video_path, output_path, weights_path, tripwire=None, device="cpu"):
    detector = YOLODetector(weights_path, device=device, conf=0.45)
    tracker = TrackerWrapper()
    status = MovementStatus(history_len=30, dist_thresh=15)
    wrong = None
    if tripwire:
        wrong = WrongWayDetector(tripwire['p1'], tripwire['p2'], tripwire['normal'], tolerance=tripwire.get('tol', -0.3))

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("ERROR: Can't open video:", video_path)
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 20
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_id = 0
    track_history = {}

    print("Processing:", video_path)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_id += 1

        detections = detector.detect(frame)
        tracks = tracker.update(frame, detections)

        for tr in tracks:
            if not tr.is_confirmed():
                continue
            tid = tr.track_id
            l,t,r,b = tr.to_ltrb()
            cx = int((l + r) / 2); cy = int((t + b) / 2)
            track_history.setdefault(tid, []).append((cx,cy))
            if len(track_history[tid]) > 60:
                track_history[tid].pop(0)

            st = status.update_track(tr)
            color = (0,255,0) if st=="MOVING" else (0,0,255)
            cv2.rectangle(frame, (int(l),int(t)), (int(r),int(b)), color, 2)
            cv2.putText(frame, f"ID:{tid} {st}", (int(l), int(t)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            if wrong:
                res = wrong.check_track(tr, track_history, frame, frame_id)
                if res:
                    _tid, fname = res
                    cv2.putText(frame, "WRONG-WAY!", (50,80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)

        if tripwire:
            cv2.line(frame, tripwire['p1'], tripwire['p2'], (0,0,255), 2)

        cv2.imshow("Combined Pipeline", frame)
        out.write(frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Saved output to:", output_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="car_status_detctor/traffic.mp4", help="Input video path")
    parser.add_argument("--output", default="car_status_detctor/traffic_output.mp4", help="Output video")
    parser.add_argument("--weights", default="Object detection/Yolo-Weights/yolov8l.pt", help="YOLO weights path")
    args = parser.parse_args()

    # sample tripwire taken from your wrong-way project (modify coordinates as needed)
    trip = {'p1': (150,500), 'p2': (1200,520), 'normal': (0.02,-1.0), 'tol': -0.3}
    run_video_pipeline(args.video, args.output, args.weights, tripwire=trip)
