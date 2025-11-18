# shared/detector.py
from ultralytics import YOLO

class YOLODetector:
    def __init__(self, weights_path="Object_detection/Yolo-Weights/yolov8l.pt", device="cpu", conf=0.45):
        # Load YOLO model
        self.model = YOLO(weights_path).to(device)
        self.conf = conf
        self.names = self.model.names

    def detect(self, frame):
        """
        Returns list of detections: [(x1,y1,x2,y2,score,class_id), ...]
        """
        results = self.model(frame, verbose=False)
        out = []
        for r in results:
            for box in r.boxes:
                score = float(box.conf[0])
                if score < self.conf:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
