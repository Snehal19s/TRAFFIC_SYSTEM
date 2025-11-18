from ultralytics import YOLO
import cv2

# Load YOLOv8 model
model = YOLO('../Yolo-Weights/yolov8l.pt')

# Run detection
results = model("images/6.png")  # Don't use show=True here

# Get the first result image (with boxes drawn)
img = results[0].plot()  # Plot returns a numpy array

# Show the image in a window
cv2.imshow("YOLO Detection", img)

# Wait indefinitely until a key is pressed
cv2.waitKey(0)

# Close the window
cv2.destroyAllWindows()
