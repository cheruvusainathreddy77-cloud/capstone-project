import cv2
from ultralytics import YOLO
import argparse
import os

def main():
    parser = argparse.ArgumentParser(description="Helmet Detection using YOLOv8")
    parser.add_argument("--source", type=str, default="0", help="Video source: '0' for webcam, or path to video file")
    parser.add_argument("--model", type=str, default="weights/best.pt", help="Path to model weights")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    args = parser.parse_args()

    # Check if model exists, fallback to yolov8n.pt if not found
    model_path = args.model
    if not os.path.exists(model_path):
        print(f"Warning: Model not found at {model_path}. Downloading/using 'yolov8n.pt' (generic detection).")
        model_path = "yolov8n.pt"

    # Load model
    print(f"Loading model: {model_path}...")
    model = YOLO(model_path)

    # Open video source
    source = args.source
    if source.isdigit():
        source = int(source)
    
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open video source {source}")
        return

    print("Starting detection. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of video stream.")
            break

        # Run inference
        results = model(frame, conf=args.conf, verbose=False)

        # Visualize results
        annotated_frame = results[0].plot()

        # Display
        cv2.imshow("Helmet Detection", annotated_frame)

        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
