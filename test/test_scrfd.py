
import cv2
from src.scrfd_detector import SCRFDFaceDetector

# Load the SCRFD model
detector = SCRFDFaceDetector(
    "models/detection/scrfd/det_10g.onnx"
)

# Start webcam
from src.camera_input import CameraInput

camera = CameraInput()

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

print("SCRFD webcam test started. Press Q to exit.")

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Could not read webcam frame.")
            break

        # Detect faces
        boxes, scores, landmarks = detector.detect(frame)

        # Draw results
        for box, score, points in zip(boxes, scores, landmarks):

            x1, y1, x2, y2 = box.astype(int)

            # Draw face bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Display confidence score
            cv2.putText(
                frame,
                f"Face: {score:.2f}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            # Draw five facial landmarks
            for index, (px, py) in enumerate(points):
                cv2.circle(
                    frame,
                    (int(px), int(py)),
                    3,
                    (0, 0, 255),
                    -1
                )

        cv2.putText(
            frame,
            f"Faces detected: {len(boxes)}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        cv2.imshow("SCRFD Face Detection Test", frame)

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
