
import cv2

from src.scrfd_detector import SCRFDFaceDetector
from src.mediapipe_mesh import MediaPipeFaceMesh
from src.camera_input import CameraInput

print("Loading models...")

# Initialize SCRFD
detector = SCRFDFaceDetector(
    "models/detection/scrfd/det_10g.onnx"
)

# Initialize MediaPipe
mesh = MediaPipeFaceMesh()


camera = CameraInput()

if not camera.isOpened():
    mesh.close()
    raise RuntimeError("Could not open webcam.")

print("\nBoth models initialized!")
print("Press Q to exit.")

try:
    while True:

        success, frame = camera.read()

        if not success:
            print("Could not read webcam frame.")
            break

        # Run SCRFD face detection
        boxes, scores, landmarks = detector.detect(frame)

        # Run MediaPipe Face Mesh
        annotated_frame, mesh_points = mesh.process_frame(frame)

        # Draw SCRFD bounding boxes
        for box in boxes:

            x1, y1, x2, y2 = box.astype(int)

            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

        # Display information
        cv2.putText(
            annotated_frame,
            f"SCRFD faces: {len(boxes)}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        if mesh_points is not None:

            cv2.putText(
                annotated_frame,
                f"MediaPipe landmarks: {len(mesh_points)}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

        cv2.imshow(
            "SCRFD + MediaPipe Integration",
            annotated_frame
        )

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    mesh.close()
    cv2.destroyAllWindows()
