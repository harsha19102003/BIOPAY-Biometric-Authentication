
import cv2
import numpy as np

from src.scrfd_detector import SCRFDFaceDetector
from src.mediapipe_mesh import MediaPipeFaceMesh
from src.grassmann_analysis import GrassmannAnalysis


print("Loading models...")

# Initialize SCRFD
detector = SCRFDFaceDetector(
    "models/detection/scrfd/det_10g.onnx"
)

# Initialize MediaPipe
mesh = MediaPipeFaceMesh()

# Initialize Grassmann Analysis
grassmann = GrassmannAnalysis(
    subspace_dimension=5
)

# Start webcam
from src.camera_input import CameraInput

camera = CameraInput()

if not camera.isOpened():
    mesh.close()
    raise RuntimeError("Could not open webcam.")

landmark_sequence = []
collecting = False
frame_counter = 0

print("\nGrassmann webcam test started!")
print("Press C to collect 30 facial landmark frames.")
print("Press Q to exit.")

try:
    while True:

        success, frame = camera.read()

        if not success:
            print("Could not read webcam frame.")
            break

        # Detect face using SCRFD
        boxes, scores, _ = detector.detect(frame)

        # Extract facial mesh using MediaPipe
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

        # Collect facial landmark frames
        if collecting:

            if len(boxes) > 0 and mesh_points is not None:

                frame_counter += 1

                # Sample every third valid frame
                if frame_counter % 3 == 0:

                    points = mesh_points.copy()

                    # Convert normalized coordinates to pixel scale
                    points[:, 0] *= frame.shape[1]
                    points[:, 1] *= frame.shape[0]
                    points[:, 2] *= frame.shape[1]

                    landmark_sequence.append(points)

            # Stop after collecting 30 frames
            if len(landmark_sequence) >= 30:

                collecting = False

                print("\n30 facial frames collected!")

                sequence = np.asarray(
                    landmark_sequence,
                    dtype=np.float64
                )

                print("Sequence shape:", sequence.shape)

                # Construct Grassmann subspace
                basis = grassmann.build_subspace(sequence)

                # Check orthonormality
                check = basis.T @ basis

                print(
                    "\nOrthonormality:",
                    np.allclose(
                        check,
                        np.eye(5),
                        atol=1e-6
                    )
                )

                print("Final basis shape:", basis.shape)
                print("Grassmann analysis completed!")

        # Display collection progress
        if collecting:

            status = (
                f"Collecting: "
                f"{len(landmark_sequence)}/30"
            )

        else:

            status = "Press C to collect facial data"

        cv2.putText(
            annotated_frame,
            status,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.imshow(
            "Grassmann Facial Analysis",
            annotated_frame
        )

        key = cv2.waitKey(1) & 0xFF

        # Start collecting
        if key == ord("c"):

            landmark_sequence = []
            frame_counter = 0
            collecting = True

            print("\nStarted collecting facial landmarks...")

        elif key == ord("q"):
            break

finally:
    camera.release()
    mesh.close()
    cv2.destroyAllWindows()
