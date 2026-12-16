
import cv2
import numpy as np

from src.scrfd_detector import SCRFDFaceDetector
from src.mediapipe_mesh import MediaPipeFaceMesh
from src.grassmann_analysis import GrassmannAnalysis


print("Loading models...")

detector = SCRFDFaceDetector(
    "models/detection/scrfd/det_10g.onnx"
)

mesh = MediaPipeFaceMesh()

grassmann = GrassmannAnalysis(
    subspace_dimension=5
)

from src.camera_input import CameraInput

camera = CameraInput()

if not camera.isOpened():
    mesh.close()
    raise RuntimeError("Could not open webcam.")

# Store the two Grassmann subspaces
basis_a = None
basis_b = None

# Current recording
landmark_sequence = []
collecting = None
frame_counter = 0

print("\nGrassmann comparison test started!")
print("Press A to capture recording A.")
print("Press B to capture recording B.")
print("Press Q to exit.")


try:
    while True:

        success, frame = camera.read()

        if not success:
            print("Could not read webcam frame.")
            break

        # SCRFD face detection
        boxes, scores, _ = detector.detect(frame)

        # MediaPipe facial landmarks
        annotated_frame, mesh_points = mesh.process_frame(frame)

        # Draw face bounding boxes
        for box in boxes:

            x1, y1, x2, y2 = box.astype(int)

            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

        # Collect landmark frames
        if collecting is not None:

            # For this experiment, require exactly one detected face
            if len(boxes) == 1 and mesh_points is not None:

                frame_counter += 1

                # Sample every third valid frame
                if frame_counter % 3 == 0:

                    points = mesh_points.copy()

                    height, width = frame.shape[:2]

                    # Convert normalized coordinates to pixel scale
                    points[:, 0] *= width
                    points[:, 1] *= height
                    points[:, 2] *= width

                    landmark_sequence.append(points)

            # Finish after collecting 30 frames
            if len(landmark_sequence) >= 30:

                sequence = np.asarray(
                    landmark_sequence,
                    dtype=np.float64
                )

                print(f"\nRecording {collecting} completed!")
                print("Sequence shape:", sequence.shape)

                # Build Grassmann subspace
                new_basis = grassmann.build_subspace(
                    sequence
                )

                if collecting == "A":

                    basis_a = new_basis

                    print("\nRecording A stored successfully!")

                else:

                    basis_b = new_basis

                    print("\nRecording B stored successfully!")

                    # Compare both subspaces
                    results = grassmann.compare_subspaces(
                        basis_a,
                        basis_b
                    )

                    print("\n========== COMPARISON RESULTS ==========")

                    print(
                        "Principal angles:",
                        np.round(
                            results["principal_angles_degrees"],
                            4
                        )
                    )

                    print(
                        "Grassmann similarity:",
                        round(
                            results["subspace_similarity"],
                            6
                        )
                    )

                    print(
                        "Projection distance:",
                        round(
                            results["projection_distance"],
                            6
                        )
                    )

                    print("========================================")

                collecting = None
                landmark_sequence = []

        # Display instructions and progress
        if collecting is not None:

            status = (
                f"Recording {collecting}: "
                f"{len(landmark_sequence)}/30"
            )

        elif basis_a is None:

            status = "Press A to capture recording A"

        elif basis_b is None:

            status = "Press B to capture recording B"

        else:

            status = "Comparison completed!"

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
            "Grassmann Subspace Comparison",
            annotated_frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        # Start recording A
        elif key == ord("a"):

            if collecting is not None:
                print("A recording is already in progress.")

            elif basis_a is not None:
                print("Recording A already exists.")

            else:
                landmark_sequence = []
                frame_counter = 0
                collecting = "A"

                print("\nStarted recording A...")

        # Start recording B
        elif key == ord("b"):

            if collecting is not None:
                print("A recording is already in progress.")

            elif basis_a is None:
                print("Capture recording A first using A.")

            elif basis_b is not None:
                print("Recording B already exists.")

            else:
                landmark_sequence = []
                frame_counter = 0
                collecting = "B"

                print("\nStarted recording B...")


finally:
    camera.release()
    mesh.close()
    cv2.destroyAllWindows()
