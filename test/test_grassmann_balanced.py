
import cv2
import time
import numpy as np

from src.scrfd_detector import SCRFDFaceDetector
from src.mediapipe_mesh import MediaPipeFaceMesh
from src.grassmann_analysis import GrassmannAnalysis
from src.camera_input import CameraInput


FRAMES_PER_POSE = 10
CAPTURE_INTERVAL = 0.5

POSES = {
    ord("f"): "FRONTAL",
    ord("l"): "LEFT",
    ord("r"): "RIGHT"
}


def collect_recording(
    camera,
    detector,
    mesh,
    recording_name
):

    groups = {
        "FRONTAL": [],
        "LEFT": [],
        "RIGHT": []
    }

    active_pose = None
    last_capture_time = 0

    print(f"\n========== RECORDING {recording_name} ==========")
    print("Press F for frontal.")
    print("Press L for slight left rotation.")
    print("Press R for slight right rotation.")
    print("Press Q to cancel.")

    while True:

        success, frame = camera.read()

        if not success:
            print("Webcam frame could not be read.")
            return None

        boxes, scores, _ = detector.detect(frame)

        annotated_frame, mesh_points = mesh.process_frame(frame)

        # Draw face detection boxes
        for box in boxes:

            x1, y1, x2, y2 = box.astype(int)

            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

        # Display collection progress
        counts = (
            f"F: {len(groups['FRONTAL'])}/10  "
            f"L: {len(groups['LEFT'])}/10  "
            f"R: {len(groups['RIGHT'])}/10"
        )

        cv2.putText(
            annotated_frame,
            counts,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2
        )

        status = "Select pose: F / L / R"

        if active_pose is not None:

            current_count = len(groups[active_pose])

            status = (
                f"{active_pose}: "
                f"{current_count}/{FRAMES_PER_POSE}"
            )

            if len(boxes) != 1:
                status = "Waiting: exactly one face required"

            elif mesh_points is None:
                status = "Waiting: facial mesh unavailable"

            else:

                current_time = time.monotonic()

                if current_time - last_capture_time >= CAPTURE_INTERVAL:

                    points = mesh_points.copy()

                    height, width = frame.shape[:2]

                    # Convert coordinates to pixel scale
                    points[:, 0] *= width
                    points[:, 1] *= height
                    points[:, 2] *= width

                    groups[active_pose].append(points)

                    last_capture_time = current_time

                    current_count = len(groups[active_pose])

                    print(
                        f"{active_pose}: "
                        f"{current_count}/{FRAMES_PER_POSE} frames"
                    )

                    if current_count >= FRAMES_PER_POSE:

                        print(f"{active_pose} collection completed!")
                        active_pose = None

                        status = "Pose complete. Select next pose."

        cv2.putText(
            annotated_frame,
            status,
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 0),
            2
        )

        cv2.imshow(
            f"Grassmann Recording {recording_name}",
            annotated_frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            return None

        if key in POSES and active_pose is None:

            selected_pose = POSES[key]

            if len(groups[selected_pose]) < FRAMES_PER_POSE:

                active_pose = selected_pose
                last_capture_time = 0

                print(f"\nCollecting {selected_pose} frames...")

        # Finish when all three pose groups are complete
        if all(
            len(groups[pose]) == FRAMES_PER_POSE
            for pose in groups
        ):

            sequence = np.concatenate(
                [
                    np.asarray(groups["FRONTAL"]),
                    np.asarray(groups["LEFT"]),
                    np.asarray(groups["RIGHT"])
                ],
                axis=0
            )

            print(f"\nRecording {recording_name} completed!")
            print("Sequence shape:", sequence.shape)
            print("Pose distribution:", {
                pose: len(frames)
                for pose, frames in groups.items()
            })

            return sequence


def main():

    print("Loading models...")

    detector = SCRFDFaceDetector(
        "models/detection/scrfd/det_10g.onnx"
    )

    mesh = MediaPipeFaceMesh()

    grassmann = GrassmannAnalysis(
        subspace_dimension=5
    )

    camera = CameraInput()

    if not camera.isOpened():
        mesh.close()
        raise RuntimeError("Could not open webcam.")

    try:

        # First independent recording
        sequence_a = collect_recording(
            camera,
            detector,
            mesh,
            "A"
        )

        if sequence_a is None:
            print("Recording cancelled.")
            return

        basis_a = grassmann.build_subspace(sequence_a)

        print("\nRecording A subspace stored!")

        input(
            "\nPress Enter in the terminal when ready "
            "for recording B..."
        )

        # Second independent recording
        sequence_b = collect_recording(
            camera,
            detector,
            mesh,
            "B"
        )

        if sequence_b is None:
            print("Recording cancelled.")
            return

        basis_b = grassmann.build_subspace(sequence_b)

        print("\nRecording B subspace stored!")

        # Compare both subspaces
        results = grassmann.compare_subspaces(
            basis_a,
            basis_b
        )

        print("\n========== BALANCED COMPARISON ==========")

        print(
            "Principal angles:",
            np.round(
                results["principal_angles_degrees"],
                4
            )
        )

        print(
            "Subspace similarity:",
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

    finally:

        camera.release()
        mesh.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
