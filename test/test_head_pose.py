
import cv2
import numpy as np

from collections import deque

from src.camera_input import CameraInput
from src.mediapipe_mesh import MediaPipeFaceMesh
from src.head_pose import HeadPoseEstimator


# Configuration
CALIBRATION_FRAMES = 30
SMOOTHING_FRAMES = 9
CALIBRATION_INTERVAL = 0.15

# Relative yaw thresholds (estimated, subject to calibration)
POSE_THRESHOLD = 15.0

# Initialize components
camera = CameraInput()
mesh = MediaPipeFaceMesh()
pose_estimator = HeadPoseEstimator()

yaw_history = deque(maxlen=SMOOTHING_FRAMES)

calibration_samples = []
neutral_yaw = None

calibrating = False
last_sample_time = 0

print("\n================================")
print(" AUTOMATIC HEAD POSE CALIBRATION")
print("================================")
print("C - Calibrate neutral frontal position")
print("F - Record current frontal reading")
print("L - Record physical left reading")
print("R - Record physical right reading")
print("Q - Exit")


def angle_difference(angle, reference):
    """Calculate the shortest signed angular difference."""
    return (angle - reference + 180) % 360 - 180


try:

    while True:

        success, frame = camera.read()

        if not success:
            print("Could not read webcam frame.")
            break

        # Extract MediaPipe facial landmarks
        annotated_frame, mesh_points = mesh.process_frame(frame)

        pose = None

        if mesh_points is not None:

            pose = pose_estimator.estimate(
                frame.shape,
                mesh_points
            )

        current_yaw = None
        smoothed_yaw = None
        yaw_delta = None
        pose_label = "NO FACE"

        if pose is not None:

            current_yaw = pose["yaw"]

            yaw_history.append(current_yaw)

            # Smooth sudden fluctuations
            smoothed_yaw = float(
                np.median(list(yaw_history))
            )

            # Collect neutral frontal calibration readings
            if calibrating:

                current_time = __import__("time").monotonic()

                if (
                    current_time - last_sample_time
                    >= CALIBRATION_INTERVAL
                ):

                    calibration_samples.append(smoothed_yaw)
                    last_sample_time = current_time

                    print(
                        f"Calibration: "
                        f"{len(calibration_samples)}/"
                        f"{CALIBRATION_FRAMES}"
                    )

                if len(calibration_samples) >= CALIBRATION_FRAMES:

                    neutral_yaw = float(
                        np.median(calibration_samples)
                    )

                    calibrating = False

                    print("\nNeutral calibration completed!")
                    print(
                        "Personal frontal yaw baseline:",
                        round(neutral_yaw, 2)
                    )

                    print(
                        "Now turn your head physically left and right."
                    )

            # Classify relative head movement
            if neutral_yaw is not None and not calibrating:

                yaw_delta = angle_difference(
                    smoothed_yaw,
                    neutral_yaw
                )

                if yaw_delta > POSE_THRESHOLD:
                    pose_label = "LEFT"

                elif yaw_delta < -POSE_THRESHOLD:
                    pose_label = "RIGHT"

                else:
                    pose_label = "FRONTAL"

            elif not calibrating:

                pose_label = "UNCALIBRATED"

        # Display pose information
        if smoothed_yaw is not None:

            cv2.putText(
                annotated_frame,
                f"Yaw: {smoothed_yaw:+.1f} deg",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

        if yaw_delta is not None:

            cv2.putText(
                annotated_frame,
                f"Yaw change: {yaw_delta:+.1f} deg",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2
            )

        # Show current classification
        if calibrating:

            status = (
                f"CALIBRATING: "
                f"{len(calibration_samples)}/"
                f"{CALIBRATION_FRAMES}"
            )

        else:

            status = f"HEAD POSITION: {pose_label}"

        cv2.putText(
            annotated_frame,
            status,
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            "C: Calibrate | F: Front | L: Left | R: Right | Q: Quit",
            (20, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (255, 255, 255),
            1
        )

        cv2.imshow(
            "Automatic Head Pose Calibration",
            annotated_frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        # Start neutral calibration
        elif key == ord("c"):

            if mesh_points is None or len(yaw_history) < 3:

                print(
                    "Please keep your face visible before calibrating."
                )

                continue

            calibration_samples = []
            calibrating = True
            last_sample_time = 0
            neutral_yaw = None

            print("\nNeutral calibration started!")
            print("Look straight at the camera and hold still.")

        # Save observed pose readings for diagnostics
        elif key in [ord("f"), ord("l"), ord("r")]:

            if yaw_delta is None:

                print("Complete neutral calibration first.")
                continue

            labels = {
                ord("f"): "FRONTAL",
                ord("l"): "PHYSICAL LEFT",
                ord("r"): "PHYSICAL RIGHT"
            }

            print(f"\n{labels[key]} OBSERVATION")
            print("Current yaw:", round(smoothed_yaw, 2))
            print("Relative yaw:", round(yaw_delta, 2))
            print("Detected position:", pose_label)

finally:

    camera.release()
    mesh.close()
    cv2.destroyAllWindows()

    print("\nHead pose calibration closed.")
