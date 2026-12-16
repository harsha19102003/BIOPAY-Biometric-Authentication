
import cv2
import numpy as np


class HeadPoseEstimator:

    # MediaPipe landmark indices
    LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

    # Generic 3D face model corresponding to those six landmarks.
    # Coordinates are in arbitrary consistent units.
    MODEL_POINTS = np.array([
        [0.0, 0.0, 0.0],        # Nose tip
        [0.0, 63.6, 12.5],      # Chin
        [-43.3, -32.7, 26.0],   # Outer eye corner 33
        [43.3, -32.7, 26.0],    # Outer eye corner 263
        [-28.9, 28.9, 24.1],    # Mouth corner 61
        [28.9, 28.9, 24.1]      # Mouth corner 291
    ], dtype=np.float64)

    def estimate(self, frame_shape, landmarks):

        height, width = frame_shape[:2]

        landmarks = np.asarray(
            landmarks,
            dtype=np.float64
        )

        if landmarks.shape != (468, 3):
            raise ValueError(
                "Expected 468 MediaPipe landmarks."
            )

        if not np.all(np.isfinite(landmarks)):
            raise ValueError(
                "Landmarks contain invalid coordinates."
            )

        # Convert normalized MediaPipe coordinates into pixels
        image_points = np.array([
            [
                landmarks[index, 0] * width,
                landmarks[index, 1] * height
            ]
            for index in self.LANDMARK_IDS
        ], dtype=np.float64)

        # Approximate camera intrinsic matrix.
        # Actual camera calibration can improve pose accuracy.
        focal_length = float(width)

        camera_matrix = np.array([
            [focal_length, 0, width / 2],
            [0, focal_length, height / 2],
            [0, 0, 1]
        ], dtype=np.float64)

        distortion_coefficients = np.zeros(
            (4, 1),
            dtype=np.float64
        )

        # Estimate face rotation and position
        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.MODEL_POINTS,
            image_points,
            camera_matrix,
            distortion_coefficients,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return None

        # Convert rotation vector into rotation matrix
        rotation_matrix, _ = cv2.Rodrigues(
            rotation_vector
        )

        # Extract Euler angles in degrees
        angles = cv2.RQDecomp3x3(
            rotation_matrix
        )[0]

        pitch = float(angles[0])
        yaw = float(angles[1])
        roll = float(angles[2])

        # Calculate reprojection error for diagnostics
        projected_points, _ = cv2.projectPoints(
            self.MODEL_POINTS,
            rotation_vector,
            translation_vector,
            camera_matrix,
            distortion_coefficients
        )

        projected_points = projected_points.reshape(-1, 2)

        reprojection_error = float(
            np.mean(
                np.linalg.norm(
                    projected_points - image_points,
                    axis=1
                )
            )
        )

        return {
            "pitch": pitch,
            "yaw": yaw,
            "roll": roll,
            "reprojection_error": reprojection_error
        }
