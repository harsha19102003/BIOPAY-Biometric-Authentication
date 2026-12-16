
import numpy as np


class GrassmannAnalysis:

    def __init__(self, subspace_dimension=5):

        self.num_landmarks = 468
        self.feature_dimension = 1404
        self.subspace_dimension = subspace_dimension

        if not 1 <= subspace_dimension <= self.feature_dimension:
            raise ValueError("Invalid subspace dimension.")

        print("Grassmann Analysis initialized successfully!")

    def normalize_landmarks(self, landmarks):

        landmarks = np.asarray(landmarks, dtype=np.float64)

        if landmarks.shape != (468, 3):
            raise ValueError("Expected landmark shape (468, 3).")

        if not np.all(np.isfinite(landmarks)):
            raise ValueError("Landmarks contain invalid values.")

        # Select three reference landmarks
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        nose = landmarks[1]

        # Calculate the eye-centre position
        eye_midpoint = (left_eye + right_eye) / 2.0

        # Calculate the horizontal face direction
        x_axis = right_eye - left_eye
        scale = np.linalg.norm(x_axis)

        if scale < 1e-10:
            raise ValueError("Invalid eye landmark positions.")

        x_axis = x_axis / scale

        # Calculate the vertical face direction
        y_axis = nose - eye_midpoint

        # Remove the horizontal component
        y_axis = y_axis - np.dot(y_axis, x_axis) * x_axis

        y_norm = np.linalg.norm(y_axis)

        if y_norm < 1e-10:
            raise ValueError("Invalid facial orientation.")

        y_axis = y_axis / y_norm

        # Calculate the third perpendicular direction
        z_axis = np.cross(x_axis, y_axis)
        z_axis = z_axis / np.linalg.norm(z_axis)

        # Construct local coordinate system
        axes = np.stack(
            [x_axis, y_axis, z_axis],
            axis=0
        )

        # Remove translation and correct orientation
        centered = landmarks - eye_midpoint

        normalized = centered @ axes.T

        # Normalize facial scale using eye distance
        normalized = normalized / scale

        return normalized

    def build_subspace(self, landmark_sequence):

        landmark_sequence = np.asarray(
            landmark_sequence,
            dtype=np.float64
        )

        if landmark_sequence.ndim != 3:
            raise ValueError(
                "Expected sequence shape (frames, 468, 3)."
            )

        if landmark_sequence.shape[1:] != (468, 3):
            raise ValueError(
                "Each frame must contain 468 landmarks "
                "with 3 coordinates each."
            )

        number_of_frames = landmark_sequence.shape[0]

        if number_of_frames < self.subspace_dimension:
            raise ValueError("Not enough frames.")

        normalized_frames = []

        for frame in landmark_sequence:

            normalized = self.normalize_landmarks(frame)

            flattened = normalized.flatten()

            normalized_frames.append(flattened)

        # Feature matrix: 1404 x number of frames
        feature_matrix = np.stack(
            normalized_frames,
            axis=1
        )

        # Singular Value Decomposition
        U, singular_values, Vt = np.linalg.svd(
            feature_matrix,
            full_matrices=False
        )

        tolerance = max(
            singular_values[0] * 1e-7,
            1e-10
        )

        numerical_rank = np.sum(
            singular_values > tolerance
        )

        if numerical_rank < self.subspace_dimension:
            raise ValueError(
                f"Only {numerical_rank} independent directions "
                f"found. Need {self.subspace_dimension}. "
                "Collect more varied facial frames."
            )

        basis = U[:, :self.subspace_dimension]

        print("\nGrassmann subspace created!")
        print("Number of frames:", number_of_frames)
        print("Feature dimensions:", self.feature_dimension)
        print("Subspace dimensions:", basis.shape)

        return basis

    def compare_subspaces(self, basis_a, basis_b):

        basis_a = np.asarray(basis_a, dtype=np.float64)
        basis_b = np.asarray(basis_b, dtype=np.float64)

        if basis_a.ndim != 2 or basis_b.ndim != 2:
            raise ValueError("Both bases must be 2D.")

        if basis_a.shape != basis_b.shape:
            raise ValueError(
                "Both subspaces must have matching dimensions."
            )

        # Compare the two orthonormal bases
        cross_matrix = basis_a.T @ basis_b

        singular_values = np.linalg.svd(
            cross_matrix,
            compute_uv=False
        )

        singular_values = np.clip(
            singular_values,
            0.0,
            1.0
        )

        # Calculate principal angles
        angles = np.degrees(
            np.arccos(singular_values)
        )

        # Grassmann subspace similarity
        similarity = np.mean(
            singular_values ** 2
        )

        # Grassmann chordal distance
        distance = np.sqrt(
            np.sum(1.0 - singular_values ** 2)
        )

        return {
            "principal_angles_degrees": angles,
            "subspace_similarity": float(similarity),
            "projection_distance": float(distance)
        }
    def compare_landmarks_to_subspace(self, landmarks, stored_basis):
        """
        Compare live facial landmarks against an enrolled
        Grassmann subspace.
        """

        landmarks = np.asarray(landmarks, dtype=np.float64)
        basis = np.asarray(stored_basis, dtype=np.float64)

        expected_shape = (
            self.feature_dimension,
            self.subspace_dimension
        )

        if basis.shape != expected_shape:
            raise ValueError(
                f"Expected basis {expected_shape}, received {basis.shape}."
            )

        if not np.all(np.isfinite(basis)):
            raise ValueError("Invalid stored Grassmann basis.")

        if not np.allclose(
            basis.T @ basis,
            np.eye(self.subspace_dimension),
            atol=1e-3
        ):
            raise ValueError("Stored basis is not orthonormal.")

        normalized = self.normalize_landmarks(landmarks)
        feature_vector = normalized.reshape(-1)

        vector_norm = np.linalg.norm(feature_vector)

        if vector_norm < 1e-10:
            raise ValueError("Invalid live facial features.")

        unit_vector = feature_vector / vector_norm

        projection = basis.T @ unit_vector

        similarity = float(np.sum(projection ** 2))

        return float(np.clip(similarity, 0.0, 1.0))