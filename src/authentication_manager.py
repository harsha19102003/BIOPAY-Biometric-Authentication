"""Hybrid biometric comparison for the BIOPAY academic prototype.

The thresholds are development defaults, not validated production thresholds.
They must be calibrated with genuine/impostor samples before making accuracy claims.
"""
import os
import numpy as np

from src.registration_manager import RegistrationManager
from src.grassmann_analysis import GrassmannAnalysis


class AuthenticationManager:
    def __init__(self, arcface_threshold=None, grassmann_threshold=None):
        self.registration = RegistrationManager()
        self.grassmann = GrassmannAnalysis(subspace_dimension=5)
        self.arcface_threshold = float(
            arcface_threshold if arcface_threshold is not None
            else os.getenv("BIOPAY_ARCFACE_THRESHOLD", "0.40")
        )
        self.grassmann_threshold = float(
            grassmann_threshold if grassmann_threshold is not None
            else os.getenv("BIOPAY_GRASSMANN_THRESHOLD", "0.70")
        )

    @staticmethod
    def _compute_arcface_similarity(live_embedding, stored_embedding) -> float:
        live_vec = np.asarray(live_embedding, dtype=np.float32).reshape(-1)
        stored_vec = np.asarray(stored_embedding, dtype=np.float32).reshape(-1)
        if live_vec.shape != (512,) or stored_vec.shape != (512,):
            raise ValueError("Invalid ArcFace embedding dimensions.")
        if not np.all(np.isfinite(live_vec)) or not np.all(np.isfinite(stored_vec)):
            raise ValueError("Invalid ArcFace values detected.")

        live_norm = float(np.linalg.norm(live_vec))
        stored_norm = float(np.linalg.norm(stored_vec))
        if live_norm <= 1e-10 or stored_norm <= 1e-10:
            raise ValueError("Could not compare empty ArcFace embeddings.")
        return float(np.dot(live_vec, stored_vec) / (live_norm * stored_norm))

    def _build_result(
        self,
        user_id: str,
        full_name: str,
        arcface_similarity: float,
        grassmann_similarity: float,
        projection_distance: float,
        principal_angles_degrees: list[float],
    ) -> dict:
        arcface_pass = arcface_similarity >= self.arcface_threshold
        grassmann_pass = grassmann_similarity >= self.grassmann_threshold
        authenticated = bool(arcface_pass and grassmann_pass)

        return {
            "authenticated": authenticated,
            "user_id": user_id,
            "full_name": full_name,
            "arcface_similarity": arcface_similarity,
            "grassmann_similarity": grassmann_similarity,
            "projection_distance": projection_distance,
            "principal_angles_degrees": principal_angles_degrees,
            "arcface_threshold": self.arcface_threshold,
            "grassmann_threshold": self.grassmann_threshold,
            "arcface_pass": arcface_pass,
            "grassmann_pass": grassmann_pass,
            "thresholds_calibrated": False,
        }

    def authenticate(self, user_id, live_embedding, live_grassmann_basis):
        stored = self.registration.get_registered_user(user_id)
        if stored is None:
            raise ValueError("No biometric profile is enrolled for this account.")

        arcface_similarity = self._compute_arcface_similarity(
            live_embedding, stored["arcface_embedding"]
        )

        grassmann_result = self.grassmann.compare_subspaces(
            live_grassmann_basis, stored["grassmann_basis"]
        )
        return self._build_result(
            user_id=user_id,
            full_name=stored["full_name"],
            arcface_similarity=arcface_similarity,
            grassmann_similarity=float(grassmann_result["subspace_similarity"]),
            projection_distance=float(grassmann_result["projection_distance"]),
            principal_angles_degrees=np.asarray(
                grassmann_result["principal_angles_degrees"]
            ).tolist(),
        )

    def authenticate_frontal(self, user_id, live_embedding, landmark_sequence):
        """Authenticate frontal-only landmark frames against a 3-pose Grassmann subspace."""
        stored = self.registration.get_registered_user(user_id)
        if stored is None:
            raise ValueError("No biometric profile is enrolled for this account.")

        arcface_similarity = self._compute_arcface_similarity(
            live_embedding, stored["arcface_embedding"]
        )

        sequence = np.asarray(landmark_sequence, dtype=np.float64)
        if sequence.ndim != 3 or sequence.shape[1:] != (468, 3) or sequence.shape[0] < 5:
            raise ValueError("Expected at least 5 frontal landmark frames of shape (468, 3).")
        if not np.all(np.isfinite(sequence)):
            raise ValueError("Frontal landmark sequence contains invalid values.")

        frame_scores = [
            self.grassmann.compare_landmarks_to_subspace(frame, stored["grassmann_basis"])
            for frame in sequence
        ]
        grassmann_similarity = float(np.median(frame_scores))
        clipped_sim = float(np.clip(grassmann_similarity, 0.0, 1.0))
        projection_distance = float(np.sqrt(max(0.0, 1.0 - clipped_sim)))
        principal_angle_deg = float(np.degrees(np.arccos(np.sqrt(clipped_sim))))

        return self._build_result(
            user_id=user_id,
            full_name=stored["full_name"],
            arcface_similarity=arcface_similarity,
            grassmann_similarity=grassmann_similarity,
            projection_distance=projection_distance,
            principal_angles_degrees=[principal_angle_deg],
        )
