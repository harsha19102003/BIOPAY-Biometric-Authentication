
import cv2
import numpy as np


class FaceAlignment:

    def __init__(self):
        # Standard ArcFace 112x112 facial landmark positions
        self.reference_landmarks = np.array([
            [38.2946, 51.6963],  # Left eye
            [73.5318, 51.5014],  # Right eye
            [56.0252, 71.7366],  # Nose
            [41.5493, 92.3655],  # Left mouth corner
            [70.7299, 92.2041]   # Right mouth corner
        ], dtype=np.float32)

    def align_face(self, image, landmarks):

        # Convert landmarks into NumPy array
        landmarks = np.asarray(landmarks, dtype=np.float32)

        # Validate the five landmark points
        if landmarks.shape != (5, 2):
            raise ValueError("Expected exactly 5 facial landmarks.")

        # Calculate transformation matrix
        matrix, _ = cv2.estimateAffinePartial2D(
            landmarks,
            self.reference_landmarks,
            method=cv2.LMEDS
        )

        if matrix is None:
            raise ValueError("Face alignment failed.")

        # Transform face into standard 112x112 dimensions
        aligned_face = cv2.warpAffine(
            image,
            matrix,
            (112, 112),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )

        # OpenCV image is BGR; ArcFace module expects RGB
        aligned_face = cv2.cvtColor(
            aligned_face,
            cv2.COLOR_BGR2RGB
        )

        return aligned_face
