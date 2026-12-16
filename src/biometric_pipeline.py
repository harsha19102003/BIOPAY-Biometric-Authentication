
import cv2
import numpy as np

from src.camera_input import CameraInput
from src.scrfd_detector import SCRFDFaceDetector
from src.face_alignment import FaceAlignment
from src.arcface_model import ArcFaceModel
from src.mediapipe_mesh import MediaPipeFaceMesh
from src.grassmann_analysis import GrassmannAnalysis


class BiometricPipeline:

    def __init__(self):

        print("Initializing biometric pipeline...")

        # 1. Initialize camera
        self.camera = CameraInput()

        try:
            # 2. Initialize SCRFD face detector
            self.detector = SCRFDFaceDetector(
                "models/detection/scrfd/det_10g.onnx"
            )

            # 3. Initialize face alignment
            self.aligner = FaceAlignment()

            # 4. Initialize ArcFace recognition model
            self.arcface = ArcFaceModel(
                "models/recognition/arcface/w600k_r50.onnx"
            )

            # 5. Initialize MediaPipe Face Mesh
            self.mesh = MediaPipeFaceMesh()

            # 6. Initialize Grassmann analysis
            self.grassmann = GrassmannAnalysis(
                subspace_dimension=5
            )

        except Exception:
            self.camera.release()
            raise

        print("\nBiometric pipeline initialized successfully!")

    def read_camera(self):

        # Read an already orientation-corrected frame
        return self.camera.read()

    def process_frame(self, frame, extract_embedding=False):

        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Invalid camera frame.")

        # 1. Detect faces and five-point landmarks
        boxes, scores, face_landmarks = self.detector.detect(frame)

        # 2. Extract 468-point MediaPipe facial mesh
        annotated_frame, mesh_points = self.mesh.process_frame(frame)

        embedding = None
        aligned_face = None

        # Default status
        if len(boxes) == 0:
            status = "No face detected"

        elif len(boxes) > 1:
            status = "Multiple faces detected"

        else:
            status = "Face detected"

        # Draw SCRFD bounding boxes
        for box, score in zip(boxes, scores):

            x1, y1, x2, y2 = box.astype(int)

            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Face: {score:.2f}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        # 3. Generate an embedding when requested
        # Only one detected face is accepted for this operation
        if extract_embedding and len(boxes) == 1:

            # Align the detected face
            aligned_face = self.aligner.align_face(
                frame,
                face_landmarks[0]
            )

            # Generate the normalized 512D embedding
            embedding = self.arcface.get_embedding(
                aligned_face
            )[0]

            status = "Face embedding generated"

        # Display system information
        cv2.putText(
            annotated_frame,
            f"Faces detected: {len(boxes)}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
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

        return {
            "frame": annotated_frame,
            "boxes": boxes,
            "scores": scores,
            "face_landmarks": face_landmarks,
            "mesh_landmarks": mesh_points,
            "aligned_face": aligned_face,
            "embedding": embedding,
            "status": status
        }

    def build_grassmann_subspace(self, landmark_sequence):

        return self.grassmann.build_subspace(
            landmark_sequence
        )

    def compare_grassmann_subspaces(self, basis_a, basis_b):

        return self.grassmann.compare_subspaces(
            basis_a,
            basis_b
        )

    def close(self):

        self.camera.release()
        self.mesh.close()

        print("Biometric pipeline closed.")
