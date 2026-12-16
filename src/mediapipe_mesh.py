
import cv2
import mediapipe as mp
import numpy as np


class MediaPipeFaceMesh:

    def __init__(self):

        # Access MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils

        # Initialize the face mesh model
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        print("MediaPipe Face Mesh initialized successfully!")

    def process_frame(self, frame):

        # Convert OpenCV BGR image to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Process the image
        results = self.face_mesh.process(rgb_frame)

        # Create an output frame
        annotated_frame = frame.copy()

        # Check whether a face was detected
        if not results.multi_face_landmarks:
            return annotated_frame, None

        # Select the first detected face
        face_landmarks = results.multi_face_landmarks[0]

        # Draw the 468-point facial mesh
        self.mp_drawing.draw_landmarks(
            image=annotated_frame,
            landmark_list=face_landmarks,
            connections=self.mp_face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=self.mp_drawing.DrawingSpec(
                color=(0, 255, 0),
                thickness=1,
                circle_radius=1
            )
        )

        # Extract all landmark coordinates
        landmark_points = np.array([
            [point.x, point.y, point.z]
            for point in face_landmarks.landmark
        ], dtype=np.float32)

        return annotated_frame, landmark_points

    def close(self):

        # Release MediaPipe resources
        self.face_mesh.close()
