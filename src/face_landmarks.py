"""Real-time facial landmark detection module using MediaPipe Face Mesh."""

import cv2
import mediapipe as mp


def main():
    """Run real-time 468-point facial landmark detection from the default webcam."""
    # Step 1: Set up MediaPipe Face Mesh and drawing utilities (legacy solutions API)
    mp_face_mesh = mp.solutions.face_mesh
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    # Configure how each individual landmark point is drawn (small green dots)
    landmark_spec = mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1)

    # Step 2: Open the computer's default webcam (index 0)
    cap = cv2.VideoCapture(0)

    # Step 3: Handle webcam access failure gracefully
    if not cap.isOpened():
        print("Error: Could not access the webcam. Please check your camera connection and permissions.")
        return

    print("Webcam opened successfully. Press 'q' in the video window to quit.")

    window_title = "Banking Biometric - Facial Landmarks"

    try:
        # Step 4: Initialize Face Mesh to detect up to 1 face (468 landmarks)
        with mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as face_mesh:
            # Step 5: Read video frames continuously from the webcam
            while True:
                ret, frame = cap.read()

                # Stop safely if a frame could not be read
                if not ret:
                    print("Error: Failed to read a frame from the webcam.")
                    break

                # Step 6: Convert the frame from BGR (OpenCV) to RGB (MediaPipe)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Mark the RGB frame as read-only to improve MediaPipe performance
                rgb_frame.flags.writeable = False
                results = face_mesh.process(rgb_frame)
                rgb_frame.flags.writeable = True

                # Step 7: Draw all 468 landmarks and their connections if a face is detected
                if results.multi_face_landmarks:
                    for face_landmarks in results.multi_face_landmarks:
                        # Draw the 468 landmark points and full face mesh tessellation
                        mp_drawing.draw_landmarks(
                            image=frame,
                            landmark_list=face_landmarks,
                            connections=mp_face_mesh.FACEMESH_TESSELATION,
                            landmark_drawing_spec=landmark_spec,
                            connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style(),
                        )
                        # Draw key facial contours (eyes, eyebrows, lips, face oval) on top
                        mp_drawing.draw_landmarks(
                            image=frame,
                            landmark_list=face_landmarks,
                            connections=mp_face_mesh.FACEMESH_CONTOURS,
                            landmark_drawing_spec=None,
                            connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style(),
                        )

                # Step 8: Display the annotated video in the titled window
                cv2.imshow(window_title, frame)

                # Step 9: Close the window safely when the user presses 'q'
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        # Step 10: Release the webcam and close all OpenCV windows
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
