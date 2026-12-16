"""Real-time face detection module using OpenCV Haar Cascades."""

import cv2


def main():
    """Run real-time face detection from the default webcam."""
    # Step 1: Load OpenCV's pre-trained Haar Cascade classifier for frontal faces
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    # Verify that the Haar Cascade file loaded properly
    if face_cascade.empty():
        print("Error: Could not load the Haar Cascade face classifier.")
        return

    # Step 2: Open the computer's default webcam (index 0)
    cap = cv2.VideoCapture(0)

    # Step 3: Handle webcam access failure gracefully
    if not cap.isOpened():
        print("Error: Could not access the webcam. Please check your camera connection and permissions.")
        return

    print("Webcam opened successfully. Press 'q' in the video window to quit.")

    window_title = "Banking Biometric - Face Detection"

    try:
        # Step 4: Read video frames continuously
        while True:
            ret, frame = cap.read()

            # Stop safely if a frame could not be read from the webcam
            if not ret:
                print("Error: Failed to read a frame from the webcam.")
                break

            # Step 5: Convert the BGR frame to grayscale for Haar Cascade detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Step 6: Detect faces in the grayscale frame
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
            )

            # Step 7: Draw a green rectangle (BGR: 0, 255, 0) around each detected face
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Step 8: Display the annotated video frame in the titled window
            cv2.imshow(window_title, frame)

            # Step 9: Exit the loop safely when the user presses 'q'
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Step 10: Release the webcam and close all OpenCV windows
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
