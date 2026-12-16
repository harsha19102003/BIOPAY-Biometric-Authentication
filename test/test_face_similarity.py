
import cv2
import numpy as np

from src.scrfd_detector import SCRFDFaceDetector
from src.face_alignment import FaceAlignment
from src.arcface_model import ArcFaceModel


# Initialize models
print("Loading models...")

detector = SCRFDFaceDetector(
    "models/detection/scrfd/det_10g.onnx"
)

aligner = FaceAlignment()

arcface = ArcFaceModel(
    "models/recognition/arcface/w600k_r50.onnx"
)

# Store the first face embedding
enrolled_embedding = None

# Start webcam
from src.camera_input import CameraInput

camera = CameraInput()

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

print("\nFace similarity test started!")
print("Press E to enroll your face.")
print("Press V to verify your face.")
print("Press Q to exit.")


try:
    while True:

        success, frame = camera.read()

        if not success:
            print("Could not read webcam frame.")
            break

        # Detect faces
        boxes, scores, landmarks = detector.detect(frame)

        # Draw detected faces
        for box, score in zip(boxes, scores):

            x1, y1, x2, y2 = box.astype(int)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

        cv2.putText(
            frame,
            f"Faces detected: {len(boxes)}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "E: Enroll | V: Verify | Q: Quit",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow("Face Similarity Test", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        # Capture the first face embedding
        elif key == ord("e"):

            if len(boxes) == 0:
                print("No face detected. Try again.")
                continue

            try:
                best_index = int(np.argmax(scores))

                aligned_face = aligner.align_face(
                    frame,
                    landmarks[best_index]
                )

                enrolled_embedding = arcface.get_embedding(
                    aligned_face
                )[0]

                print("\nFace enrolled successfully!")
                print("Stored embedding dimensions:",
                      enrolled_embedding.shape[0])

            except Exception as error:
                print("Enrollment failed:", error)

        # Compare a new face against the enrolled face
        elif key == ord("v"):

            if enrolled_embedding is None:
                print("Please enroll your face first using E.")
                continue

            if len(boxes) == 0:
                print("No face detected. Try again.")
                continue

            try:
                best_index = int(np.argmax(scores))

                aligned_face = aligner.align_face(
                    frame,
                    landmarks[best_index]
                )

                current_embedding = arcface.get_embedding(
                    aligned_face
                )[0]

                # Calculate cosine similarity
                similarity = np.dot(
                    enrolled_embedding,
                    current_embedding
                )

                print("\nFace comparison completed!")
                print("Cosine similarity:", round(float(similarity), 4))

            except Exception as error:
                print("Verification failed:", error)

finally:
    camera.release()
    cv2.destroyAllWindows()
