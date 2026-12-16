
import cv2
import numpy as np

from src.scrfd_detector import SCRFDFaceDetector
from src.face_alignment import FaceAlignment
from src.arcface_model import ArcFaceModel


# 1. Initialize all three modules
print("Loading models...")

detector = SCRFDFaceDetector(
    "models/detection/scrfd/det_10g.onnx"
)

aligner = FaceAlignment()

arcface = ArcFaceModel(
    "models/recognition/arcface/w600k_r50.onnx"
)

# 2. Start webcam
from src.camera_input import CameraInput

camera = CameraInput()

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

print("\nAll models loaded!")
print("Press S to generate a face embedding.")
print("Press Q to exit.")

try:
    while True:

        success, frame = camera.read()

        if not success:
            print("Could not read webcam frame.")
            break

        # Detect faces and five facial landmarks
        boxes, scores, landmarks = detector.detect(frame)

        # Draw face bounding boxes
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

        cv2.imshow("ArcFace Pipeline Test", frame)

        key = cv2.waitKey(1) & 0xFF

        # Press S to generate the embedding
        if key == ord("s"):

            if len(boxes) == 0:
                print("No face detected. Try again.")
                continue

            try:
                # Select the highest-confidence face
                best_index = int(np.argmax(scores))

                # Align the selected face
                aligned_face = aligner.align_face(
                    frame,
                    landmarks[best_index]
                )

                cv2.imshow(
                    "Aligned Face",
                    cv2.cvtColor(
                        aligned_face,
                        cv2.COLOR_RGB2BGR
                    )
                )

                # Generate ArcFace embedding
                embedding = arcface.get_embedding(aligned_face)

                print("\nSUCCESS: Face embedding generated!")
                print("Embedding shape:", embedding.shape)
                print("Embedding dimensions:", embedding.shape[1])
                print(
                    "L2 normalization:",
                    np.linalg.norm(embedding)
                )
                print("First 8 values:", embedding[0][:8])

            except Exception as error:
                print("Embedding generation failed:", error)

        elif key == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
