
import cv2
import numpy as np
import onnxruntime as ort


class ArcFaceModel:

    def __init__(self, model_path):
        # Load the pretrained ArcFace model
        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )

        # Get model input and output names
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        print("ArcFace model initialized successfully!")

    def preprocess(self, face_image):
        # Resize face image to 112 x 112
        face_image = cv2.resize(face_image, (112, 112))

        # Convert pixel values from 0-255 to -1 to 1
        face_image = face_image.astype(np.float32)
        face_image = (face_image - 127.5) / 127.5

        # Convert image from HWC to CHW format
        face_image = np.transpose(face_image, (2, 0, 1))

        # Add batch dimension
        face_image = np.expand_dims(face_image, axis=0)

        return face_image

    def get_embedding(self, face_image):
        # Prepare image for ArcFace
        input_tensor = self.preprocess(face_image)

        # Generate face embedding
        embedding = self.session.run(
            [self.output_name],
            {self.input_name: input_tensor}
        )[0]

        # Normalize the embedding
        embedding = embedding / np.linalg.norm(embedding, axis=1, keepdims=True)

        return embedding
