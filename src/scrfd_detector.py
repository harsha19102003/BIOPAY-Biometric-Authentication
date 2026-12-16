
import cv2
import numpy as np
import onnxruntime as ort


class SCRFDFaceDetector:

    def __init__(
        self,
        model_path,
        input_size=(640, 640),
        confidence_threshold=0.5,
        nms_threshold=0.4
    ):
        # Load the SCRFD ONNX model
        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )

        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [
            output.name for output in self.session.get_outputs()
        ]

        if len(self.output_names) != 9:
            raise ValueError(
                "Expected 9 SCRFD outputs, found "
                f"{len(self.output_names)}."
            )

        self.input_width, self.input_height = input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold

        # SCRFD uses three detection scales and two anchors
        self.strides = [8, 16, 32]
        self.num_anchors = 2

        print("SCRFD face detector initialized successfully!")

    def preprocess(self, image):

        original_height, original_width = image.shape[:2]

        # Resize while preserving the original aspect ratio.
        # The resized image is placed at the top-left of the canvas.
        image_ratio = original_height / original_width
        model_ratio = self.input_height / self.input_width

        if image_ratio > model_ratio:
            new_height = self.input_height
            new_width = int(new_height / image_ratio)
        else:
            new_width = self.input_width
            new_height = int(new_width * image_ratio)

        scale = new_height / original_height

        resized = cv2.resize(image, (new_width, new_height))

        canvas = np.zeros(
            (self.input_height, self.input_width, 3),
            dtype=np.uint8
        )

        canvas[:new_height, :new_width] = resized

        # Convert BGR to RGB and normalize for SCRFD
        blob = cv2.dnn.blobFromImage(
            canvas,
            scalefactor=1.0 / 128.0,
            size=(self.input_width, self.input_height),
            mean=(127.5, 127.5, 127.5),
            swapRB=True
        )

        return blob, scale

    def generate_anchors(self, height, width, stride):

        grid_x, grid_y = np.meshgrid(
            np.arange(width),
            np.arange(height)
        )

        centers = np.stack(
            (grid_x, grid_y),
            axis=-1
        ).astype(np.float32)

        centers = centers.reshape(-1, 2) * stride

        # Two anchors at every grid location
        centers = np.repeat(
            centers,
            self.num_anchors,
            axis=0
        )

        return centers

    def detect(self, image):

        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a valid three-channel image.")

        original_height, original_width = image.shape[:2]

        # Prepare image for SCRFD
        blob, scale = self.preprocess(image)

        # Run face detection
        outputs = self.session.run(
            self.output_names,
            {self.input_name: blob}
        )

        all_scores = []
        all_boxes = []
        all_landmarks = []

        # Outputs are grouped as:
        # 0-2: face scores
        # 3-5: bounding box predictions
        # 6-8: five-point landmark predictions

        for index, stride in enumerate(self.strides):

            scores = outputs[index].reshape(-1)

            box_predictions = outputs[index + 3].reshape(-1, 4)
            landmark_predictions = outputs[index + 6].reshape(-1, 5, 2)

            box_predictions = box_predictions * stride
            landmark_predictions = landmark_predictions * stride

            feature_height = self.input_height // stride
            feature_width = self.input_width // stride

            anchors = self.generate_anchors(
                feature_height,
                feature_width,
                stride
            )

            # Select predictions above the confidence threshold
            positive_indices = np.where(
                scores >= self.confidence_threshold
            )[0]

            if len(positive_indices) == 0:
                continue

            selected_anchors = anchors[positive_indices]
            selected_boxes = box_predictions[positive_indices]
            selected_landmarks = landmark_predictions[positive_indices]

            # Decode bounding boxes
            boxes = np.column_stack([
                selected_anchors[:, 0] - selected_boxes[:, 0],
                selected_anchors[:, 1] - selected_boxes[:, 1],
                selected_anchors[:, 0] + selected_boxes[:, 2],
                selected_anchors[:, 1] + selected_boxes[:, 3]
            ])

            # Decode the five facial landmarks
            landmarks = (
                selected_anchors[:, None, :] + selected_landmarks
            )

            all_scores.append(scores[positive_indices])
            all_boxes.append(boxes)
            all_landmarks.append(landmarks)

        # Handle images where no face was detected
        if not all_scores:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0, 5, 2), dtype=np.float32)
            )

        scores = np.concatenate(all_scores)
        boxes = np.concatenate(all_boxes)
        landmarks = np.concatenate(all_landmarks)

        # Convert coordinates back to original image size
        boxes = boxes / scale
        landmarks = landmarks / scale

        # Keep coordinates inside the original image
        boxes[:, [0, 2]] = np.clip(
            boxes[:, [0, 2]], 0, original_width - 1
        )
        boxes[:, [1, 3]] = np.clip(
            boxes[:, [1, 3]], 0, original_height - 1
        )

        landmarks[:, :, 0] = np.clip(
            landmarks[:, :, 0], 0, original_width - 1
        )
        landmarks[:, :, 1] = np.clip(
            landmarks[:, :, 1], 0, original_height - 1
        )

        # Convert boxes to x, y, width, height for NMS
        nms_boxes = [
            [
                float(box[0]),
                float(box[1]),
                float(box[2] - box[0]),
                float(box[3] - box[1])
            ]
            for box in boxes
        ]

        # Remove overlapping duplicate detections
        selected_indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            scores.tolist(),
            self.confidence_threshold,
            self.nms_threshold
        )

        if len(selected_indices) == 0:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0, 5, 2), dtype=np.float32)
            )

        selected_indices = np.asarray(
            selected_indices
        ).reshape(-1)

        return (
            boxes[selected_indices],
            scores[selected_indices],
            landmarks[selected_indices]
        )
