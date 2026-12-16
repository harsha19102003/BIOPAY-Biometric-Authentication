
import cv2

from camera_config import CAMERA_INDEX, MIRROR_CAMERA


class CameraInput:

    def __init__(
        self,
        camera_index=CAMERA_INDEX,
        mirror=MIRROR_CAMERA
    ):

        self.capture = cv2.VideoCapture(camera_index)
        self.mirror = mirror

        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(
                "Could not open the selected webcam."
            )

        print("Camera initialized successfully!")
        print("Camera index:", camera_index)
        print("Mirror correction:", mirror)

    def read(self):

        success, frame = self.capture.read()

        if success and self.mirror:
            frame = cv2.flip(frame, 1)

        return success, frame

    def isOpened(self):
        return self.capture.isOpened()

    def release(self):
        self.capture.release()
