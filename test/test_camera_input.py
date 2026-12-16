
import cv2
from src.camera_input import CameraInput

camera = CameraInput()

print("Press Q to exit.")

try:
    while True:

        success, frame = camera.read()

        if not success:
            print("Camera frame unavailable.")
            break

        cv2.imshow("Camera Input Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
