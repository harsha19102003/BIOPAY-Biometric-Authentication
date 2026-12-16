"""Guided live biometric verification worker for BIOPAY's desktop prototype."""
import queue
import threading
import time
import uuid
from collections import deque

import cv2
import numpy as np

from src.biometric_pipeline import BiometricPipeline
from src.head_pose import HeadPoseEstimator
from src.authentication_manager import AuthenticationManager

FRAMES_PER_POSE = 10
POSES = ("FRONTAL", "LEFT", "RIGHT")
CALIBRATION_FRAMES = 30
CALIBRATION_INTERVAL = 0.15
CAPTURE_INTERVAL = 0.5
YAW_THRESHOLD = 10.0
STABLE_FRAMES_REQUIRED = 5
SMOOTHING_FRAMES = 9
# Payment-only quick authentication settings
PAYMENT_CALIBRATION_FRAMES = 6
PAYMENT_CALIBRATION_INTERVAL = 0.12
PAYMENT_CAPTURE_INTERVAL = 0.15
PAYMENT_MIN_FRAMES = 10
PAYMENT_MAX_FRAMES = 30
PAYMENT_STABLE_FRAMES = 5
INSTRUCTIONS = {
    "FRONTAL": "Look straight at the camera.",
    "LEFT": "Turn slightly towards your LEFT shoulder.",
    "RIGHT": "Turn slightly towards your RIGHT shoulder.",
}


def _angle_difference(angle, reference):
    return (angle - reference + 180) % 360 - 180


def _overlay(frame, state, boxes, detected, yaw_delta, neutral_count,
             target, counts, message, result=None):
    h, w = frame.shape[:2]
    panel_w = min(450, max(270, w - 24))
    x, y = max(8, w - panel_w - 12), 12
    lines = ["BIOPAY | LIVE BIOMETRIC VERIFICATION"]
    lines.append("ONE FACE DETECTED" if len(boxes) == 1 else
                 "NO FACE DETECTED" if len(boxes) == 0 else "MULTIPLE FACES - SHOW ONE")
    if state == "calibrating":
        lines.extend(["NEUTRAL CALIBRATION - LOOK STRAIGHT", f"Calibration: {neutral_count}/{CALIBRATION_FRAMES}"])
    elif state in ("waiting_pose", "capturing_pose") and target:
        lines.extend([f"REQUESTED: {target}", f"DETECTED: {detected}"])
        if state == "waiting_pose":
            lines.extend([INSTRUCTIONS[target], "Click Start Capture when ready."])
        else:
            if len(boxes) != 1:
                guidance = "KEEP EXACTLY ONE FACE VISIBLE"
            elif detected != target:
                guidance = f"TURN TO YOUR {target} POSITION"
            else:
                guidance = "HOLD THIS POSITION STEADY"
            lines.extend([guidance, f"FRONTAL {counts['FRONTAL']}/10  LEFT {counts['LEFT']}/10  RIGHT {counts['RIGHT']}/10"])
    elif state == "awaiting_arcface":
        lines.extend(["POSE CAPTURE COMPLETE", "LOOK STRAIGHT AT THE CAMERA", "Click Verify Face to continue."])
    elif state == "processing":
        lines.append("COMPARING BIOMETRIC TEMPLATES...")
    elif state in ("complete", "rejected") and result:
        arc_sim = result.get("arcface_similarity")
        arc_thr = result.get("arcface_threshold")
        arc_flag = "PASS" if result.get("arcface_pass") else "FAIL"
        gras_sim = result.get("grassmann_similarity")
        gras_thr = result.get("grassmann_threshold")
        gras_flag = "PASS" if result.get("grassmann_pass") else "FAIL"
        arc_line = (
            f"ArcFace: {arc_sim:.3f} (thr {arc_thr:.2f}) {arc_flag}"
            if isinstance(arc_sim, (int, float)) and isinstance(arc_thr, (int, float))
            else f"ArcFace: {arc_flag}"
        )
        gras_line = (
            f"Grassmann: {gras_sim:.3f} (thr {gras_thr:.2f}) {gras_flag}"
            if isinstance(gras_sim, (int, float)) and isinstance(gras_thr, (int, float))
            else f"Grassmann: {gras_flag}"
        )
        lines.extend([
            "IDENTITY VERIFIED" if result.get("authenticated") else "IDENTITY NOT VERIFIED",
            arc_line,
            gras_line,
        ])
    elif state == "rejected":
        lines.append("IDENTITY NOT VERIFIED")
    elif state == "error":
        lines.append("VERIFICATION ERROR")
    if yaw_delta is not None and state != "calibrating":
        lines.append(f"Yaw change: {yaw_delta:+.1f} degrees")
    lines.append(str(message)[:85])

    line_h, pad = 22, 13
    panel_h = pad * 2 + len(lines) * line_h
    if y + panel_h > h - 8:
        panel_h = h - y - 8
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + panel_w, y + panel_h), (16, 23, 17), -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
    cv2.rectangle(frame, (x, y), (x + panel_w, y + panel_h), (95, 125, 70), 1)
    ty = y + pad + 15
    for index, line in enumerate(lines):
        color = (185, 255, 75) if index in (0, 1) else (235, 240, 230)
        if "NOT VERIFIED" in line or "ERROR" in line or "MULTIPLE" in line:
            color = (95, 115, 255)
        cv2.putText(frame, line, (x + pad + 1, ty + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, line, (x + pad, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)
        ty += line_h
        if ty > y + panel_h - 5:
            break
    return frame


class AuthenticationWorker(threading.Thread):
    def __init__(self, user_id, transaction_context=None):
        super().__init__(name="BIOPAY-Authentication", daemon=True)
        self.user_id = user_id.strip()
        self.transaction_context = transaction_context
        self.stop_event = threading.Event()
        self.commands = queue.Queue()
        self.lock = threading.Lock()
        self.snapshot = {
            "frame": None, "state": "initializing", "message": "Starting biometric verification...",
            "target_pose": None, "counts": {p: 0 for p in POSES}, "total": 0,
            "terminal": False, "result": None,
        }

    def get_snapshot(self):
        with self.lock:
            return dict(self.snapshot)

    def _publish(self, **values):
        with self.lock:
            self.snapshot.update(values)

    def start_pose_capture(self):
        self.commands.put("capture_pose")

    def verify_face(self):
        self.commands.put("verify_face")

    def cancel(self):
        self.stop_event.set()

    def _commands(self):
        pose = verify = False
        while True:
            try:
                command = self.commands.get_nowait()
            except queue.Empty:
                break
            pose |= command == "capture_pose"
            verify |= command == "verify_face"
        return pose, verify

    def _run_payment_authentication(self, authenticator, pipeline):
        """Run automatic frontal-only biometric verification for a payment."""
        pose_estimator = HeadPoseEstimator()
        yaw_history = deque(maxlen=SMOOTHING_FRAMES)

        neutral_samples = []
        landmark_frames = []
        neutral_yaw = None
        frontal_sequence = None

        stable_frames = 0
        last_calibration = 0.0
        last_capture = 0.0

        counts = {p: 0 for p in POSES}
        phase = "calibrating"
        message = "Look straight at the camera for automatic calibration."

        self._publish(
            state="capturing_pose",
            message=message,
            target_pose=None,
            counts=dict(counts),
            total=0,
            terminal=False,
        )

        while not self.stop_event.is_set():
            ok, frame = pipeline.read_camera()

            if not ok or frame is None:
                raise RuntimeError("Unable to read webcam frame.")

            processed = pipeline.process_frame(frame)
            display = processed["frame"].copy()
            boxes = processed["boxes"]
            mesh = processed["mesh_landmarks"]

            pose = None
            if len(boxes) == 1 and mesh is not None:
                try:
                    pose = pose_estimator.estimate(frame.shape, mesh)
                except ValueError:
                    pose = None

            yaw_delta = None
            now = time.monotonic()

            # PHASE 1: Automatically establish the user's frontal baseline.
            if phase == "calibrating":
                if len(boxes) == 0:
                    message = "No face detected. Position your face in front of the camera."
                elif len(boxes) > 1:
                    message = "Multiple faces detected. Show only one face."
                elif mesh is None:
                    message = "Face detected, but facial landmarks are unavailable."
                elif pose is None:
                    message = "Face detected, but head-pose estimation failed. Hold steady."
                else:
                    if now - last_calibration >= PAYMENT_CALIBRATION_INTERVAL:
                        neutral_samples.append(float(pose["yaw"]))
                        last_calibration = now

                    message = (
                        f"Calibrating frontal position: "
                        f"{len(neutral_samples)}/{PAYMENT_CALIBRATION_FRAMES}. "
                        "Look straight and hold still."
                    )

                if len(neutral_samples) >= PAYMENT_CALIBRATION_FRAMES:
                    neutral_yaw = float(np.median(neutral_samples))
                    yaw_history.clear()
                    phase = "capturing"
                    stable_frames = 0
                    message = "Calibration complete. Capturing frontal biometric frames..."

            # PHASE 2: Collect a short automatic frontal sequence.
            elif phase == "capturing":
                if len(boxes) == 0:
                    stable_frames = 0
                    yaw_history.clear()
                    message = "No face detected."
                elif len(boxes) > 1:
                    stable_frames = 0
                    yaw_history.clear()
                    message = "Multiple faces detected. Keep only one face visible."
                elif mesh is None:
                    stable_frames = 0
                    yaw_history.clear()
                    message = "Face detected, but facial landmarks are unavailable."
                elif pose is None:
                    stable_frames = 0
                    yaw_history.clear()
                    message = "Face detected, but head-pose estimation failed."
                else:
                    yaw_history.append(float(pose["yaw"]))
                    smoothed_yaw = float(np.median(list(yaw_history)))

                    yaw_delta = _angle_difference(smoothed_yaw, neutral_yaw)

                    if abs(yaw_delta) <= YAW_THRESHOLD:
                        stable_frames += 1
                        message = (
                            f"Capturing frontal biometric frames: "
                            f"{len(landmark_frames)}/{PAYMENT_MIN_FRAMES}"
                        )
                    else:
                        stable_frames = 0
                        message = (
                            f"Face detected, but not sufficiently frontal "
                            f"({yaw_delta:+.1f} deg). Look straight."
                        )

                    if (
                        stable_frames >= PAYMENT_STABLE_FRAMES
                        and now - last_capture >= PAYMENT_CAPTURE_INTERVAL
                    ):
                        points = mesh.copy()
                        height, width = frame.shape[:2]

                        # Match the landmark scaling used during registration.
                        points[:, 0] *= width
                        points[:, 1] *= height
                        points[:, 2] *= width

                        landmark_frames.append(points)
                        counts["FRONTAL"] = len(landmark_frames)
                        last_capture = now

                        message = (
                            f"Capturing frontal biometric frames: "
                            f"{len(landmark_frames)}/{PAYMENT_MIN_FRAMES}"
                        )

                        if len(landmark_frames) >= PAYMENT_MIN_FRAMES:
                            frontal_sequence = np.asarray(
                                landmark_frames,
                                dtype=np.float32,
                            )
                            phase = "verify"
                            message = "Extracting ArcFace features..."

            # PHASE 3: Automatically extract ArcFace and compare both templates.
            elif phase == "verify":
                verification = pipeline.process_frame(
                    frame,
                    extract_embedding=True,
                )

                display = verification["frame"].copy()
                boxes = verification["boxes"]
                live_embedding = verification["embedding"]

                if len(boxes) == 0:
                    message = "Extracting ArcFace features: no face detected."
                elif len(boxes) > 1:
                    message = "Extracting ArcFace features: multiple faces detected."
                elif live_embedding is None:
                    message = "Extracting ArcFace features failed; retrying..."
                else:
                    self._publish(
                        frame=_overlay(
                            display.copy(),
                            "processing",
                            boxes,
                            "FRONTAL",
                            yaw_delta,
                            len(neutral_samples),
                            None,
                            counts,
                            "Comparing stored biometric templates...",
                        ),
                        state="processing",
                        message="Comparing stored biometric templates...",
                        target_pose=None,
                        counts=dict(counts),
                        total=sum(counts.values()),
                        terminal=False,
                    )

                    match = authenticator.authenticate_frontal(
                        self.user_id,
                        live_embedding,
                        frontal_sequence,
                    )

                    if match["authenticated"]:
                        match["authorization_id"] = uuid.uuid4().hex
                        match["verified_at"] = time.time()
                        match["transaction_context"] = self.transaction_context

                    final_state = (
                        "complete" if match["authenticated"] else "rejected"
                    )

                    if match["authenticated"]:
                        message = "Identity verified."
                    else:
                        failed_checks = []
                        if not match.get("arcface_pass"):
                            failed_checks.append("ArcFace")
                        if not match.get("grassmann_pass"):
                            failed_checks.append("Grassmann")
                        failed_str = " and ".join(failed_checks) or "biometric"
                        message = f"Genuine biometric mismatch: {failed_str} check failed."

                    display = _overlay(
                        display,
                        final_state,
                        boxes,
                        "FRONTAL",
                        yaw_delta,
                        len(neutral_samples),
                        None,
                        counts,
                        message,
                        match,
                    )

                    self._publish(
                        frame=display,
                        state=final_state,
                        message=message,
                        target_pose=None,
                        counts=dict(counts),
                        total=sum(counts.values()),
                        terminal=True,
                        result=match,
                    )
                    return

            display = _overlay(
                display,
                "capturing_pose" if phase != "verify" else "processing",
                boxes,
                "FRONTAL",
                yaw_delta,
                len(neutral_samples),
                None,
                counts,
                message,
            )

            self._publish(
                frame=display,
                state="processing" if phase == "verify" else "capturing_pose",
                message=message,
                target_pose=None,
                counts=dict(counts),
                total=sum(counts.values()),
                terminal=False,
            )
    def run(self):
        pipeline = None
        try:
            authenticator = AuthenticationManager()
            pipeline = BiometricPipeline()

            # Payment transactions use automatic frontal authentication.
            # Other authentication operations retain the original guided flow.
            if self.transaction_context is not None:
                self._run_payment_authentication(authenticator, pipeline)
                return

            pose_estimator = HeadPoseEstimator()
            pose_frames = {p: [] for p in POSES}
            counts = {p: 0 for p in POSES}
            yaw_history = deque(maxlen=SMOOTHING_FRAMES)
            neutral_samples = []
            neutral_yaw = None
            pose_index = 0
            stable_frames = 0
            last_calibration = 0.0
            last_capture = 0.0
            grassmann_basis = None
            live_embedding = None
            state = "calibrating"
            message = "Look straight at the camera and hold still."
            self._publish(state=state, message=message)

            while not self.stop_event.is_set():
                want_pose, want_verify = self._commands()
                ok, frame = pipeline.read_camera()
                if not ok or frame is None:
                    raise RuntimeError("Unable to read webcam frame.")
                processed = pipeline.process_frame(frame)
                display = processed["frame"].copy()
                boxes, mesh = processed["boxes"], processed["mesh_landmarks"]
                pose = pose_estimator.estimate(frame.shape, mesh) if len(boxes) == 1 and mesh is not None else None
                yaw_delta, detected = None, "UNKNOWN"
                smoothed = None
                if pose is not None:
                    yaw_history.append(float(pose["yaw"]))
                    smoothed = float(np.median(list(yaw_history)))
                    if neutral_yaw is not None:
                        yaw_delta = _angle_difference(smoothed, neutral_yaw)
                        detected = "LEFT" if yaw_delta > YAW_THRESHOLD else "RIGHT" if yaw_delta < -YAW_THRESHOLD else "FRONTAL"
                now = time.monotonic()

                if state == "calibrating":
                    if smoothed is not None and now - last_calibration >= CALIBRATION_INTERVAL:
                        neutral_samples.append(smoothed)
                        last_calibration = now
                    if len(neutral_samples) >= CALIBRATION_FRAMES:
                        neutral_yaw = float(np.median(neutral_samples))
                        yaw_history.clear()
                        state = "waiting_pose"
                        pose_index = 0
                        message = "Calibration complete. " + INSTRUCTIONS[POSES[0]]

                elif state == "waiting_pose" and want_pose:
                    state = "capturing_pose"
                    stable_frames = 0
                    last_capture = now
                    message = f"Capturing {POSES[pose_index]}. {INSTRUCTIONS[POSES[pose_index]]}"

                elif state == "capturing_pose":
                    target = POSES[pose_index]
                    if len(boxes) == 1 and mesh is not None and detected == target:
                        stable_frames += 1
                        if stable_frames >= STABLE_FRAMES_REQUIRED and now - last_capture >= CAPTURE_INTERVAL:
                            points = mesh.copy()
                            height, width = frame.shape[:2]
                            points[:, 0] *= width
                            points[:, 1] *= height
                            points[:, 2] *= width
                            pose_frames[target].append(points)
                            counts[target] = len(pose_frames[target])
                            last_capture = now
                            if counts[target] >= FRAMES_PER_POSE:
                                stable_frames = 0
                                pose_index += 1
                                if pose_index < len(POSES):
                                    state = "waiting_pose"
                                    message = f"{target} complete. " + INSTRUCTIONS[POSES[pose_index]]
                                else:
                                    state = "processing"
                                    message = "Generating live Grassmann template..."
                                    sequence = np.concatenate([np.asarray(pose_frames[p]) for p in POSES], axis=0)
                                    grassmann_basis = pipeline.build_grassmann_subspace(sequence)
                                    state = "awaiting_arcface"
                                    message = "Grassmann template ready. Look straight and click Verify Face."
                    else:
                        stable_frames = 0

                elif state == "awaiting_arcface" and want_verify:
                    if len(boxes) != 1 or mesh is None:
                        message = "Exactly one face must be visible. Try again."
                    else:
                        state = "processing"
                        result = pipeline.process_frame(frame, extract_embedding=True)
                        live_embedding = result["embedding"]
                        if live_embedding is None:
                            state = "awaiting_arcface"
                            message = "ArcFace capture failed. Look straight and try again."
                        else:
                            match = authenticator.authenticate(self.user_id, live_embedding, grassmann_basis)
                            if match["authenticated"]:
                                match["authorization_id"] = uuid.uuid4().hex
                                match["verified_at"] = time.time()
                                match["transaction_context"] = self.transaction_context
                            state = "complete" if match["authenticated"] else "rejected"
                            message = "Identity verified." if match["authenticated"] else "Face did not match both stored templates."
                            display = _overlay(display, state, boxes, detected, yaw_delta, len(neutral_samples), None, counts, message, match)
                            self._publish(frame=display, state=state, message=message, target_pose=None,
                                          counts=dict(counts), total=sum(counts.values()),
                                          terminal=True, result=match)
                            return

                target = POSES[pose_index] if pose_index < len(POSES) and state in ("waiting_pose", "capturing_pose") else None
                display = _overlay(display, state, boxes, detected, yaw_delta, len(neutral_samples), target, counts, message)
                self._publish(frame=display, state=state, message=message, target_pose=target,
                              counts=dict(counts), total=sum(counts.values()), terminal=False)

        except Exception as error:
            self._publish(state="error", message=str(error), terminal=True, result=None)
        finally:
            if self.stop_event.is_set():
                self._publish(state="cancelled", message="Verification cancelled. Camera released.", terminal=True)
            if pipeline is not None:
                try:
                    pipeline.close()
                except Exception:
                    pass
