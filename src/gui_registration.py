"""Background registration workflow for the BIOPAY CustomTkinter GUI.

This module reuses the existing biometric pipeline and registration manager.
It does not change the command-line application or save raw camera frames.
"""

import queue
import threading
import time
from collections import deque

import cv2
import numpy as np

from src.biometric_pipeline import BiometricPipeline
from src.head_pose import HeadPoseEstimator
from src.registration_manager import RegistrationManager


FRAMES_PER_POSE = 10
POSES = ("FRONTAL", "LEFT", "RIGHT")
CALIBRATION_FRAMES = 30
CALIBRATION_INTERVAL = 0.15
CAPTURE_INTERVAL = 0.5
YAW_THRESHOLD = 10.0
STABLE_FRAMES_REQUIRED = 5
SMOOTHING_FRAMES = 9

POSE_INSTRUCTIONS = {
    "FRONTAL": "Look straight at the camera.",
    "LEFT": "Turn slightly towards your LEFT shoulder.",
    "RIGHT": "Turn slightly towards your RIGHT shoulder.",
}


def _angle_difference(angle, reference):
    return (angle - reference + 180) % 360 - 180


def _draw_pose_overlay(frame, state, boxes, detected_pose, yaw_delta,
                       neutral_count, target_pose, counts, message):
    """Draw live head-pose guidance directly over the camera preview."""
    if frame is None:
        return frame

    height, width = frame.shape[:2]
    panel_width = min(430, max(260, width - 24))
    x = max(8, width - panel_width - 12)
    y = 12

    face_status = (
        "ONE FACE DETECTED" if len(boxes) == 1
        else "NO FACE DETECTED" if len(boxes) == 0
        else "MULTIPLE FACES - SHOW ONE"
    )

    lines = [("BIOPAY  |  LIVE HEAD-POSE GUIDANCE", (185, 255, 75))]
    lines.append((face_status, (235, 235, 235)))

    if state == "calibrating":
        lines.append(("CALIBRATING: LOOK STRAIGHT AND HOLD STILL", (80, 220, 255)))
        lines.append((f"CALIBRATION FRAMES: {neutral_count}/{CALIBRATION_FRAMES}", (185, 255, 75)))
    elif state in ("waiting_pose", "capturing_pose") and target_pose:
        lines.append((f"REQUESTED POSITION: {target_pose}", (185, 255, 75)))
        lines.append((f"DETECTED POSITION: {detected_pose}", (185, 255, 75) if detected_pose == target_pose else (80, 220, 255)))
        if state == "waiting_pose":
            lines.append((POSE_INSTRUCTIONS[target_pose], (235, 235, 235)))
            lines.append(("CLICK START CAPTURE WHEN READY", (185, 255, 75)))
        else:
            if len(boxes) != 1:
                guidance = "KEEP EXACTLY ONE FACE VISIBLE"
            elif detected_pose != target_pose:
                guidance = f"ADJUST: MOVE TO {target_pose} POSITION"
            else:
                guidance = "HOLD THIS POSITION STEADY"
            lines.append((guidance, (185, 255, 75) if detected_pose == target_pose and len(boxes) == 1 else (80, 220, 255)))
            lines.append((f"FRONTAL {counts['FRONTAL']}/10   LEFT {counts['LEFT']}/10   RIGHT {counts['RIGHT']}/10", (235, 235, 235)))
    elif state == "awaiting_arcface":
        lines.append(("GRASSMANN TEMPLATE COMPLETE", (185, 255, 75)))
        lines.append((f"CURRENT HEAD POSITION: {detected_pose}", (235, 235, 235)))
        lines.append(("LOOK STRAIGHT AT THE CAMERA", (80, 220, 255)))
        lines.append(("THEN CLICK CAPTURE FACE TEMPLATE", (185, 255, 75)))
    elif state == "complete":
        lines.append(("REGISTRATION SUCCESSFUL", (185, 255, 75)))
    elif state == "error":
        lines.append(("REGISTRATION ERROR", (80, 80, 255)))

    if yaw_delta is not None and state != "calibrating":
        lines.append((f"HEAD TURN: {yaw_delta:+.1f} DEGREES", (235, 235, 235)))

    # Draw a translucent panel so guidance remains readable on bright backgrounds.
    line_height = 23
    padding = 12
    panel_height = padding * 2 + line_height * len(lines)
    panel_width = min(panel_width, width - 16)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + panel_width, y + panel_height), (18, 25, 20), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.rectangle(frame, (x, y), (x + panel_width, y + panel_height), (75, 105, 55), 1)

    text_y = y + padding + 15
    for text, color in lines:
        cv2.putText(frame, text, (x + padding + 1, text_y + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, text, (x + padding, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)
        text_y += line_height

    return frame


class RegistrationWorker(threading.Thread):
    """Runs webcam inference and enrollment away from the Tkinter UI thread."""

    def __init__(self, user_id, full_name, replace_existing=False):
        super().__init__(name="BIOPAY-Registration", daemon=True)
        self.user_id = user_id.strip()
        self.full_name = full_name.strip()
        self.replace_existing = bool(replace_existing)
        self.stop_event = threading.Event()
        self.commands = queue.Queue()
        self._snapshot_lock = threading.Lock()
        self._snapshot = {
            "frame": None,
            "state": "initializing",
            "message": "Preparing biometric registration...",
            "target_pose": None,
            "counts": {pose: 0 for pose in POSES},
            "total": 0,
            "terminal": False,
            "success": False,
        }

    def get_snapshot(self):
        with self._snapshot_lock:
            return dict(self._snapshot)

    def _publish(self, **values):
        with self._snapshot_lock:
            self._snapshot.update(values)

    def start_pose_capture(self):
        self.commands.put("capture_pose")

    def capture_arcface(self):
        self.commands.put("capture_arcface")

    def cancel(self):
        self.stop_event.set()

    def _read_commands(self):
        requested_pose = False
        requested_arcface = False
        while True:
            try:
                command = self.commands.get_nowait()
            except queue.Empty:
                break
            if command == "capture_pose":
                requested_pose = True
            elif command == "capture_arcface":
                requested_arcface = True
        return requested_pose, requested_arcface

    def run(self):
        pipeline = None
        try:
            # Database connections are opened per operation by DatabaseManager,
            # so this manager can safely be created and used in this worker.
            manager = RegistrationManager()
            exists = manager.user_exists(self.user_id)
            if exists and not self.replace_existing:
                raise ValueError(f"User ID '{self.user_id}' is already registered.")
            if self.replace_existing and not exists:
                raise ValueError("There is no existing biometric profile to replace.")

            pipeline = BiometricPipeline()
            pose_estimator = HeadPoseEstimator()

            pose_frames = {pose: [] for pose in POSES}
            yaw_history = deque(maxlen=SMOOTHING_FRAMES)
            neutral_samples = []
            neutral_yaw = None
            pose_index = 0
            stable_frames = 0
            last_calibration_time = 0.0
            last_capture_time = 0.0
            grassmann_basis = None
            state = "calibrating"
            message = "Look straight at the camera and hold still. Calibrating..."
            counts = {pose: 0 for pose in POSES}

            self._publish(state=state, message=message)

            while not self.stop_event.is_set():
                want_pose, want_arcface = self._read_commands()
                success, frame = pipeline.read_camera()
                if not success or frame is None:
                    raise RuntimeError("Unable to read a frame from the webcam.")

                result = pipeline.process_frame(frame)
                display_frame = result["frame"].copy()
                boxes = result["boxes"]
                mesh_points = result["mesh_landmarks"]

                # Estimate and smooth head pose only when one valid face is present.
                pose_result = None
                if len(boxes) == 1 and mesh_points is not None:
                    pose_result = pose_estimator.estimate(frame.shape, mesh_points)

                smoothed_yaw = None
                yaw_delta = None
                detected_pose = "UNKNOWN"
                if pose_result is not None:
                    yaw_history.append(float(pose_result["yaw"]))
                    smoothed_yaw = float(np.median(list(yaw_history)))
                    if neutral_yaw is not None:
                        yaw_delta = _angle_difference(smoothed_yaw, neutral_yaw)
                        if yaw_delta > YAW_THRESHOLD:
                            detected_pose = "LEFT"
                        elif yaw_delta < -YAW_THRESHOLD:
                            detected_pose = "RIGHT"
                        else:
                            detected_pose = "FRONTAL"

                current_time = time.monotonic()

                # Phase 1: personal neutral head-pose calibration.
                if state == "calibrating":
                    if smoothed_yaw is not None and current_time - last_calibration_time >= CALIBRATION_INTERVAL:
                        neutral_samples.append(smoothed_yaw)
                        last_calibration_time = current_time

                    if len(neutral_samples) >= CALIBRATION_FRAMES:
                        neutral_yaw = float(np.median(neutral_samples))
                        yaw_history.clear()
                        pose_index = 0
                        state = "waiting_pose"
                        message = (
                            "Calibration complete. "
                            + POSE_INSTRUCTIONS[POSES[pose_index]]
                            + " Click Start Capture when ready."
                        )

                # Phase 2: guided pose capture (10 frames per pose).
                elif state == "waiting_pose":
                    if want_pose:
                        state = "capturing_pose"
                        stable_frames = 0
                        last_capture_time = current_time
                        target = POSES[pose_index]
                        message = f"Capturing {target}. {POSE_INSTRUCTIONS[target]}"

                elif state == "capturing_pose":
                    target = POSES[pose_index]
                    if len(boxes) == 1 and mesh_points is not None and detected_pose == target:
                        stable_frames += 1
                        if stable_frames >= STABLE_FRAMES_REQUIRED and current_time - last_capture_time >= CAPTURE_INTERVAL:
                            points = mesh_points.copy()
                            height, width = frame.shape[:2]
                            points[:, 0] *= width
                            points[:, 1] *= height
                            points[:, 2] *= width
                            pose_frames[target].append(points)
                            counts[target] = len(pose_frames[target])
                            last_capture_time = current_time

                            if counts[target] >= FRAMES_PER_POSE:
                                stable_frames = 0
                                pose_index += 1
                                if pose_index < len(POSES):
                                    state = "waiting_pose"
                                    next_pose = POSES[pose_index]
                                    message = (
                                        f"{target} capture complete. "
                                        + POSE_INSTRUCTIONS[next_pose]
                                        + " Click Start Capture when ready."
                                    )
                                else:
                                    state = "processing"
                                    message = "All 30 frames collected. Building Grassmann template..."
                                    sequence = np.concatenate(
                                        [np.asarray(pose_frames[p]) for p in POSES],
                                        axis=0,
                                    )
                                    grassmann_basis = np.asarray(
                                        pipeline.build_grassmann_subspace(sequence)
                                    ).copy()
                                    state = "awaiting_arcface"
                                    message = (
                                        "Grassmann template generated. Look straight at the camera "
                                        "and click Capture Face Template."
                                    )
                    else:
                        stable_frames = 0

                # Phase 3: obtain the frontal ArcFace embedding and save both templates.
                elif state == "awaiting_arcface" and want_arcface:
                    if len(boxes) != 1 or mesh_points is None:
                        message = "Exactly one face must be visible. Please try again."
                    else:
                        embedding_result = pipeline.process_frame(
                            frame,
                            extract_embedding=True,
                        )
                        embedding = embedding_result["embedding"]
                        if embedding is None:
                            message = "ArcFace embedding was not generated. Please try again."
                        else:
                            # Conservative cross-account duplicate screening.
                            # This is a prototype guard; the threshold requires dataset calibration.
                            live_vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
                            live_norm = float(np.linalg.norm(live_vector))
                            for existing in manager.get_all_users():
                                existing_id = existing.get("user_id")
                                if existing_id == self.user_id:
                                    continue
                                stored = manager.get_registered_user(existing_id)
                                if not stored:
                                    continue
                                candidate = np.asarray(stored["arcface_embedding"], dtype=np.float32).reshape(-1)
                                candidate_norm = float(np.linalg.norm(candidate))
                                if live_norm > 1e-10 and candidate_norm > 1e-10:
                                    similarity = float(np.dot(live_vector, candidate) / (live_norm * candidate_norm))
                                    if similarity >= 0.92:
                                        raise ValueError(
                                            "This face is very similar to an existing biometric profile "
                                            f"({existing_id}). Enrollment was stopped to prevent a duplicate. "
                                            "Contact the BIOPAY operator if this is a legitimate profile replacement."
                                        )

                            save_method = (
                                manager.replace_user if self.replace_existing
                                else manager.register_user
                            )
                            save_method(
                                user_id=self.user_id,
                                full_name=self.full_name,
                                arcface_embedding=embedding,
                                grassmann_basis=grassmann_basis,
                                consent_given=True,
                            )
                            saved_message = (
                                "Facial profile replaced successfully."
                                if self.replace_existing
                                else f"Registration successful. {self.full_name} is now enrolled."
                            )
                            self._publish(
                                frame=display_frame,
                                state="complete",
                                message=saved_message,
                                target_pose=None,
                                counts=dict(counts),
                                total=sum(counts.values()),
                                terminal=True,
                                success=True,
                            )
                            return

                # Update the instruction shown in the preview panel.
                if state == "calibrating":
                    message = (
                        f"Look straight at the camera and hold still. "
                        f"Calibration: {len(neutral_samples)}/{CALIBRATION_FRAMES}"
                    )
                elif state == "waiting_pose":
                    target = POSES[pose_index]
                    message = (
                        f"Next: {target}. {POSE_INSTRUCTIONS[target]} "
                        "Click Start Capture when ready."
                    )
                elif state == "capturing_pose":
                    target = POSES[pose_index]
                    count = counts[target]
                    total = sum(counts.values())
                    if len(boxes) != 1 or mesh_points is None:
                        detail = "Keep exactly one face visible."
                    elif detected_pose != target:
                        detail = f"Adjust your head position: requested {target}, detected {detected_pose}."
                    elif stable_frames < STABLE_FRAMES_REQUIRED:
                        detail = "Hold this position steady..."
                    else:
                        detail = "Good. Collecting frames..."
                    message = f"{target}: {count}/{FRAMES_PER_POSE} | Overall: {total}/30. {detail}"
                elif state == "awaiting_arcface" and not want_arcface:
                    message = "Grassmann template ready. Look straight and click Capture Face Template."

                target_for_overlay = (
                    POSES[pose_index]
                    if state in ("waiting_pose", "capturing_pose") and pose_index < len(POSES)
                    else None
                )
                display_frame = _draw_pose_overlay(
                    display_frame,
                    state,
                    boxes,
                    detected_pose,
                    yaw_delta,
                    len(neutral_samples),
                    target_for_overlay,
                    counts,
                    message,
                )

                self._publish(
                    frame=display_frame,
                    state=state,
                    message=message,
                    target_pose=POSES[pose_index] if state in ("waiting_pose", "capturing_pose") and pose_index < len(POSES) else None,
                    counts=dict(counts),
                    total=sum(counts.values()),
                    terminal=False,
                    success=False,
                )

        except Exception as error:
            self._publish(
                state="error",
                message=str(error),
                terminal=True,
                success=False,
            )
        finally:
            if self.stop_event.is_set():
                self._publish(
                    state="cancelled",
                    message="Enrollment was cancelled. The camera has been released.",
                    terminal=True,
                    success=False,
                )
            if pipeline is not None:
                try:
                    pipeline.close()
                except Exception:
                    pass
