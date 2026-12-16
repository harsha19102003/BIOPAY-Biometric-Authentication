import cv2
import time
import numpy as np

from collections import deque

from src.biometric_pipeline import BiometricPipeline
from src.head_pose import HeadPoseEstimator
from src.registration_manager import RegistrationManager


# ---------------- CONFIGURATION ----------------

FRAMES_PER_POSE = 10
TOTAL_POSES = ["FRONTAL", "LEFT", "RIGHT"]

CALIBRATION_FRAMES = 30
CALIBRATION_INTERVAL = 0.15

CAPTURE_INTERVAL = 0.5
YAW_THRESHOLD = 10.0

STABLE_FRAMES_REQUIRED = 5
SMOOTHING_FRAMES = 9

POSE_INSTRUCTIONS = {
    "FRONTAL": "Look straight at the camera.",
    "LEFT": "Turn slightly towards your LEFT shoulder.",
    "RIGHT": "Turn slightly towards your RIGHT shoulder."
}



def draw_overlay_panel(frame, x, y, width, lines, padding=14, line_gap=8):
    """Draw readable multi-line text on a dark translucent panel.

    Each line is a tuple: (text, BGR color, font scale, thickness).
    Long lines are wrapped to fit the panel, preventing clipping and overlap.
    """
    height, frame_width = frame.shape[:2]
    width = max(120, min(width, frame_width - x - 12))
    font = cv2.FONT_HERSHEY_SIMPLEX
    prepared_lines = []
    max_text_width = max(80, width - (padding * 2))

    for item in lines:
        text, color, scale, thickness = item
        words = str(text).split()
        if not words:
            prepared_lines.append(("", color, scale, thickness, 0))
            continue

        current = words[0]
        for word in words[1:]:
            candidate = current + " " + word
            candidate_width = cv2.getTextSize(
                candidate, font, scale, thickness
            )[0][0]
            if candidate_width <= max_text_width:
                current = candidate
            else:
                text_height = cv2.getTextSize(
                    current, font, scale, thickness
                )[0][1]
                prepared_lines.append(
                    (current, color, scale, thickness, text_height)
                )
                current = word

        text_height = cv2.getTextSize(
            current, font, scale, thickness
        )[0][1]
        prepared_lines.append((current, color, scale, thickness, text_height))

    content_height = sum(item[4] for item in prepared_lines)
    gaps = max(0, len(prepared_lines) - 1) * line_gap
    panel_height = padding * 2 + content_height + gaps

    # Keep the panel inside the camera frame.
    if y + panel_height > height - 8:
        y = max(8, height - panel_height - 8)
    panel_height = min(panel_height, height - y - 8)

    overlay = frame.copy()
    cv2.rectangle(
        overlay, (x, y), (x + width, y + panel_height),
        (18, 25, 36), cv2.FILLED
    )
    # Use a fully opaque panel so diagnostic text drawn earlier by the pipeline cannot show through.
    cv2.addWeighted(overlay, 1.0, frame, 0.0, 0, frame)
    cv2.rectangle(
        frame, (x, y), (x + width, y + panel_height),
        (105, 125, 150), 1
    )

    text_y = y + padding
    for text, color, scale, thickness, text_height in prepared_lines:
        if text_y + text_height > y + panel_height - 3:
            break
        text_y += text_height
        # A tiny dark shadow keeps glyphs clear on every camera background.
        cv2.putText(
            frame, text, (x + padding + 1, text_y + 1), font,
            scale, (0, 0, 0), thickness + 1, cv2.LINE_AA
        )
        cv2.putText(
            frame, text, (x + padding, text_y), font,
            scale, color, thickness, cv2.LINE_AA
        )
        text_y += line_gap


def angle_difference(angle, reference):

    return (angle - reference + 180) % 360 - 180

def manage_users(registration_manager):

    while True:

        print("\n========================================")
        print("           USER MANAGEMENT")
        print("========================================")

        print("1. View all registered users")
        print("2. Search user")
        print("3. View user details")
        print("4. Edit full name")
        print("5. Change User ID")
        print("6. Delete user")
        print("0. Return to camera")

        choice = input("\nChoose an option: ").strip()

        # 1. VIEW ALL USERS
        if choice == "1":

            users = registration_manager.get_all_users()

            if not users:
                print("\nNo registered users found.")

            else:
                for user in users:
                    print("\nUser ID:", user["user_id"])
                    print("Name:", user["full_name"])
                    print("Registered:", user["created_at"])

        # 2. SEARCH USER
        elif choice == "2":

            query = input("\nEnter ID or name: ").strip()

            results = registration_manager.search_users(query)

            if not results:
                print("\nNo matching users found.")

            else:
                for user in results:
                    print("\nUser ID:", user["user_id"])
                    print("Name:", user["full_name"])
                    print("Registered:", user["created_at"])

        # 3. VIEW USER DETAILS
        elif choice == "3":

            user_id = input("\nEnter User ID: ").strip()

            user = registration_manager.get_user_details(user_id)

            if user is None:
                print("\nUser not found.")

            else:
                print("\nUSER DETAILS")
                print("User ID:", user["user_id"])
                print("Full name:", user["full_name"])
                print("Registration date:", user["created_at"])
                print("Consent:", user["consent_given"])
                print("ArcFace model:", user["arcface_model_version"])
                print("Grassmann method:", user["grassmann_method_version"])

        # 4. EDIT NAME
        elif choice == "4":

            user_id = input("\nEnter User ID: ").strip()

            if not registration_manager.user_exists(user_id):
                print("\nUser not found.")
                continue

            new_name = input("Enter new full name: ").strip()

            if registration_manager.update_full_name(user_id, new_name):
                print("\nName updated successfully.")
            else:
                print("\nName update failed.")

        # 5. CHANGE USER ID
        elif choice == "5":

            old_id = input("\nEnter current User ID: ").strip()

            if not registration_manager.user_exists(old_id):
                print("\nUser not found.")
                continue

            new_id = input("Enter new User ID: ").strip()

            if registration_manager.user_exists(new_id):
                print("\nThis User ID is already in use.")
                continue

            confirmation = input(
                "Type YES to confirm ID change: "
            ).strip()

            if confirmation == "YES":

                if registration_manager.update_user_id(old_id, new_id):
                    print("\nUser ID changed successfully.")
                    print("Biometric templates remain unchanged.")

                else:
                    print("\nID change failed.")

            else:
                print("\nID change cancelled.")

        # 6. DELETE USER
        elif choice == "6":

            user_id = input("\nEnter User ID to delete: ").strip()

            user = registration_manager.get_user_details(user_id)

            if user is None:
                print("\nUser not found.")
                continue

            print("\nUser:", user["full_name"])
            print("WARNING: Both biometric templates will be deleted.")

            confirmation = input(
                "Type DELETE to permanently delete this user: "
            ).strip()

            if confirmation == "DELETE":

                if registration_manager.delete_user(user_id):
                    print("\nUser deleted successfully.")

                else:
                    print("\nDeletion failed.")

            else:
                print("\nDeletion cancelled.")

        # 0. EXIT MENU
        elif choice == "0":

            print("\nReturning to camera...")
            break

        else:

            print("\nInvalid option. Try again.")

# ---------------- MAIN APPLICATION ----------------

def main():

    pipeline = BiometricPipeline()
    pose_estimator = HeadPoseEstimator()

    # Head-pose tracking
    yaw_history = deque(maxlen=SMOOTHING_FRAMES)

    neutral_samples = []
    neutral_yaw = None

    # Collection state
    state = "idle"

    pose_index = 0

    pose_frames = {
        pose: [] for pose in TOTAL_POSES
    }

    last_calibration_time = 0
    last_capture_time = 0

    stable_frames = 0

    # Registration session data (kept in memory only until registration succeeds)
    registration_manager = None
    registration_in_progress = False
    registration_user_id = None
    registration_full_name = None
    registration_grassmann_basis = None
    registration_embedding = None

    def reset_registration_session():
        """Clear temporary registration data without changing the app state."""
        nonlocal registration_in_progress
        nonlocal registration_user_id
        nonlocal registration_full_name
        nonlocal registration_grassmann_basis
        nonlocal registration_embedding

        registration_in_progress = False
        registration_user_id = None
        registration_full_name = None
        registration_grassmann_basis = None
        registration_embedding = None

    print("\n=================================")
    print(" BANKING BIOMETRIC AUTHENTICATION")
    print("=================================")
    print("E - Generate ArcFace embedding")
    print("G - Start guided Grassmann collection")
    print("R - Register a new user")
    print("SPACE - Start pose capture / capture ArcFace when prompted")
    print("M - Manage registered users")
    print("Q - Exit application")
    try:

        registration_manager = RegistrationManager()

                # ---------------- INFO BUTTON MOUSE CONTROL ----------------

        window_name = "Banking Biometric Authentication"

        ui_state = {
            "show_diagnostics": False,
            "info_button_rect": (0, 0, 0, 0)
        }

        def handle_mouse(event, x, y, flags, param):

            if event == cv2.EVENT_LBUTTONDOWN:

                bx, by, bw, bh = ui_state["info_button_rect"]

                if bx <= x <= bx + bw and by <= y <= by + bh:

                    ui_state["show_diagnostics"] = not ui_state["show_diagnostics"]

        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window_name, handle_mouse)

        while True:

            # 1. Read orientation-corrected camera frame
            success, frame = pipeline.read_camera()

            if not success:
                print("Unable to read camera frame.")
                break

            # 2. Process SCRFD and MediaPipe
            result = pipeline.process_frame(frame)

            display_frame = result["frame"].copy()

            boxes = result["boxes"]
            mesh_points = result["mesh_landmarks"]

            # 3. Estimate head pose
            pose = None

            if len(boxes) == 1 and mesh_points is not None:

                pose = pose_estimator.estimate(
                    frame.shape,
                    mesh_points
                )

            smoothed_yaw = None
            yaw_delta = None
            detected_pose = "UNKNOWN"

            if pose is not None:

                yaw_history.append(pose["yaw"])

                smoothed_yaw = float(
                    np.median(list(yaw_history))
                )

                # Compare with personal frontal baseline
                if neutral_yaw is not None:

                    yaw_delta = angle_difference(
                        smoothed_yaw,
                        neutral_yaw
                    )

                    if yaw_delta > YAW_THRESHOLD:
                        detected_pose = "LEFT"

                    elif yaw_delta < -YAW_THRESHOLD:
                        detected_pose = "RIGHT"

                    else:
                        detected_pose = "FRONTAL"

            # ---------------- NEUTRAL CALIBRATION ----------------

            if state == "calibrating":

                if pose is not None:

                    current_time = time.monotonic()

                    if (
                        current_time - last_calibration_time
                        >= CALIBRATION_INTERVAL
                    ):

                        neutral_samples.append(smoothed_yaw)

                        last_calibration_time = current_time

                        print(
                            f"Neutral calibration: "
                            f"{len(neutral_samples)}/"
                            f"{CALIBRATION_FRAMES}"
                        )

                if len(neutral_samples) >= CALIBRATION_FRAMES:

                    neutral_yaw = float(
                        np.median(neutral_samples)
                    )

                    state = "waiting"
                    pose_index = 0

                    yaw_history.clear()
                    stable_frames = 0

                    print("\nNeutral calibration completed!")
                    print(
                        "Personal frontal baseline:",
                        round(neutral_yaw, 2)
                    )

                    print("\nFRONTAL stage")
                    print(POSE_INSTRUCTIONS["FRONTAL"])
                    print("Press SPACE when ready.")

            # ---------------- POSE COLLECTION ----------------

            if state == "capturing":

                current_pose = TOTAL_POSES[pose_index]

                current_count = len(
                    pose_frames[current_pose]
                )

                if detected_pose == current_pose:

                    stable_frames += 1

                    current_time = time.monotonic()

                    if (
                        stable_frames >= STABLE_FRAMES_REQUIRED
                        and current_time - last_capture_time
                        >= CAPTURE_INTERVAL
                    ):

                        points = mesh_points.copy()

                        height, width = frame.shape[:2]

                        # Convert normalized landmarks to pixels
                        points[:, 0] *= width
                        points[:, 1] *= height
                        points[:, 2] *= width

                        pose_frames[current_pose].append(points)

                        last_capture_time = current_time

                        current_count += 1

                        print(
                            f"{current_pose}: "
                            f"{current_count}/{FRAMES_PER_POSE}"
                        )

                        # Complete current pose
                        if current_count >= FRAMES_PER_POSE:

                            stable_frames = 0

                            print(
                                f"\n{current_pose} collection completed!"
                            )

                            pose_index += 1

                            if pose_index >= len(TOTAL_POSES):

                                # All 30 frames collected
                                state = "processing"

                                sequence = np.concatenate(
                                    [
                                        np.asarray(pose_frames[p])
                                        for p in TOTAL_POSES
                                    ],
                                    axis=0
                                )

                                print(
                                    "\nAll 30 validated facial frames collected!"
                                )

                                print(
                                    "Sequence shape:",
                                    sequence.shape
                                )

                                try:

                                    basis = pipeline.build_grassmann_subspace(
                                        sequence
                                    )

                                    print(
                                        "\nGrassmann subspace generated!"
                                    )

                                    print("Basis shape:", basis.shape)

                                    if registration_in_progress:

                                        registration_grassmann_basis = np.asarray(
                                            basis
                                        ).copy()

                                        state = "awaiting_arcface"

                                        print("\nGrassmann template captured for registration.")
                                        print(
                                            "Look straight at the camera and press SPACE "
                                            "to capture the ArcFace template."
                                        )

                                    else:

                                        state = "complete"

                                except Exception as error:

                                    print(
                                        "Grassmann analysis failed:",
                                        error
                                    )

                                    if registration_in_progress:
                                        reset_registration_session()

                                    state = "idle"

                            else:

                                state = "waiting"

                                next_pose = TOTAL_POSES[pose_index]

                                print(f"\nNext stage: {next_pose}")
                                print(POSE_INSTRUCTIONS[next_pose])
                                print("Press SPACE when ready.")

                else:

                    # Reject frames that do not match requested pose
                    stable_frames = 0

            # ---------------- READABLE CAMERA DISPLAY ----------------

            WHITE = (245, 248, 252)
            SOFT_WHITE = (215, 225, 238)
            MINT = (125, 235, 165)
            GOLD = (70, 215, 255)
            ORANGE = (80, 165, 255)

            # Build the main instruction panel as separate lines.
            panel_lines = [
                ("BANKING BIOMETRIC AUTHENTICATION", WHITE, 0.55, 2)
            ]

            if state == "calibrating":
                panel_lines.extend([
                    ("NEUTRAL CALIBRATION", GOLD, 0.52, 2),
                    ("Look straight at the camera and hold still.", WHITE, 0.48, 1),
                    (f"Calibration progress: {len(neutral_samples)}/{CALIBRATION_FRAMES}", MINT, 0.48, 2)
                ])

            elif state == "waiting":
                current_pose = TOTAL_POSES[pose_index]
                panel_lines.extend([
                    (f"NEXT POSE: {current_pose}", GOLD, 0.52, 2),
                    (POSE_INSTRUCTIONS[current_pose], WHITE, 0.48, 1),
                    ("Press SPACE when you are ready.", MINT, 0.48, 2)
                ])

            elif state == "capturing":
                current_pose = TOTAL_POSES[pose_index]
                current_count = len(pose_frames[current_pose])
                panel_lines.append((f"CAPTURING: {current_pose}", GOLD, 0.52, 2))

                if len(boxes) != 1 or mesh_points is None:
                    panel_lines.append(("Keep exactly one face visible.", ORANGE, 0.48, 2))
                elif detected_pose != current_pose:
                    panel_lines.append((f"Please turn to your {current_pose.lower()} side.", ORANGE, 0.47, 2))
                    panel_lines.append((f"Detected position: {detected_pose}", SOFT_WHITE, 0.43, 1))
                elif stable_frames < STABLE_FRAMES_REQUIRED:
                    panel_lines.append(("Hold this head position steady...", WHITE, 0.47, 1))
                else:
                    panel_lines.append(("Good. Capturing frames...", MINT, 0.47, 2))

                total = sum(len(pose_frames[p]) for p in TOTAL_POSES)
                panel_lines.append((f"Current pose: {current_count}/{FRAMES_PER_POSE}    Overall: {total}/30", MINT, 0.45, 2))

            elif state == "processing":
                panel_lines.extend([
                    ("PROCESSING FACIAL LANDMARKS", GOLD, 0.52, 2),
                    ("Generating the Grassmann template...", WHITE, 0.47, 1)
                ])

            elif state == "awaiting_arcface":
                panel_lines.extend([
                    ("FINAL REGISTRATION STEP", GOLD, 0.52, 2),
                    ("Look straight at the camera.", WHITE, 0.48, 1),
                    ("Press SPACE to capture your face template.", MINT, 0.47, 2),
                    ("Keep exactly one face visible.", SOFT_WHITE, 0.43, 1)
                ])

            elif state == "complete":
                panel_lines.extend([
                    ("GRASSMANN COLLECTION COMPLETE", MINT, 0.52, 2),
                    ("Press G to collect again or R to register.", WHITE, 0.45, 1)
                ])

            elif state == "registered":
                panel_lines.extend([
                    ("REGISTRATION SUCCESSFUL", MINT, 0.55, 2),
                    ("Both biometric templates were saved.", WHITE, 0.47, 1)
                ])

            else:
                panel_lines.extend([
                    ("READY", MINT, 0.52, 2),
                    ("Press R to register a user or G to collect a sample.", WHITE, 0.46, 1)
                ])

            if yaw_delta is not None:
                panel_lines.append((
                    f"Head pose: {detected_pose}   |   Yaw change: {yaw_delta:+.1f} deg",
                    GOLD, 0.43, 1
                ))

            draw_overlay_panel(
                display_frame, 12, 12, 440, panel_lines,
                padding=13, line_gap=7
            )

                        # ---------------- CLICKABLE INFO BUTTON ----------------

            button_width = 132
            button_height = 36

            button_x = display_frame.shape[1] - button_width - 12
            button_y = 12

            ui_state["info_button_rect"] = (
                button_x, button_y, button_width, button_height
            )

            button_text = (
                "HIDE INFO"
                if ui_state["show_diagnostics"]
                else "SHOW INFO"
            )

            button_color = (
                (45, 115, 75)
                if ui_state["show_diagnostics"]
                else (55, 75, 100)
            )

            cv2.rectangle(
                display_frame,
                (button_x, button_y),
                (button_x + button_width, button_y + button_height),
                button_color,
                cv2.FILLED
            )

            cv2.rectangle(
                display_frame,
                (button_x, button_y),
                (button_x + button_width, button_y + button_height),
                (180, 200, 220),
                1
            )

            cv2.putText(
                display_frame,
                button_text,
                (button_x + 10, button_y + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            # ---------------- OPTIONAL CAMERA DIAGNOSTICS ----------------

            if ui_state["show_diagnostics"]:

                landmark_count = (
                    len(mesh_points)
                    if mesh_points is not None
                    else 0
                )

                BLUE = (255, 220, 80)

                diagnostic_lines = [
                    ("CAMERA DIAGNOSTICS", WHITE, 0.42, 1),
                    (f"Faces detected: {len(boxes)}", BLUE, 0.44, 1),
                    (f"MediaPipe landmarks: {landmark_count}", BLUE, 0.44, 1)
                ]

                draw_overlay_panel(
                    display_frame,
                    12,
                    display_frame.shape[0] - 165,
                    350,
                    diagnostic_lines,
                    padding=9,
                    line_gap=4
                )

            # Keep keyboard instructions in their own panel at the bottom.
            shortcut_lines = [
                ("R  Register user     M  Manage users     G  Grassmann collection", SOFT_WHITE, 0.43, 1),
                ("E  ArcFace preview     SPACE  Continue / capture     Q  Quit", WHITE, 0.43, 1)
        ]
            draw_overlay_panel(
                display_frame, 12, display_frame.shape[0] - 78, 560,
                shortcut_lines, padding=10, line_gap=5
            )

            cv2.imshow(
                window_name,
                display_frame
            )

            key = cv2.waitKey(1) & 0xFF

            # ---------------- KEYBOARD CONTROLS ----------------

            if key == ord("q"):

                print("\nClosing application...")
                break

            # M: Open User Management
            
            elif key == ord("m"):

                active_states = [
                    "calibrating",
                    "waiting",
                    "capturing",
                    "processing",
                    "awaiting_arcface"
                ]

                if state in active_states or registration_in_progress:

                    print("\nFinish the current collection first.")

                else:

                    print("\nOpening User Management...")
                    manage_users(registration_manager)

            # R: Begin a new user registration
            elif key == ord("r"):

                active_states = [
                    "calibrating",
                    "waiting",
                    "capturing",
                    "processing",
                    "awaiting_arcface"
                ]

                if state in active_states:

                    print("\nFinish or cancel the current collection before starting registration.")

                else:

                    try:
                        user_id = input("\nEnter a new User ID: ").strip()
                        full_name = input("Enter the user's full name: ").strip()
                    except EOFError:
                        print("\nRegistration cancelled: terminal input was unavailable.")
                        continue

                    if not user_id or not full_name:
                        print("User ID and full name cannot be empty. Registration not started.")
                        continue

                    try:
                        if registration_manager.user_exists(user_id):
                            print(f"User ID '{user_id}' is already registered.")
                            continue
                    except Exception as error:
                        print("Could not check the user database:", error)
                        continue

                    print("\nBIOMETRIC DATA CONSENT")
                    print(
                        "This academic prototype will store an encrypted ArcFace face "
                        "embedding and an encrypted Grassmann facial-landmark template "
                        "in a local SQLite database. Your User ID and full name are stored "
                        "as ordinary registration details and are not encrypted by this "
                        "prototype. No raw webcam images, face crops, or video are saved "
                        "by this registration workflow. The templates are used for "
                        "biometric authentication experiments. You may ask the project "
                        "operator to delete your registration."
                    )

                    try:
                        consent = input("Type YES to consent and continue: ").strip()
                    except EOFError:
                        print("\nRegistration cancelled: consent was not received.")
                        continue

                    if consent != "YES":
                        print("Consent not provided. Registration cancelled.")
                        continue

                    reset_registration_session()
                    registration_in_progress = True
                    registration_user_id = user_id
                    registration_full_name = full_name

                    neutral_samples = []
                    neutral_yaw = None
                    yaw_history.clear()
                    pose_frames = {
                        pose: [] for pose in TOTAL_POSES
                    }
                    pose_index = 0
                    stable_frames = 0
                    state = "calibrating"
                    last_calibration_time = 0

                    print("\nRegistration started for:", full_name)
                    print("Look straight at the camera and hold still.")
                    print("Collecting neutral calibration readings...")

            # E: ArcFace embedding
            elif key == ord("e"):

                if len(boxes) != 1:

                    print("Please ensure exactly one face is visible.")
                    continue

                embedding_result = pipeline.process_frame(
                    frame,
                    extract_embedding=True
                )

                embedding = embedding_result["embedding"]

                if embedding is not None:

                    print("\nFace embedding generated!")
                    print("Dimensions:", embedding.shape)
                    print(
                        "L2 norm:",
                        np.linalg.norm(embedding)
                    )
                    print("First 8 values:", embedding[:8])

            # G: Begin neutral calibration
            elif key == ord("g"):

                if state in [
                    "calibrating",
                    "waiting",
                    "capturing",
                    "processing",
                    "awaiting_arcface"
                ]:

                    print("Current collection is already active.")

                else:

                    # G starts a standalone Grassmann collection, not registration.
                    reset_registration_session()

                    neutral_samples = []
                    neutral_yaw = None

                    yaw_history.clear()

                    pose_frames = {
                        pose: [] for pose in TOTAL_POSES
                    }

                    pose_index = 0
                    stable_frames = 0

                    state = "calibrating"
                    last_calibration_time = 0

                    print("\nGrassmann collection started!")
                    print(
                        "Look straight at the camera "
                        "and hold still."
                    )
                    print(
                        "Collecting neutral calibration readings..."
                    )

            # SPACE: Begin requested pose capture
            elif key == 32 and state == "waiting":

                current_pose = TOTAL_POSES[pose_index]

                state = "capturing"

                stable_frames = 0
                last_capture_time = time.monotonic()

                print(
                    f"\nWaiting for valid {current_pose} head position..."
                )

                print(
                    "Frames will only be accepted when the "
                    "head pose is correctly detected."
                )

            # SPACE: Capture ArcFace template after Grassmann collection
            elif key == 32 and state == "awaiting_arcface":

                if not registration_in_progress or registration_grassmann_basis is None:
                    print("Registration data is incomplete. Please start registration again.")
                    reset_registration_session()
                    state = "idle"
                    continue

                if len(boxes) != 1:
                    print("Please ensure exactly one face is visible, then press SPACE again.")
                    continue

                try:
                    embedding_result = pipeline.process_frame(
                        frame,
                        extract_embedding=True
                    )

                    if len(embedding_result["boxes"]) != 1:
                        print("Exactly one face must remain visible. Please try again.")
                        continue

                    registration_embedding = embedding_result["embedding"]

                except Exception as error:
                    print("ArcFace extraction failed. Please try again:", error)
                    continue

                if registration_embedding is None:
                    print("ArcFace embedding was not generated. Keep one face visible and try again.")
                    continue

                try:
                    registration_manager.register_user(
                        user_id=registration_user_id,
                        full_name=registration_full_name,
                        arcface_embedding=registration_embedding,
                        grassmann_basis=registration_grassmann_basis,
                        consent_given=True
                    )

                except Exception as error:
                    print("\nRegistration could not be completed:", error)
                    print("No successful registration was recorded.")
                    reset_registration_session()
                    state = "idle"
                    continue

                print("\n========================================")
                print("USER REGISTERED SUCCESSFULLY")
                print("User ID:", registration_user_id)
                print("Name:", registration_full_name)
                print("Both biometric templates were saved to the encrypted database.")
                print("========================================")

                reset_registration_session()
                state = "registered"

    finally:

        pipeline.close()
        cv2.destroyAllWindows()

        print("Application terminated successfully.")


if __name__ == "__main__":
    main()
