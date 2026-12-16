"""Standalone frontal-only biometric authentication self-test for BIOPAY.

Reuses AuthenticationWorker from src/gui_authentication.py with a non-payment
sentinel transaction_context. Never calls send_money(), never modifies wallets
or biometric templates, and discards the returned authorization result.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from src.gui_authentication import AuthenticationWorker
from src.registration_manager import RegistrationManager

BIOMETRIC_TEST_CONTEXT = "BIOPAY_STANDALONE_BIOMETRIC_TEST"
WINDOW_TITLE = "BIOPAY | Standalone Biometric Authentication Test"
APP_DB = Path(__file__).resolve().parent / "database" / "biopay_app.db"


def _load_enrolled_app_accounts(enrolled_ids: set[str]) -> list[dict]:
    """Read active biometric-enrolled accounts from biopay_app.db in read-only mode."""
    if not APP_DB.exists():
        return []
    uri = f"file:{APP_DB.as_posix()}?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=5)) as con:
            con.row_factory = sqlite3.Row
            rows = con.execute(
                """
                SELECT bio_id, full_name, email, biometric_registered,
                       biometric_link_verified, account_status, last_login_at
                FROM accounts
                WHERE biometric_registered = 1
                  AND biometric_link_verified = 1
                  AND account_status = 'ACTIVE'
                ORDER BY (last_login_at IS NULL) ASC, last_login_at DESC, created_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows if r["bio_id"] in enrolled_ids]
    except sqlite3.Error:
        return []


def resolve_enrolled_user(requested_user_id: str | None = None) -> dict:
    """Identify the enrolled biometric profile to test without modifying any data."""
    registration = RegistrationManager()
    enrolled_users = registration.get_all_users()
    if not enrolled_users:
        raise RuntimeError(
            "No enrolled biometric profiles were found in database/biometric.db. "
            "Enroll a face profile first before running this test."
        )

    users_by_id = {u["user_id"]: u for u in enrolled_users}

    if requested_user_id:
        user_id = requested_user_id.strip()
        if user_id not in users_by_id:
            available = ", ".join(u["user_id"] for u in enrolled_users)
            raise ValueError(
                f"Enrolled biometric profile '{user_id}' was not found. "
                f"Available enrolled IDs: {available}"
            )
        return users_by_id[user_id]

    app_accounts = _load_enrolled_app_accounts(set(users_by_id))
    if len(app_accounts) == 1:
        selected_id = app_accounts[0]["bio_id"]
        if len(enrolled_users) > 1:
            print(
                f"Using active enrolled BIOPAY account: {selected_id} "
                f"(pass --user-id to test another enrolled profile)."
            )
        return users_by_id[selected_id]

    if len(enrolled_users) == 1:
        return enrolled_users[0]

    candidates = (
        [users_by_id[a["bio_id"]] for a in app_accounts]
        if len(app_accounts) > 1
        else enrolled_users
    )

    print("\nMultiple enrolled biometric profiles found:")
    for idx, user in enumerate(candidates, start=1):
        print(f"  [{idx}] {user['user_id']} - {user['full_name']} (created {user['created_at'][:19]})")

    if not sys.stdin.isatty():
        print(f"Non-interactive terminal; defaulting to most recent: {candidates[0]['user_id']}")
        return candidates[0]

    choice = input(f"Select profile [1-{len(candidates)}] (Enter for 1): ").strip()
    if not choice:
        return candidates[0]
    try:
        index = int(choice)
        if 1 <= index <= len(candidates):
            return candidates[index - 1]
    except ValueError:
        pass
    raise ValueError("Invalid profile selection.")


def _make_status_canvas(message: str, width: int = 720, height: int = 440) -> np.ndarray:
    """Create a dark status frame while the camera initializes."""
    canvas = np.full((height, width, 3), (18, 22, 18), dtype=np.uint8)
    cv2.putText(
        canvas,
        "BIOPAY | STANDALONE BIOMETRIC AUTH TEST",
        (28, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (80, 255, 197),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        message[:68],
        (28, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (235, 240, 230),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "NO PAYMENT | Press Q or ESC to cancel",
        (28, height - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (160, 170, 160),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _annotate_test_banner(frame: np.ndarray, frontal_count: int) -> np.ndarray:
    """Add a clear non-payment test banner onto a copy of the worker frame."""
    display = frame.copy()
    h = display.shape[0]
    banner_text = (
        f"BIOMETRIC TEST ONLY (NO PAYMENT) | Frontal frames: {frontal_count} | Q/ESC: Cancel"
    )
    cv2.rectangle(display, (0, h - 32), (display.shape[1], h), (16, 20, 16), -1)
    cv2.putText(
        display,
        banner_text,
        (12, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (80, 255, 197),
        1,
        cv2.LINE_AA,
    )
    return display


def _print_result(result: dict) -> None:
    """Display only the fields actually exposed by AuthenticationManager.authenticate()."""
    print("\n================ BIOMETRIC AUTHENTICATION RESULT ================")
    if "arcface_similarity" in result or "arcface_threshold" in result:
        sim = result.get("arcface_similarity")
        thr = result.get("arcface_threshold")
        passed = result.get("arcface_pass")
        sim_str = f"{sim:.4f}" if isinstance(sim, (int, float)) else "N/A"
        thr_str = f"{thr:.2f}" if isinstance(thr, (int, float)) else "N/A"
        pass_str = "PASS" if passed is True else "FAIL" if passed is False else "N/A"
        print(f"ArcFace   : similarity={sim_str} | threshold={thr_str} | {pass_str}")

    if "grassmann_similarity" in result or "grassmann_threshold" in result:
        sim = result.get("grassmann_similarity")
        thr = result.get("grassmann_threshold")
        passed = result.get("grassmann_pass")
        sim_str = f"{sim:.4f}" if isinstance(sim, (int, float)) else "N/A"
        thr_str = f"{thr:.2f}" if isinstance(thr, (int, float)) else "N/A"
        pass_str = "PASS" if passed is True else "FAIL" if passed is False else "N/A"
        print(f"Grassmann : similarity={sim_str} | threshold={thr_str} | {pass_str}")

    verified = bool(result.get("authenticated"))
    print(f"Outcome   : {'IDENTITY VERIFIED' if verified else 'IDENTITY NOT VERIFIED'}")
    if not verified:
        failed_checks = []
        if result.get("arcface_pass") is False:
            failed_checks.append("ArcFace")
        if result.get("grassmann_pass") is False:
            failed_checks.append("Grassmann")
        if failed_checks:
            print(f"Failed    : {' and '.join(failed_checks)} check(s) below threshold")

    if result.get("thresholds_calibrated") is False:
        print(
            "Notice    : Thresholds are uncalibrated development defaults "
            "(thresholds_calibrated=False)."
        )
    print("Safety    : Result discarded. No payment, balance, or template was modified.")
    print("=================================================================\n")


def run_biometric_test(user_id: str, full_name: str) -> int:
    """Run frontal-only AuthenticationWorker and clean up camera/worker safely."""
    print("\nStarting standalone frontal-only biometric authentication test...")
    print(f"Target Profile : {full_name} ({user_id})")
    print("Mode           : Safe test only (no payment, no template changes)")
    print("Controls       : Press 'q' or ESC in the camera window to cancel.\n")

    worker = AuthenticationWorker(
        user_id=user_id,
        transaction_context=BIOMETRIC_TEST_CONTEXT,
    )
    worker.start()

    last_status_key = None
    cancelled_by_user = False

    try:
        while True:
            snap = worker.get_snapshot()
            state = snap.get("state")
            message = snap.get("message", "")
            counts = snap.get("counts", {})
            frontal_count = int(counts.get("FRONTAL", 0))
            terminal = bool(snap.get("terminal"))

            status_key = (state, frontal_count, message)
            if status_key != last_status_key:
                print(f"[{state}] (frontal={frontal_count}) {message}")
                last_status_key = status_key

            frame = snap.get("frame")
            if frame is not None:
                display = _annotate_test_banner(frame, frontal_count)
            else:
                display = _make_status_canvas(message or "Initializing camera...")

            cv2.imshow(WINDOW_TITLE, display)
            key = cv2.waitKey(30) & 0xFF

            window_closed = False
            try:
                if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    window_closed = True
            except cv2.error:
                window_closed = True

            if (key in (ord("q"), ord("Q"), 27) or window_closed) and not cancelled_by_user:
                print("Cancelling biometric test...")
                cancelled_by_user = True
                worker.cancel()

            if terminal:
                result = snap.get("result")
                if state in ("complete", "rejected") and isinstance(result, dict):
                    _print_result(result)
                    result = None  # Discard authorization payload immediately.
                    # Briefly hold the terminal frame so the user can see the outcome overlay.
                    end_wait = time.monotonic() + 1.5
                    while time.monotonic() < end_wait:
                        if (cv2.waitKey(30) & 0xFF) in (ord("q"), ord("Q"), 27):
                            break
                    return 0 if state == "complete" else 2
                if state == "cancelled" or cancelled_by_user:
                    print("\nBiometric test cancelled. Camera released.")
                    return 130
                print(f"\nAuthentication error: {message or 'Unknown error.'}")
                return 1

            if not worker.is_alive() and not terminal:
                print("\nWorker stopped unexpectedly before reporting a terminal state.")
                return 1

    except KeyboardInterrupt:
        print("\nInterrupted by user. Cancelling biometric test...")
        worker.cancel()
        return 130
    finally:
        if worker.is_alive():
            worker.cancel()
            worker.join(timeout=5.0)
        cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a safe standalone frontal-only BIOPAY facial authentication test."
    )
    parser.add_argument(
        "--user-id",
        dest="user_id",
        default=None,
        help="Optional enrolled user_id / BIOPAY ID to test.",
    )
    args = parser.parse_args()

    try:
        user = resolve_enrolled_user(args.user_id)
    except Exception as error:
        print(f"Cannot run biometric test: {error}")
        return 1

    return run_biometric_test(user["user_id"], user["full_name"])


if __name__ == "__main__":
    raise SystemExit(main())
