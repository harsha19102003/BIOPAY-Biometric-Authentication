"""BIOPAY desktop prototype - account-first, biometric-authenticated demo payments."""
import uuid
from decimal import Decimal, InvalidOperation

import customtkinter as ctk
import cv2
from PIL import Image
from tkinter import messagebox

from src.account_manager import AccountManager
from src.gui_registration import RegistrationWorker
from src.gui_authentication import AuthenticationWorker
from src.registration_manager import RegistrationManager
from src.qr_scanner import QRScannerWorker

BG = "#101110"
SIDEBAR = "#151815"
CARD = "#1B1F1A"
CARD_ALT = "#20271D"
CARD_HOVER = "#293126"
ACCENT = "#C5FF50"
ACCENT_HOVER = "#D5FF82"
ACCENT_DARK = "#29351F"
TEXT = "#F2F4EF"
MUTED = "#92998D"
BORDER = "#30372C"
RED = "#FF827A"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("green")


class BioPayApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("BIOPAY | Facial Biometric Payment System")
        self.geometry("1320x850")
        self.minsize(1080, 720)
        self.configure(fg_color=BG)

        self.account_manager = AccountManager()
        self.session = None
        self.profile = None
        self.nav_buttons = {}
        self.worker = None
        self.worker_kind = None
        self.worker_poll_job = None
        self.qr_worker = None
        self.qr_poll_job = None
        self.current_preview_image = None
        self.pending_payment = None
        self.selected_recipient = None
        self.payment_method = "mobile"
        self.reenrollment_mode = False
        self._build_root()
        self.show_login()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_root(self):
        self.root_frame = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        self.root_frame.pack(fill="both", expand=True)

    def clear_root(self):
        for widget in self.root_frame.winfo_children():
            widget.destroy()

    def _entry(self, parent, placeholder, show=None):
        return ctk.CTkEntry(
            parent, height=43, corner_radius=9, placeholder_text=placeholder,
            fg_color="#121510", border_color=BORDER, text_color=TEXT,
            placeholder_text_color="#6E7669", show=show
        )

    def _button(self, parent, text, command, primary=True, width=None):
        # CustomTkinter expects a numeric width; omit it when using its default.
        button_options = {
            "text": text,
            "command": command,
            "height": 43,
            "corner_radius": 9,
            "fg_color": ACCENT if primary else "transparent",
            "hover_color": ACCENT_HOVER if primary else CARD_HOVER,
            "text_color": "#11150C" if primary else TEXT,
            "border_width": 0 if primary else 1,
            "border_color": BORDER,
            "font": ("Arial", 12, "bold" if primary else "normal"),
        }
        if width is not None:
            button_options["width"] = width
        return ctk.CTkButton(parent, **button_options)

    def _header(self, parent, title, subtitle):
        ctk.CTkLabel(parent, text=title, font=("Arial", 30, "bold"), text_color=TEXT).pack(anchor="w", padx=40, pady=(32, 4))
        ctk.CTkLabel(parent, text=subtitle, font=("Arial", 13), text_color=MUTED).pack(anchor="w", padx=40)

    # ---------------- ACCOUNT ACCESS ----------------
    def show_login(self, notice=""):
        self.clear_root()
        outer = ctk.CTkFrame(self.root_frame, fg_color=BG)
        outer.pack(fill="both", expand=True)
        ctk.CTkLabel(outer, text="BIOPAY.", font=("Arial", 42, "bold"), text_color=ACCENT).pack(pady=(70, 4))
        ctk.CTkLabel(outer, text="YOUR FACE. YOUR PAYMENT.", font=("Arial", 10, "bold"), text_color=MUTED).pack(pady=(0, 22))

        card = ctk.CTkFrame(outer, width=440, fg_color=CARD, corner_radius=18, border_width=1, border_color=BORDER)
        card.pack(pady=10, padx=20)
        card.pack_propagate(False)
        card.configure(height=420)
        ctk.CTkLabel(card, text="Welcome back", font=("Arial", 25, "bold"), text_color=TEXT).pack(anchor="w", padx=32, pady=(28, 4))
        ctk.CTkLabel(card, text="Sign in to your BIOPAY account.", font=("Arial", 12), text_color=MUTED).pack(anchor="w", padx=32, pady=(0, 20))
        self.login_email = self._entry(card, "Email address")
        self.login_email.pack(fill="x", padx=32, pady=7)
        if getattr(self, "prefill_login_email", ""):
            self.login_email.insert(0, self.prefill_login_email)
            self.prefill_login_email = ""
        self.login_password = self._entry(card, "Password", show="●")
        self.login_password.pack(fill="x", padx=32, pady=7)
        self._button(card, "SIGN IN", self.handle_login).pack(fill="x", padx=32, pady=(15, 9))
        self._button(card, "CREATE NEW ACCOUNT", self.show_signup, primary=False).pack(fill="x", padx=32, pady=4)
        self._button(card, "Forgot password?", self.handle_forgot_password, primary=False).pack(anchor="e", padx=32, pady=(9, 0))
        ctk.CTkLabel(outer, text=f"AUTH MODE: {self.account_manager.auth_mode.upper()}", font=("Arial", 9, "bold"), text_color=MUTED).pack(pady=(18, 3))
        ctk.CTkLabel(outer, text="Academic demonstration only · No real UPI or bank transfers", font=("Arial", 9), text_color="#697166").pack()
        if notice:
            ctk.CTkLabel(outer, text=notice, text_color=ACCENT, font=("Arial", 11)).pack(pady=8)

    def show_signup(self):
        self.clear_root()
        outer = ctk.CTkFrame(self.root_frame, fg_color=BG)
        outer.pack(fill="both", expand=True)
        ctk.CTkLabel(outer, text="BIOPAY.", font=("Arial", 38, "bold"), text_color=ACCENT).pack(pady=(25, 3))
        ctk.CTkLabel(outer, text="CREATE YOUR ACCOUNT", font=("Arial", 10, "bold"), text_color=MUTED).pack(pady=(0, 10))
        card = ctk.CTkFrame(outer, width=500, fg_color=CARD, corner_radius=18, border_width=1, border_color=BORDER)
        card.pack(pady=8, padx=20)
        card.pack_propagate(False)
        card.configure(height=640)
        ctk.CTkLabel(card, text="Let's get you started", font=("Arial", 24, "bold"), text_color=TEXT).pack(anchor="w", padx=30, pady=(23, 4))
        ctk.CTkLabel(card, text="Your BIOPAY ID will be generated automatically.", font=("Arial", 11), text_color=MUTED).pack(anchor="w", padx=30, pady=(0, 12))
        self.signup_name = self._entry(card, "Full name")
        self.signup_name.pack(fill="x", padx=30, pady=6)
        self.signup_email = self._entry(card, "Email address")
        self.signup_email.pack(fill="x", padx=30, pady=6)
        self.signup_password = self._entry(card, "Password (minimum 8 characters)", show="●")
        self.signup_password.pack(fill="x", padx=30, pady=6)
        self.signup_confirm = self._entry(card, "Confirm password", show="●")
        self.signup_confirm.pack(fill="x", padx=30, pady=6)
        ctk.CTkLabel(card, text="ALREADY ENROLLED IN THE OLD BIOPAY DEMO?", font=("Arial", 10, "bold"), text_color=ACCENT).pack(anchor="w", padx=30, pady=(13, 4))
        self.signup_existing_id = self._entry(card, "Existing biometric User ID (optional)")
        self.signup_existing_id.pack(fill="x", padx=30, pady=5)
        ctk.CTkLabel(card, text="Leave blank for a new BIOPAY ID. Enter your exact old biometric ID only to link an existing profile.", wraplength=420, justify="left", font=("Arial", 10), text_color=MUTED).pack(anchor="w", padx=30, pady=(0, 10))
        self.signup_consent = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(card, text="I agree to the BIOPAY demo terms and privacy notice.", variable=self.signup_consent, text_color=TEXT, fg_color=ACCENT_DARK, hover_color=ACCENT_HOVER).pack(anchor="w", padx=30, pady=(3, 10))
        self._button(card, "CREATE ACCOUNT", self.handle_signup).pack(fill="x", padx=30, pady=(7, 8))
        self._button(card, "BACK TO SIGN IN", self.show_login, primary=False).pack(fill="x", padx=30, pady=(0, 17))

    def handle_login(self):
        email = self.login_email.get().strip()
        password = self.login_password.get()
        try:
            result = self.account_manager.login(email, password)
            self._complete_login(result)
        except Exception as error:
            if self.account_manager.firebase and "EMAIL_NOT_VERIFIED" in str(error):
                self.show_verify_email(
                    email=email,
                    password=password,
                    bio_id="",
                    notice="Your email is not verified yet. Open the verification email sent during sign-up."
                )
                return
            messagebox.showerror("Sign in failed", str(error))

    def _complete_login(self, result):
        self.session = result["session"]
        self.profile = result["profile"]
        self._reconcile_biometric_flag()
        self.show_shell()

    def show_verify_email(self, email, password, bio_id="", notice=""):
        """One-time signup verification screen; resend is only available here."""
        self.pending_verification_email = email.strip().lower()
        self.pending_verification_password = password
        self.prefill_login_email = self.pending_verification_email

        self.clear_root()
        outer = ctk.CTkFrame(self.root_frame, fg_color=BG)
        outer.pack(fill="both", expand=True)
        ctk.CTkLabel(outer, text="BIOPAY.", font=("Arial", 40, "bold"), text_color=ACCENT).pack(pady=(55, 5))

        card = ctk.CTkFrame(outer, width=620, fg_color=CARD, corner_radius=18, border_width=1, border_color=BORDER)
        card.pack(pady=18, padx=20)
        card.pack_propagate(False)
        card.configure(height=440)
        ctk.CTkLabel(card, text="VERIFY YOUR EMAIL", font=("Arial", 24, "bold"), text_color=ACCENT).pack(anchor="w", padx=30, pady=(28, 12))
        if bio_id:
            ctk.CTkLabel(card, text=f"BIOPAY ID  ·  {bio_id}", font=("Arial", 11, "bold"), text_color=TEXT).pack(anchor="w", padx=30, pady=(0, 14))
        ctk.CTkLabel(
            card,
            text=(
                f"We sent a verification email to {self.pending_verification_email}.\n\n"
                "Open that email and click the button labelled Verify Email. "
                "After that, return to BIOPAY and sign in with your email and password.\n\n"
                "You only need to verify this email once. You do not need an email-link login."
            ),
            font=("Arial", 12), text_color=TEXT, wraplength=550, justify="left"
        ).pack(anchor="w", padx=30, pady=(0, 20))
        self.verify_status = ctk.CTkLabel(card, text=notice, font=("Arial", 10), text_color=MUTED, wraplength=550, justify="left")
        self.verify_status.pack(anchor="w", padx=30, pady=(0, 10))

        resend = self._button(card, "RESEND VERIFICATION EMAIL", self.handle_resend_verification, primary=False)
        resend.pack(fill="x", padx=30, pady=(5, 8))
        self._button(card, "BACK TO SIGN IN", self.return_to_login, primary=True).pack(fill="x", padx=30, pady=(0, 20))
        ctk.CTkLabel(outer, text="BIOPAY account setup · Email verification is required only once", font=("Arial", 9), text_color=MUTED).pack(pady=4)

    def handle_resend_verification(self):
        try:
            self.account_manager.resend_verification_email(
                self.pending_verification_email,
                self.pending_verification_password
            )
            self.verify_status.configure(
                text="A new verification email has been sent. Use the newest email only.",
                text_color=ACCENT
            )
        except Exception as error:
            self.verify_status.configure(text=str(error), text_color=RED)

    def return_to_login(self):
        email = getattr(self, "pending_verification_email", "")
        self.pending_verification_password = ""
        self.prefill_login_email = email
        self.show_login("After verifying your email, sign in with your password.")

    def handle_signup(self):
        if self.signup_password.get() != self.signup_confirm.get():
            messagebox.showwarning("Password mismatch", "The passwords do not match.")
            return
        if not self.signup_consent.get():
            messagebox.showwarning("Consent required", "Please accept the demo terms to create an account.")
            return
        full_name = self.signup_name.get().strip()
        email = self.signup_email.get().strip().lower()
        password = self.signup_password.get()
        try:
            profile = self.account_manager.create_account(
                full_name, email, password, self.signup_existing_id.get()
            )
            if self.account_manager.firebase:
                notice = profile.get("warning") or ""
                if not profile.get("verification_sent"):
                    notice = (notice + "\n" if notice else "") + "The first verification email could not be confirmed as sent. Use Resend Verification below."
                self.show_verify_email(
                    email=email,
                    password=password,
                    bio_id=profile.get("bio_id", ""),
                    notice=notice
                )
            else:
                messagebox.showinfo(
                    "BIOPAY account created",
                    f"Your BIOPAY ID: {profile['bio_id']}\n\n{profile.get('message', 'Account created.')}"
                )
                self.prefill_login_email = email
                self.show_login("Account created. Sign in to continue.")
        except Exception as error:
            messagebox.showerror("Could not create account", str(error))

    def handle_forgot_password(self):
        email = self.login_email.get().strip()
        if not email:
            messagebox.showinfo("Password reset", "Enter your email address first.")
            return
        try:
            if self.account_manager.firebase:
                self.account_manager.firebase.send_password_reset(email)
                messagebox.showinfo("Password reset", "If this email belongs to a BIOPAY account, Firebase will send a password-reset email. Open it to choose a new password, then return here to sign in.")
            else:
                messagebox.showinfo("Local demo mode", "Firebase is not configured. Sign in and use Profile & Security to change your local demo password.")
        except Exception as error:
            messagebox.showerror("Password reset failed", str(error))

    def _reconcile_biometric_flag(self):
        try:
            registration = RegistrationManager()
            has_template = registration.user_exists(self.profile["bio_id"])
            if has_template and not self.profile.get("biometric_registered"):
                self.account_manager.mark_biometric_registered(self.profile["firebase_uid"], True, self.session.get("id_token"))
            elif not has_template and self.profile.get("biometric_registered"):
                self.account_manager.mark_biometric_registered(self.profile["firebase_uid"], False, self.session.get("id_token"))
            self.profile = self.account_manager.get_profile(self.profile["firebase_uid"])
        except Exception:
            pass

    # ---------------- SIGNED-IN SHELL ----------------
    def show_shell(self):
        if (self.worker and self.worker.is_alive()) or (self.qr_worker and self.qr_worker.is_alive()):
            messagebox.showwarning("Camera is active", "Finish or cancel the current camera operation first.")
            return
        self.clear_root()
        self.sidebar = ctk.CTkFrame(self.root_frame, width=245, corner_radius=0, fg_color=SIDEBAR)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)
        ctk.CTkLabel(self.sidebar, text="BIOPAY.", font=("Arial", 30, "bold"), text_color=ACCENT).pack(anchor="w", padx=24, pady=(32, 2))
        ctk.CTkLabel(self.sidebar, text="FACIAL PAYMENT SECURITY", font=("Arial", 9, "bold"), text_color=MUTED).pack(anchor="w", padx=26, pady=(0, 27))
        ctk.CTkLabel(self.sidebar, text=f"{self.profile['full_name']}", font=("Arial", 13, "bold"), text_color=TEXT).pack(anchor="w", padx=25, pady=(0, 2))
        ctk.CTkLabel(self.sidebar, text=self.profile["bio_id"], font=("Arial", 10), text_color=ACCENT).pack(anchor="w", padx=25, pady=(0, 25))
        self.nav_buttons = {}
        self._add_nav("Home", "⌂", self.show_dashboard)
        self._add_nav("Send Money", "↗", self.show_payment)
        self._add_nav("Receive Money", "▣", self.show_receive)
        self._add_nav("Transactions", "▤", self.show_history)
        if self.profile.get("biometric_registered") and not self.profile.get("biometric_link_verified", 1):
            self._add_nav("Verify Linked Face", "◎", self.show_enrollment)
        elif self.profile.get("biometric_registered"):
            self._add_nav("Face Profile", "◎", self.show_enrollment)
        else:
            self._add_nav("Enroll Face", "◎", self.show_enrollment)
        self._add_nav("Profile & Security", "⚙", self.show_profile)
        ctk.CTkFrame(self.sidebar, fg_color="transparent").pack(expand=True)
        ctk.CTkLabel(self.sidebar, text="●  DEMO SYSTEM ONLINE", font=("Arial", 9, "bold"), text_color=ACCENT).pack(anchor="w", padx=25, pady=(0, 6))
        self._add_nav("Log out", "⇥", self.logout)
        ctk.CTkLabel(self.sidebar, text="NO REAL MONEY TRANSFERRED", font=("Arial", 8), text_color=MUTED).pack(anchor="w", padx=25, pady=(14, 22))
        self.main_area = ctk.CTkFrame(self.root_frame, corner_radius=0, fg_color=BG)
        self.main_area.pack(side="right", fill="both", expand=True)
        self.show_dashboard()

    def _add_nav(self, name, symbol, command):
        button = ctk.CTkButton(self.sidebar, text=f"  {symbol}    {name}", height=45, corner_radius=9,
                               anchor="w", fg_color="transparent", hover_color=CARD_HOVER,
                               text_color=MUTED, font=("Arial", 12), command=command)
        button.pack(fill="x", padx=13, pady=3)
        self.nav_buttons[name] = button

    def _active_nav(self, selected):
        for name, button in self.nav_buttons.items():
            button.configure(fg_color=ACCENT_DARK if name == selected else "transparent",
                             text_color=ACCENT if name == selected else MUTED,
                             font=("Arial", 12, "bold" if name == selected else "normal"))

    def _clear_page(self, nav=None):
        if (self.worker and self.worker.is_alive()) or (self.qr_worker and self.qr_worker.is_alive()):
            messagebox.showwarning("Camera is active", "Finish or cancel the current camera operation first.")
            return False
        for widget in self.main_area.winfo_children():
            widget.destroy()
        if nav:
            self._active_nav(nav)
        return True

    def _card(self, parent, title, value, subtitle=""):
        box = ctk.CTkFrame(parent, fg_color=CARD, corner_radius=14, border_width=1, border_color=BORDER)
        box.pack(side="left", fill="both", expand=True, padx=7)
        ctk.CTkLabel(box, text=title.upper(), font=("Arial", 9, "bold"), text_color=MUTED).pack(anchor="w", padx=17, pady=(17, 7))
        ctk.CTkLabel(box, text=value, font=("Arial", 19, "bold"), text_color=TEXT).pack(anchor="w", padx=17)
        if subtitle:
            ctk.CTkLabel(box, text=subtitle, font=("Arial", 9), text_color=ACCENT).pack(anchor="w", padx=17, pady=(5, 15))
        else:
            ctk.CTkFrame(box, height=15, fg_color="transparent").pack()
        return box

    def _money(self, paise):
        return f"₹{int(paise) / 100:,.2f}"

    # ---------------- HOME ----------------
    def show_dashboard(self):
        if not self._clear_page("Home"):
            return
        self._header(self.main_area, f"Hello, {self.profile['full_name'].split()[0]}", "Your BIOPAY payment dashboard.")
        wrap = ctk.CTkFrame(self.main_area, fg_color="transparent")
        wrap.pack(fill="x", padx=32, pady=23)
        balance = self.account_manager.get_wallet_balance(self.profile["bio_id"])
        card = ctk.CTkFrame(wrap, fg_color=CARD_ALT, corner_radius=18, border_width=1, border_color="#39462F")
        card.pack(fill="x", pady=(0, 17))
        ctk.CTkLabel(card, text="DEMO WALLET BALANCE", font=("Arial", 10, "bold"), text_color=ACCENT).pack(anchor="w", padx=25, pady=(21, 5))
        ctk.CTkLabel(card, text=self._money(balance), font=("Arial", 33, "bold"), text_color=TEXT).pack(anchor="w", padx=25)
        ctk.CTkLabel(card, text=f"BIOPAY ID  ·  {self.profile['bio_id']}     |     Simulated funds only", font=("Arial", 10), text_color=MUTED).pack(anchor="w", padx=25, pady=(6, 20))
        cards = ctk.CTkFrame(wrap, fg_color="transparent")
        cards.pack(fill="x")
        self._card(cards, "Account status", self.profile["account_status"], "ACTIVE ACCOUNT")
        if self.profile.get("biometric_registered") and self.profile.get("biometric_link_verified", 1):
            face_status, face_note = "Enrolled", "ARCFACE + GRASSMANN"
        elif self.profile.get("biometric_registered"):
            face_status, face_note = "Link pending", "VERIFY EXISTING FACE"
        else:
            face_status, face_note = "Not enrolled", "ENROLL TO AUTHORIZE PAYMENTS"
        self._card(cards, "Face profile", face_status, face_note)
        recent = ctk.CTkFrame(self.main_area, fg_color=CARD, corner_radius=14, border_width=1, border_color=BORDER)
        recent.pack(fill="both", expand=True, padx=39, pady=(2, 24))
        head = ctk.CTkFrame(recent, fg_color="transparent")
        head.pack(fill="x", padx=18, pady=(15, 8))
        ctk.CTkLabel(head, text="RECENT TRANSACTIONS", font=("Arial", 11, "bold"), text_color=MUTED).pack(side="left")
        self._button(head, "VIEW ALL", self.show_history, primary=False, width=95).pack(side="right")
        self._render_transactions(recent, self.account_manager.get_transactions(self.profile["bio_id"], 5), compact=True)
        ctk.CTkLabel(self.main_area, text="BIOPAY academic prototype · No real bank account or UPI network connected", font=("Arial", 9), text_color="#697166").pack(anchor="w", padx=40, pady=(0, 11))

    # ---------------- FACE ENROLLMENT ----------------
    def show_enrollment(self):
        linked_pending = bool(self.profile.get("biometric_registered")) and not bool(self.profile.get("biometric_link_verified", 1))
        already_enrolled = bool(self.profile.get("biometric_registered")) and not linked_pending
        nav = "Verify Linked Face" if linked_pending else "Face Profile" if already_enrolled else "Enroll Face"
        if not self._clear_page(nav):
            return

        if linked_pending:
            title = "Verify Existing Face Profile"
            subtitle = "Confirm ownership of your previously enrolled biometric profile."
        elif already_enrolled and not self.reenrollment_mode:
            title = "Your Facial Profile"
            subtitle = "One active facial profile is linked to this BIOPAY account."
        elif self.reenrollment_mode:
            title = "Replace Facial Profile"
            subtitle = "The current profile stays active until the new enrollment completes successfully."
        else:
            title = "Facial Biometric Enrollment"
            subtitle = "Create one active facial profile for this BIOPAY account."
        self._header(self.main_area, title, subtitle)

        body = ctk.CTkFrame(self.main_area, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=30, pady=20)
        left = ctk.CTkFrame(body, width=340, fg_color=CARD, corner_radius=15, border_width=1, border_color=BORDER)
        left.pack(side="left", fill="y", padx=(0, 13))
        left.pack_propagate(False)
        ctk.CTkLabel(left, text="ACCOUNT PROFILE", font=("Arial", 10, "bold"), text_color=ACCENT).pack(anchor="w", padx=20, pady=(20, 10))
        for label, value in (("FULL NAME", self.profile["full_name"]), ("BIOPAY ID", self.profile["bio_id"]), ("EMAIL", self.profile["email"])):
            ctk.CTkLabel(left, text=label, font=("Arial", 9, "bold"), text_color=MUTED).pack(anchor="w", padx=20, pady=(7, 2))
            ctk.CTkLabel(left, text=value, font=("Arial", 12), text_color=TEXT).pack(anchor="w", padx=20)
        ctk.CTkFrame(left, height=1, fg_color=BORDER).pack(fill="x", padx=20, pady=16)

        if linked_pending:
            steps = ["01  Start camera verification", "02  Complete neutral calibration", "03  Follow frontal / left / right guidance", "04  Compare against the old encrypted templates", "05  Confirm this BIOPAY account link"]
        elif already_enrolled and not self.reenrollment_mode:
            steps = ["ACTIVE PROFILE: ARCFACE + GRASSMANN", "One active face is linked to this account.", "Login does not require repeated enrollment.", "Payment verification uses the saved profile.", "Replacement is optional and requires a new complete capture."]
        else:
            steps = (["01  Neutral head-pose calibration", "02  10 frontal frames", "03  10 left-side frames", "04  10 right-side frames", "05  Generate and validate new templates", "06  Replace the old profile only after successful capture"] if self.reenrollment_mode else ["01  Neutral head-pose calibration", "02  10 frontal frames", "03  10 left-side frames", "04  10 right-side frames", "05  Grassmann + ArcFace templates"])
        for step in steps:
            ctk.CTkLabel(left, text=step, font=("Arial", 10), text_color=MUTED, wraplength=290, justify="left").pack(anchor="w", padx=20, pady=5)

        if linked_pending:
            consent_message = "I confirm that this previously enrolled face profile belongs to me and agree to link it to this BIOPAY account."
        elif self.reenrollment_mode:
            consent_message = "I consent to replacing my existing biometric templates. The existing profile will remain stored unless the new capture succeeds."
        elif already_enrolled:
            consent_message = "Your existing biometric profile remains active. Re-enrollment is optional."
        else:
            consent_message = "Templates are encrypted locally. Raw camera frames are not saved by this enrollment flow."
        ctk.CTkLabel(left, text=consent_message, font=("Arial", 10), text_color=MUTED, wraplength=290, justify="left").pack(anchor="w", padx=20, pady=(18, 10))
        self.enroll_consent = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(left, text="I confirm and consent to continue.", variable=self.enroll_consent, text_color=TEXT, fg_color=ACCENT_DARK, hover_color=ACCENT_HOVER, font=("Arial", 10)).pack(anchor="w", padx=20, pady=8)

        if linked_pending:
            self.enroll_button = self._button(left, "VERIFY EXISTING FACE PROFILE", self.start_enrollment, primary=True)
            self.enroll_button.pack(fill="x", padx=20, pady=(12, 8))
        elif already_enrolled and not self.reenrollment_mode:
            self.enroll_button = self._button(left, "FACE ALREADY ENROLLED", lambda: None, primary=False)
            self.enroll_button.pack(fill="x", padx=20, pady=(12, 8))
            self.enroll_button.configure(state="disabled")
            self._button(left, "REPLACE FACE PROFILE", self.begin_reenrollment, primary=True).pack(fill="x", padx=20, pady=(0, 8))
        else:
            button_text = "START RE-ENROLLMENT" if self.reenrollment_mode else "START FACE ENROLLMENT"
            self.enroll_button = self._button(left, button_text, self.start_enrollment, primary=True)
            self.enroll_button.pack(fill="x", padx=20, pady=(12, 8))

        self.enroll_cancel_button = self._button(left, "CANCEL CAMERA", self.cancel_worker, primary=False)
        self.enroll_cancel_button.pack(fill="x", padx=20, pady=(0, 18))
        right = ctk.CTkFrame(body, fg_color=CARD, corner_radius=15, border_width=1, border_color=BORDER)
        right.pack(side="left", fill="both", expand=True)
        ctk.CTkLabel(right, text="LIVE CAMERA PREVIEW", font=("Arial", 10, "bold"), text_color=ACCENT).pack(anchor="w", padx=18, pady=(17, 8))
        self.enroll_preview = ctk.CTkLabel(right, text="Camera preview appears here when enrollment starts.", fg_color="#10130F", corner_radius=10, text_color=MUTED, font=("Arial", 12))
        self.enroll_preview.pack(fill="both", expand=True, padx=18, pady=8)
        self.enroll_status = ctk.CTkLabel(right, text="Ready", text_color=TEXT, font=("Arial", 11, "bold"), wraplength=700)
        self.enroll_status.pack(anchor="w", padx=18, pady=(8, 5))
        self.enroll_progress = ctk.CTkLabel(right, text="FRONTAL 0/10     LEFT 0/10     RIGHT 0/10     TOTAL 0/30", text_color=MUTED, font=("Arial", 10))
        self.enroll_progress.pack(anchor="w", padx=18, pady=(0, 15))

    def begin_reenrollment(self):
        confirmed = messagebox.askyesno(
            "Replace facial profile",
            "This will capture a new facial profile for your account. "
            "Your current profile will remain active unless the new capture "
            "and template generation both succeed. Continue?",
        )
        if confirmed:
            self.reenrollment_mode = True
            self.show_enrollment()

    def start_enrollment(self):
        linked_pending = bool(self.profile.get("biometric_registered")) and not bool(self.profile.get("biometric_link_verified", 1))
        replacing = bool(self.reenrollment_mode)
        if self.profile.get("biometric_registered") and not linked_pending and not replacing:
            messagebox.showinfo("Already enrolled", "This account already has one active facial profile.")
            return
        if not self.enroll_consent.get():
            messagebox.showwarning("Consent required", "Please confirm and give consent before continuing.")
            return
        try:
            if linked_pending:
                self.worker = AuthenticationWorker(self.profile["bio_id"])
                self.worker_kind = "link-auth"
                self.worker.start()
                self.enroll_button.configure(text="VERIFYING EXISTING PROFILE...", state="disabled")
                self.poll_link_verification()
            else:
                self.worker = RegistrationWorker(
                    self.profile["bio_id"], self.profile["full_name"],
                    replace_existing=replacing,
                )
                self.worker_kind = "enroll"
                self.worker.start()
                self.enroll_button.configure(text="INITIALIZING CAMERA...", state="disabled")
                self.poll_enrollment()
        except Exception as error:
            messagebox.showerror("Could not start biometric process", str(error))

    def poll_link_verification(self):
        if not self.worker or self.worker_kind != "link-auth":
            return
        snap = self.worker.get_snapshot()
        state = snap.get("state")
        self.enroll_status.configure(text=snap.get("message", ""), text_color=ACCENT if state == "complete" else RED if state in ("error", "rejected") else TEXT)
        counts = snap.get("counts", {})
        self.enroll_progress.configure(text=f"FRONTAL {counts.get('FRONTAL',0)}/10     LEFT {counts.get('LEFT',0)}/10     RIGHT {counts.get('RIGHT',0)}/10")
        self._show_worker_frame(snap.get("frame"), self.enroll_preview)
        if state == "waiting_pose":
            target = snap.get("target_pose") or "POSE"
            self.enroll_button.configure(text=f"START {target} CAPTURE", state="normal", command=self.worker.start_pose_capture)
        elif state == "awaiting_arcface":
            self.enroll_button.configure(text="VERIFY FACE", state="normal", command=self.worker.verify_face)
        elif state in ("initializing", "calibrating", "capturing_pose", "processing"):
            self.enroll_button.configure(text="FOLLOW CAMERA GUIDANCE...", state="disabled")
        if snap.get("terminal"):
            self.worker_kind = None
            self.enroll_button.configure(text="VERIFY LINKED PROFILE", state="normal", command=self.show_enrollment)
            result = snap.get("result")
            if state == "complete" and result and result.get("authenticated"):
                self.account_manager.mark_biometric_link_verified(self.profile["firebase_uid"], True)
                self.profile = self.account_manager.get_profile(self.profile["firebase_uid"])
                messagebox.showinfo("Profile linked", "Your existing facial profile has been verified and linked to this BIOPAY account.")
                self.after(400, self.show_shell)
            elif state == "rejected":
                messagebox.showerror("Verification failed", "The face did not match the existing profile. The account link remains pending.")
            elif state == "error":
                messagebox.showerror("Verification error", snap.get("message", "Unknown error"))
            return
        self.worker_poll_job = self.after(70, self.poll_link_verification)

    def poll_enrollment(self):
        if not self.worker or self.worker_kind != "enroll":
            return
        snap = self.worker.get_snapshot()
        state = snap.get("state")
        if not self.winfo_exists():
            return
        if hasattr(self, "enroll_status") and self.enroll_status.winfo_exists():
            self.enroll_status.configure(text=snap.get("message", ""), text_color=ACCENT if state == "complete" else RED if state == "error" else TEXT)
            counts = snap.get("counts", {})
            self.enroll_progress.configure(text=f"FRONTAL {counts.get('FRONTAL',0)}/10     LEFT {counts.get('LEFT',0)}/10     RIGHT {counts.get('RIGHT',0)}/10     TOTAL {snap.get('total',0)}/30")
            self._show_worker_frame(snap.get("frame"), self.enroll_preview)
            if state == "waiting_pose":
                target = snap.get("target_pose") or "POSE"
                self.enroll_button.configure(text=f"START {target} CAPTURE", state="normal", command=self.worker.start_pose_capture)
            elif state == "awaiting_arcface":
                self.enroll_button.configure(text="CAPTURE FACE TEMPLATE", state="normal", command=self.worker.capture_arcface)
            elif state in ("initializing", "calibrating", "capturing_pose", "processing"):
                self.enroll_button.configure(text="PLEASE FOLLOW CAMERA GUIDANCE...", state="disabled")
            elif state == "complete":
                self.account_manager.mark_biometric_registered(self.profile["firebase_uid"], True, self.session.get("id_token"))
                self.profile = self.account_manager.get_profile(self.profile["firebase_uid"])
                self.reenrollment_mode = False
                self.enroll_button.configure(text="ENROLLMENT COMPLETE", state="disabled")
                self.worker_kind = None
                messagebox.showinfo("Enrollment complete", "Your facial profile is now linked to your BIOPAY account.")
                self.after(600, self.show_shell)
                return
            elif state in ("error", "cancelled"):
                self.enroll_button.configure(text="TRY AGAIN", state="normal", command=self.show_enrollment)
                self.worker_kind = None
        if not snap.get("terminal"):
            self.worker_poll_job = self.after(70, self.poll_enrollment)
        else:
            self.worker_poll_job = None

    # ---------------- BIOMETRIC AUTHORIZATION ----------------
    def _is_camera_active(self):
        return bool(
            (self.worker and self.worker.is_alive())
            or (self.qr_worker and self.qr_worker.is_alive())
        )

    def _sync_payment_controls(self):
        qr_active = bool(self.qr_worker and self.qr_worker.is_alive())
        auth_active = bool(
            self.worker and self.worker.is_alive() and self.worker_kind == "payment-auth"
        )
        any_active = qr_active or auth_active

        for button in getattr(self, "method_buttons", {}).values():
            if button.winfo_exists():
                button.configure(state="disabled" if any_active else "normal")

        find_btn = getattr(self, "find_recipient_button", None)
        if find_btn is not None and find_btn.winfo_exists():
            find_btn.configure(state="disabled" if any_active else "normal")

        qr_scan_btn = getattr(self, "qr_scan_button", None)
        if qr_scan_btn is not None and qr_scan_btn.winfo_exists():
            qr_scan_btn.configure(state="disabled" if any_active else "normal")

        qr_cancel_btn = getattr(self, "qr_cancel_button", None)
        if qr_cancel_btn is not None and qr_cancel_btn.winfo_exists():
            qr_cancel_btn.configure(state="normal" if qr_active else "disabled")

        clear_btn = getattr(self, "clear_recipient_button", None)
        if clear_btn is not None and clear_btn.winfo_exists():
            clear_btn.configure(
                state="normal" if (not any_active and self.selected_recipient is not None) else "disabled"
            )

        auth_btn = getattr(self, "pay_auth_button", None)
        if auth_btn is not None and auth_btn.winfo_exists():
            auth_btn.configure(
                state="normal" if (not any_active and self.selected_recipient is not None) else "disabled"
            )

        cancel_btn = getattr(self, "pay_cancel_button", None)
        if cancel_btn is not None and cancel_btn.winfo_exists():
            cancel_btn.configure(state="normal" if auth_active else "disabled")

        entry_state = "normal" if (not any_active and self.selected_recipient is not None) else "disabled"
        for entry_name in ("pay_amount", "pay_note"):
            entry = getattr(self, entry_name, None)
            if entry is not None and entry.winfo_exists():
                entry.configure(state=entry_state)

    def _select_payment_method(self, method):
        if self._is_camera_active():
            messagebox.showwarning(
                "Camera busy",
                "Finish or cancel the active camera operation before switching payment methods.",
            )
            return
        if method == self.payment_method:
            return
        self.payment_method = method
        self._render_payment_method_inputs()
        self._clear_selected_recipient()
        if hasattr(self, "pay_status") and self.pay_status.winfo_exists():
            self.pay_status.configure(
                text="Waiting for recipient and payment details",
                text_color=TEXT,
            )

    def _render_payment_method_inputs(self):
        for key, button in self.method_buttons.items():
            selected = key == self.payment_method
            button.configure(
                fg_color=ACCENT_DARK if selected else "transparent",
                text_color=ACCENT if selected else MUTED,
                border_color=ACCENT if selected else BORDER,
                font=("Arial", 11, "bold" if selected else "normal"),
            )

        for widget in self.method_inputs_frame.winfo_children():
            widget.destroy()

        self.find_recipient_button = None
        self.qr_scan_button = None
        self.qr_cancel_button = None
        self.pay_mobile_entry = None
        self.pay_upi_entry = None
        self.pay_bank_acct_entry = None
        self.pay_ifsc_entry = None

        if self.payment_method == "mobile":
            ctk.CTkLabel(
                self.method_inputs_frame,
                text="RECIPIENT MOBILE NUMBER",
                font=("Arial", 9, "bold"),
                text_color=MUTED,
            ).pack(anchor="w", pady=(0, 4))
            self.pay_mobile_entry = self._entry(self.method_inputs_frame, "10-digit mobile number")
            self.pay_mobile_entry.pack(fill="x", pady=(0, 8))
            self.find_recipient_button = self._button(
                self.method_inputs_frame,
                "FIND RECIPIENT",
                self._lookup_recipient,
                primary=False,
            )
            self.find_recipient_button.pack(fill="x")

        elif self.payment_method == "upi":
            ctk.CTkLabel(
                self.method_inputs_frame,
                text="RECIPIENT UPI ID",
                font=("Arial", 9, "bold"),
                text_color=MUTED,
            ).pack(anchor="w", pady=(0, 4))
            self.pay_upi_entry = self._entry(self.method_inputs_frame, "Example: alice@biopay")
            self.pay_upi_entry.pack(fill="x", pady=(0, 8))
            self.find_recipient_button = self._button(
                self.method_inputs_frame,
                "FIND RECIPIENT",
                self._lookup_recipient,
                primary=False,
            )
            self.find_recipient_button.pack(fill="x")

        elif self.payment_method == "bank":
            ctk.CTkLabel(
                self.method_inputs_frame,
                text="DEMO BANK ACCOUNT NUMBER",
                font=("Arial", 9, "bold"),
                text_color=MUTED,
            ).pack(anchor="w", pady=(0, 4))
            self.pay_bank_acct_entry = self._entry(
                self.method_inputs_frame, "9 to 18 digit demo account number"
            )
            self.pay_bank_acct_entry.pack(fill="x", pady=(0, 8))
            ctk.CTkLabel(
                self.method_inputs_frame,
                text="DEMO IFSC CODE",
                font=("Arial", 9, "bold"),
                text_color=MUTED,
            ).pack(anchor="w", pady=(0, 4))
            self.pay_ifsc_entry = self._entry(self.method_inputs_frame, "Example: BPAY0001001")
            self.pay_ifsc_entry.pack(fill="x", pady=(0, 6))
            ctk.CTkLabel(
                self.method_inputs_frame,
                text="Demo only · Resolves to a registered BIOPAY wallet.",
                font=("Arial", 9),
                text_color=MUTED,
            ).pack(anchor="w", pady=(0, 8))
            self.find_recipient_button = self._button(
                self.method_inputs_frame,
                "FIND RECIPIENT",
                self._lookup_recipient,
                primary=False,
            )
            self.find_recipient_button.pack(fill="x")

        elif self.payment_method == "qr":
            ctk.CTkLabel(
                self.method_inputs_frame,
                text="SCAN A BIOPAY QR CODE",
                font=("Arial", 9, "bold"),
                text_color=MUTED,
            ).pack(anchor="w", pady=(0, 4))
            ctk.CTkLabel(
                self.method_inputs_frame,
                text="Opens your webcam to identify the recipient automatically.",
                font=("Arial", 10),
                text_color=MUTED,
                wraplength=360,
                justify="left",
            ).pack(anchor="w", pady=(0, 8))
            self.qr_scan_button = self._button(
                self.method_inputs_frame,
                "SCAN BIOPAY QR",
                self.start_qr_scanner,
                primary=False,
            )
            self.qr_scan_button.pack(fill="x", pady=(0, 6))
            self.qr_cancel_button = self._button(
                self.method_inputs_frame,
                "CANCEL QR SCAN",
                self.cancel_qr_scanner,
                primary=False,
            )
            self.qr_cancel_button.pack(fill="x")

    def _set_selected_recipient(self, account, matched_label=""):
        self.selected_recipient = account
        if account is None:
            self.recipient_name_label.configure(text="No recipient selected", text_color=MUTED)
            self.recipient_id_label.configure(text="Identify a recipient in Step 1 to continue.", text_color=MUTED)
            self.recipient_detail_label.configure(text="")
        else:
            self.recipient_name_label.configure(text=account["full_name"], text_color=TEXT)
            self.recipient_id_label.configure(text=f"BIOPAY ID  ·  {account['bio_id']}", text_color=ACCENT)
            self.recipient_detail_label.configure(text=matched_label)
            if hasattr(self, "pay_auth_button") and self.pay_auth_button.winfo_exists():
                self.pay_auth_button.configure(text="PROCEED TO FACIAL AUTHENTICATION")
        self._sync_payment_controls()

    def _clear_selected_recipient(self):
        if self._is_camera_active():
            return
        self._set_selected_recipient(None)
        if hasattr(self, "lookup_status") and self.lookup_status.winfo_exists():
            self.lookup_status.configure(text="Select a payment method to identify a recipient.", text_color=MUTED)

    def _lookup_recipient(self):
        if self._is_camera_active():
            messagebox.showwarning("Camera busy", "Finish or cancel the active camera operation first.")
            return
        try:
            sender_id = self.profile["bio_id"]
            if self.payment_method == "mobile":
                mobile = self.pay_mobile_entry.get()
                account = self.account_manager.resolve_recipient(
                    "mobile", mobile_number=mobile, sender_bio_id=sender_id
                )
                matched = f"Mobile: {account['mobile_number']}"
            elif self.payment_method == "upi":
                upi = self.pay_upi_entry.get()
                account = self.account_manager.resolve_recipient(
                    "upi", upi_id=upi, sender_bio_id=sender_id
                )
                matched = f"UPI ID: {account['upi_id']}"
            elif self.payment_method == "bank":
                acct = self.pay_bank_acct_entry.get()
                ifsc = self.pay_ifsc_entry.get()
                account = self.account_manager.resolve_recipient(
                    "bank", demo_bank_account=acct, demo_ifsc=ifsc, sender_bio_id=sender_id
                )
                masked = "••••" + account["demo_bank_account"][-4:]
                matched = f"Demo A/C: {masked} · IFSC: {account['demo_ifsc']}"
            else:
                return

            self._set_selected_recipient(account, matched)
            self.lookup_status.configure(
                text=f"Recipient identified: {account['full_name']} ({account['bio_id']})",
                text_color=ACCENT,
            )
            self.pay_status.configure(
                text="Recipient confirmed. Enter the amount and click Proceed to Facial Authentication.",
                text_color=TEXT,
            )
        except Exception as error:
            self._set_selected_recipient(None)
            self.lookup_status.configure(text=str(error), text_color=RED)

    def _start_payment_auth(self):
        if self._is_camera_active():
            messagebox.showwarning("Camera busy", "A camera operation is already running.")
            return

        if not self.profile.get("biometric_registered") or not self.profile.get("biometric_link_verified", 1):
            messagebox.showwarning(
                "Face setup required",
                "Complete facial enrollment or verify your existing linked profile before authorizing a payment.",
            )
            self.show_enrollment()
            return

        if not self.selected_recipient:
            messagebox.showwarning("Recipient required", "Identify a recipient in Step 1 first.")
            return

        recipient_id = self.selected_recipient["bio_id"]
        if recipient_id == self.profile["bio_id"]:
            messagebox.showwarning("Invalid recipient", "You cannot send money to yourself.")
            return

        try:
            amount = Decimal(self.pay_amount.get().strip())
            if not amount.is_finite() or amount <= 0 or amount.as_tuple().exponent < -2:
                raise InvalidOperation
            amount_paise = int(amount * 100)
        except (InvalidOperation, ValueError):
            messagebox.showerror("Invalid amount", "Enter a positive amount with at most two decimal places.")
            return

        if amount_paise > self.account_manager.get_wallet_balance(self.profile["bio_id"]):
            messagebox.showerror("Insufficient balance", "Your demo wallet does not have enough funds.")
            return

        idempotency_key = str(uuid.uuid4())
        context = f"{self.profile['bio_id']}|{recipient_id}|{amount_paise}|{idempotency_key}"
        self.pending_payment = {
            "recipient_id": recipient_id,
            "recipient_name": self.selected_recipient["full_name"],
            "amount_paise": amount_paise,
            "note": self.pay_note.get().strip(),
            "idempotency_key": idempotency_key,
            "authorization_context": context,
        }

        self.pay_auth_button.configure(text="AUTHENTICATING WITH FACE...")
        self.pay_progress_bar.set(0.05)
        self.pay_progress.configure(text="FRONTAL AUTHENTICATION: Opening camera...")
        if hasattr(self, "pay_camera_heading") and self.pay_camera_heading.winfo_exists():
            self.pay_camera_heading.configure(text="STEP 3 · FACIAL AUTHENTICATION (FRONTAL)")
        self.pay_status.configure(text="Opening camera for frontal facial authentication...", text_color=TEXT)
        self._clear_preview(self.pay_preview, "Opening camera for facial authentication...")

        self.worker = AuthenticationWorker(self.profile["bio_id"], transaction_context=context)
        self.worker_kind = "payment-auth"
        self.worker.start()
        self._sync_payment_controls()
        self._poll_payment_auth()

    def _poll_payment_auth(self):
        if not self.worker or self.worker_kind != "payment-auth" or not self.winfo_exists():
            return

        snap = self.worker.get_snapshot()
        state = snap.get("state")

        if hasattr(self, "pay_status") and self.pay_status.winfo_exists():
            self.pay_status.configure(
                text=snap.get("message", ""),
                text_color=(
                    ACCENT if state == "complete"
                    else RED if state in ("error", "rejected")
                    else TEXT
                ),
            )

        counts = snap.get("counts", {})
        frontal_count = int(counts.get("FRONTAL", 0))
        if hasattr(self, "pay_progress") and self.pay_progress.winfo_exists():
            if state == "processing":
                self.pay_progress.configure(text="FRONTAL AUTHENTICATION: Verifying ArcFace & Grassmann...")
                self.pay_progress_bar.set(0.92)
            elif frontal_count > 0:
                self.pay_progress.configure(text=f"FRONTAL AUTHENTICATION: {frontal_count} frontal frames captured")
                self.pay_progress_bar.set(min(0.85, 0.15 + 0.70 * (frontal_count / 30.0)))
            else:
                self.pay_progress.configure(text="FRONTAL AUTHENTICATION: Calibrating frontal baseline...")
                self.pay_progress_bar.set(0.10)

        self._show_worker_frame(snap.get("frame"), self.pay_preview)

        if snap.get("terminal"):
            self.worker_poll_job = None
            worker = self.worker
            self.worker_kind = None
            self.worker = None
            if worker is not None:
                worker.join(timeout=2.0)
            result = snap.get("result")
            self._sync_payment_controls()

            if state == "complete" and result and result.get("authenticated"):
                self.pay_progress_bar.set(1.0)
                self.pay_progress.configure(text="FRONTAL AUTHENTICATION: Verified · Completing payment...")
                pending = self.pending_payment
                self.pending_payment = None
                try:
                    tx = self.account_manager.send_money(
                        self.profile["bio_id"],
                        pending["recipient_id"],
                        pending["amount_paise"],
                        pending["note"],
                        result,
                        pending["idempotency_key"],
                        pending["authorization_context"],
                    )
                    self.selected_recipient = None
                    self._show_payment_success(tx, result)
                except Exception as error:
                    self.pay_progress_bar.set(0.0)
                    self.pay_auth_button.configure(text="PROCEED TO FACIAL AUTHENTICATION")
                    self._sync_payment_controls()
                    messagebox.showerror("Payment failed", str(error))

            elif state == "rejected":
                self.pending_payment = None
                self.pay_progress_bar.set(0.0)
                self.pay_progress.configure(text="FRONTAL AUTHENTICATION: Not verified")
                self.pay_status.configure(
                    text="Facial authentication failed. No money was transferred. Look straight and retry.",
                    text_color=RED,
                )
                self.pay_auth_button.configure(text="RETRY FACIAL AUTHENTICATION")
                self._sync_payment_controls()
                messagebox.showerror(
                    "Facial authentication failed",
                    "The live face did not pass both biometric checks. No money was transferred.",
                )

            elif state in ("error", "cancelled"):
                self.pending_payment = None
                self.pay_progress_bar.set(0.0)
                self.pay_progress.configure(
                    text="FRONTAL AUTHENTICATION: Cancelled" if state == "cancelled" else "FRONTAL AUTHENTICATION: Error"
                )
                self.pay_auth_button.configure(text="PROCEED TO FACIAL AUTHENTICATION")
                self._sync_payment_controls()
                if state == "error":
                    messagebox.showerror(
                        "Verification error",
                        snap.get("message", "Verification could not be completed."),
                    )

            return

        self.worker_poll_job = self.after(70, self._poll_payment_auth)

    def _show_payment_success(self, tx, auth_result):
        if not self._clear_page("Send Money"):
            return
        self._header(
            self.main_area,
            "Payment Successful",
            "Simulated wallet payment authorized via facial biometric authentication.",
        )

        card = ctk.CTkFrame(
            self.main_area,
            width=620,
            fg_color=CARD_ALT,
            corner_radius=18,
            border_width=1,
            border_color=ACCENT,
        )
        card.pack(pady=32, padx=40)

        ctk.CTkLabel(
            card,
            text="✓  BIOMETRIC PAYMENT AUTHORIZED",
            font=("Arial", 11, "bold"),
            text_color=ACCENT,
        ).pack(anchor="w", padx=28, pady=(24, 6))

        ctk.CTkLabel(
            card,
            text=self._money(tx["amount_paise"]),
            font=("Arial", 36, "bold"),
            text_color=TEXT,
        ).pack(anchor="w", padx=28, pady=(0, 14))

        ctk.CTkFrame(card, height=1, fg_color=BORDER).pack(fill="x", padx=28, pady=(0, 14))

        details = [
            ("RECIPIENT", f"{tx['receiver_name']} ({tx['receiver_bio_id']})"),
            ("TRANSACTION REF", tx["transaction_id"]),
            ("AUTHENTICATION", tx.get("authentication_method", "ArcFace + Grassmann")),
            ("COMPLETED AT", str(tx.get("completed_at", ""))[:19].replace("T", " ")),
        ]
        if tx.get("note"):
            details.append(("NOTE", tx["note"]))

        for label, value in details:
            row = ctk.CTkFrame(card, fg_color="transparent")
            row.pack(fill="x", padx=28, pady=5)
            ctk.CTkLabel(row, text=label, width=165, anchor="w", font=("Arial", 9, "bold"), text_color=MUTED).pack(side="left")
            ctk.CTkLabel(row, text=value, anchor="w", font=("Arial", 12, "bold"), text_color=TEXT).pack(side="left")

        ctk.CTkLabel(
            card,
            text="BIOPAY academic simulation · Simulated wallet funds only · No real bank or UPI transfer",
            font=("Arial", 9),
            text_color=MUTED,
        ).pack(anchor="w", padx=28, pady=(14, 18))

        actions = ctk.CTkFrame(card, fg_color="transparent")
        actions.pack(fill="x", padx=28, pady=(0, 24))
        self._button(actions, "MAKE ANOTHER PAYMENT", self.show_payment, primary=True, width=220).pack(side="left", padx=(0, 10))
        self._button(actions, "BACK TO HOME", self.show_dashboard, primary=False, width=160).pack(side="left")

    def _clear_preview(self, target, message=""):
        if target is not None and target.winfo_exists():
            target.configure(image="", text=message)
        self.current_preview_image = None

    def _show_worker_frame(self, frame, target):
        if frame is None or not target or not target.winfo_exists():
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        image.thumbnail((840, 540))
        self.current_preview_image = ctk.CTkImage(light_image=image, dark_image=image, size=image.size)
        target.configure(image=self.current_preview_image, text="")

    def cancel_worker(self):
        if self.worker and self.worker.is_alive():
            self.worker.cancel()
        if self.qr_worker and self.qr_worker.is_alive():
            self.qr_worker.cancel()

    # ---------------- SEND / RECEIVE ----------------
    def show_payment(self, nav="Send Money"):
        if not self._clear_page(nav):
            return
        self.selected_recipient = None
        self.pending_payment = None
        if self.payment_method not in ("mobile", "upi", "bank", "qr"):
            self.payment_method = "mobile"

        self._header(
            self.main_area,
            "Send Money",
            "UPI-style demo transfer · Facial biometric authentication replaces UPI PIN.",
        )

        body = ctk.CTkFrame(self.main_area, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=34, pady=18)

        form = ctk.CTkScrollableFrame(
            body,
            width=450,
            fg_color=CARD,
            corner_radius=15,
            border_width=1,
            border_color=BORDER,
        )
        form.pack(side="left", fill="y", padx=(0, 14))

        balance = self.account_manager.get_wallet_balance(self.profile["bio_id"])
        ctk.CTkLabel(form, text="FROM ACCOUNT", font=("Arial", 9, "bold"), text_color=MUTED).pack(anchor="w", padx=18, pady=(14, 2))
        ctk.CTkLabel(
            form,
            text=f"{self.profile['full_name']}  ·  {self.profile['bio_id']}",
            font=("Arial", 12, "bold"),
            text_color=TEXT,
        ).pack(anchor="w", padx=18)
        ctk.CTkLabel(
            form,
            text=f"Demo Wallet Balance: {self._money(balance)}",
            font=("Arial", 10),
            text_color=ACCENT,
        ).pack(anchor="w", padx=18, pady=(2, 12))

        ctk.CTkFrame(form, height=1, fg_color=BORDER).pack(fill="x", padx=18, pady=(0, 12))

        # Step 1: Payment method selection & recipient lookup
        ctk.CTkLabel(
            form,
            text="STEP 1 · CHOOSE HOW TO SEND MONEY",
            font=("Arial", 10, "bold"),
            text_color=ACCENT,
        ).pack(anchor="w", padx=18, pady=(0, 8))

        method_grid = ctk.CTkFrame(form, fg_color="transparent")
        method_grid.pack(fill="x", padx=18, pady=(0, 10))
        method_grid.grid_columnconfigure((0, 1), weight=1)

        self.method_buttons = {}
        method_defs = [
            ("mobile", "Mobile Number", 0, 0),
            ("upi", "UPI ID", 0, 1),
            ("bank", "Bank Account", 1, 0),
            ("qr", "Scan QR Code", 1, 1),
        ]
        for key, label, r, c in method_defs:
            btn = ctk.CTkButton(
                method_grid,
                text=label,
                height=36,
                corner_radius=8,
                border_width=1,
                hover_color=CARD_HOVER,
                command=lambda m=key: self._select_payment_method(m),
            )
            btn.grid(row=r, column=c, sticky="ew", padx=3, pady=3)
            self.method_buttons[key] = btn

        self.method_inputs_frame = ctk.CTkFrame(form, fg_color="transparent")
        self.method_inputs_frame.pack(fill="x", padx=18, pady=(2, 6))

        self.lookup_status = ctk.CTkLabel(
            form,
            text="Select a payment method to identify a recipient.",
            font=("Arial", 10),
            text_color=MUTED,
            wraplength=390,
            justify="left",
        )
        self.lookup_status.pack(anchor="w", padx=18, pady=(2, 10))

        # Identified recipient summary
        self.recipient_card = ctk.CTkFrame(
            form,
            fg_color=CARD_ALT,
            corner_radius=12,
            border_width=1,
            border_color="#39462F",
        )
        self.recipient_card.pack(fill="x", padx=18, pady=(0, 12))

        rec_header = ctk.CTkFrame(self.recipient_card, fg_color="transparent")
        rec_header.pack(fill="x", padx=14, pady=(10, 2))
        ctk.CTkLabel(rec_header, text="RECIPIENT", font=("Arial", 9, "bold"), text_color=MUTED).pack(side="left")
        self.clear_recipient_button = ctk.CTkButton(
            rec_header,
            text="CLEAR",
            width=60,
            height=22,
            corner_radius=6,
            fg_color="transparent",
            hover_color=CARD_HOVER,
            text_color=MUTED,
            font=("Arial", 9, "bold"),
            command=self._clear_selected_recipient,
        )
        self.clear_recipient_button.pack(side="right")

        self.recipient_name_label = ctk.CTkLabel(
            self.recipient_card, text="No recipient selected", font=("Arial", 13, "bold"), text_color=MUTED
        )
        self.recipient_name_label.pack(anchor="w", padx=14)
        self.recipient_id_label = ctk.CTkLabel(
            self.recipient_card,
            text="Identify a recipient in Step 1 to continue.",
            font=("Arial", 10, "bold"),
            text_color=MUTED,
        )
        self.recipient_id_label.pack(anchor="w", padx=14, pady=(2, 0))
        self.recipient_detail_label = ctk.CTkLabel(
            self.recipient_card, text="", font=("Arial", 9), text_color=MUTED
        )
        self.recipient_detail_label.pack(anchor="w", padx=14, pady=(1, 10))

        # Step 2: Payment details & single facial auth button
        ctk.CTkLabel(
            form,
            text="STEP 2 · ENTER PAYMENT DETAILS",
            font=("Arial", 10, "bold"),
            text_color=ACCENT,
        ).pack(anchor="w", padx=18, pady=(2, 8))

        ctk.CTkLabel(form, text="AMOUNT (₹ INR)", font=("Arial", 9, "bold"), text_color=MUTED).pack(anchor="w", padx=18, pady=(0, 4))
        self.pay_amount = self._entry(form, "0.00")
        self.pay_amount.pack(fill="x", padx=18, pady=(0, 10))

        ctk.CTkLabel(form, text="PAYMENT NOTE (OPTIONAL)", font=("Arial", 9, "bold"), text_color=MUTED).pack(anchor="w", padx=18, pady=(0, 4))
        self.pay_note = self._entry(form, "What is this payment for?")
        self.pay_note.pack(fill="x", padx=18, pady=(0, 14))

        self.pay_auth_button = self._button(
            form,
            "PROCEED TO FACIAL AUTHENTICATION",
            self._start_payment_auth,
            primary=True,
        )
        self.pay_auth_button.pack(fill="x", padx=18, pady=(0, 8))

        ctk.CTkLabel(
            form,
            text="Facial biometric authentication replaces UPI PIN and completes this simulated payment automatically once verified.",
            font=("Arial", 9),
            text_color=MUTED,
            wraplength=390,
            justify="left",
        ).pack(anchor="w", padx=18, pady=(0, 14))

        # Right panel: Step 3 camera & frontal progress
        camera = ctk.CTkFrame(body, fg_color=CARD, corner_radius=15, border_width=1, border_color=BORDER)
        camera.pack(side="left", fill="both", expand=True)
        self.pay_camera_heading = ctk.CTkLabel(
            camera,
            text="STEP 3 · FACIAL AUTHENTICATION (FRONTAL)",
            font=("Arial", 10, "bold"),
            text_color=ACCENT,
        )
        self.pay_camera_heading.pack(anchor="w", padx=18, pady=(17, 8))

        self.pay_preview = ctk.CTkLabel(
            camera,
            text="Identify a recipient, enter an amount, and proceed to facial authentication.",
            fg_color="#10130F",
            corner_radius=10,
            text_color=MUTED,
            font=("Arial", 12),
        )
        self.pay_preview.pack(fill="both", expand=True, padx=18, pady=8)

        self.pay_status = ctk.CTkLabel(
            camera,
            text="Waiting for recipient and payment details",
            text_color=TEXT,
            font=("Arial", 11, "bold"),
            wraplength=680,
        )
        self.pay_status.pack(anchor="w", padx=18, pady=(8, 6))

        self.pay_progress_bar = ctk.CTkProgressBar(
            camera,
            height=10,
            corner_radius=5,
            fg_color="#10130F",
            progress_color=ACCENT,
        )
        self.pay_progress_bar.pack(fill="x", padx=18, pady=(0, 6))
        self.pay_progress_bar.set(0.0)

        footer = ctk.CTkFrame(camera, fg_color="transparent")
        footer.pack(fill="x", padx=18, pady=(0, 15))
        self.pay_progress = ctk.CTkLabel(
            footer,
            text="FRONTAL AUTHENTICATION: Ready",
            text_color=MUTED,
            font=("Arial", 10),
        )
        self.pay_progress.pack(side="left")

        self.pay_cancel_button = self._button(
            footer,
            "CANCEL AUTHENTICATION",
            self.cancel_worker,
            primary=False,
            width=200,
        )
        self.pay_cancel_button.pack(side="right")

        self._render_payment_method_inputs()
        self._set_selected_recipient(None)

    def start_qr_scanner(self):
        if self._is_camera_active():
            messagebox.showwarning("Camera busy", "Finish or cancel the active camera operation first.")
            return
        self.qr_worker = QRScannerWorker()
        self.qr_worker.start()
        self._sync_payment_controls()
        if hasattr(self, "pay_camera_heading") and self.pay_camera_heading.winfo_exists():
            self.pay_camera_heading.configure(text="STEP 1 · SCANNING QR CODE")
        self.lookup_status.configure(text="Opening camera. Hold a BIOPAY QR code in view...", text_color=TEXT)
        self.pay_status.configure(text="Scanning for a BIOPAY QR code...", text_color=TEXT)
        self._poll_qr_scanner()

    def cancel_qr_scanner(self):
        if self.qr_worker and self.qr_worker.is_alive():
            self.qr_worker.cancel()
            if hasattr(self, "lookup_status") and self.lookup_status.winfo_exists():
                self.lookup_status.configure(text="Cancelling QR scanner...", text_color=MUTED)

    def _poll_qr_scanner(self):
        if not self.qr_worker or not self.winfo_exists():
            return
        snap = self.qr_worker.get_snapshot()
        if not snap.get("terminal"):
            self._show_worker_frame(snap.get("frame"), self.pay_preview)
        if hasattr(self, "lookup_status") and self.lookup_status.winfo_exists():
            self.lookup_status.configure(text=snap.get("message", "Scanning..."), text_color=TEXT)
        if snap.get("terminal"):
            self.qr_poll_job = None
            payload = snap.get("payload")
            qr_worker = self.qr_worker
            self.qr_worker = None
            if qr_worker is not None:
                qr_worker.join(timeout=1.5)
            self._sync_payment_controls()
            if hasattr(self, "pay_camera_heading") and self.pay_camera_heading.winfo_exists():
                self.pay_camera_heading.configure(text="STEP 3 · FACIAL AUTHENTICATION (FRONTAL)")
            if payload:
                try:
                    account = self.account_manager.resolve_recipient(
                        "qr", payload, sender_bio_id=self.profile["bio_id"]
                    )
                    self._set_selected_recipient(account, f"QR Verified · {account['bio_id']}")
                    self.lookup_status.configure(
                        text=f"Recipient identified via QR: {account['full_name']} ({account['bio_id']})",
                        text_color=ACCENT,
                    )
                    self.pay_status.configure(
                        text="Recipient identified. Enter the amount to continue.",
                        text_color=TEXT,
                    )
                    self._clear_preview(self.pay_preview, "Recipient identified. Ready for payment.")
                except Exception as error:
                    self._set_selected_recipient(None)
                    self.lookup_status.configure(text=str(error), text_color=RED)
                    self.pay_status.configure(
                        text="QR scan failed. Please try again.",
                        text_color=RED,
                    )
                    self._clear_preview(self.pay_preview, "QR scan failed. Try again.")
            elif snap.get("error"):
                self.lookup_status.configure(text=snap["error"], text_color=RED)
                self.pay_status.configure(
                    text="QR scan failed. Please try again.",
                    text_color=RED,
                )
                self._clear_preview(self.pay_preview, "QR scan failed. Try again.")
            else:
                self.lookup_status.configure(
                    text=snap.get("message", "QR scanning cancelled."),
                    text_color=MUTED,
                )
                self.pay_status.configure(
                    text="QR scan cancelled.",
                    text_color=MUTED,
                )
                self._clear_preview(self.pay_preview, "QR scan cancelled. Preview cleared.")
            return
        self.qr_poll_job = self.after(70, self._poll_qr_scanner)

    def show_receive(self):
        if not self._clear_page("Receive Money"):
            return
        self._header(self.main_area, "Receive Money", "Share your BIOPAY ID or personal QR code.")
        card = ctk.CTkFrame(self.main_area, width=550, fg_color=CARD, corner_radius=16, border_width=1, border_color=BORDER)
        card.pack(pady=40)
        ctk.CTkLabel(card, text="YOUR BIOPAY PAYMENT ID", font=("Arial", 10, "bold"), text_color=MUTED).pack(pady=(25, 5))
        ctk.CTkLabel(card, text=self.profile["bio_id"], font=("Arial", 28, "bold"), text_color=ACCENT).pack(pady=5)
        ctk.CTkLabel(card, text=self.profile["full_name"], font=("Arial", 14, "bold"), text_color=TEXT).pack(pady=(0, 14))
        qr_label = ctk.CTkLabel(card, text="", width=230, height=230, fg_color="white", corner_radius=8)
        qr_label.pack(padx=35, pady=12)
        try:
            import qrcode
            qr = qrcode.make(f"biopay://pay?to={self.profile['bio_id']}").convert("RGB")
            qr = qr.resize((220, 220))
            self.current_preview_image = ctk.CTkImage(light_image=qr, dark_image=qr, size=(220, 220))
            qr_label.configure(image=self.current_preview_image)
        except Exception:
            qr_label.configure(text="QR generation unavailable\nInstall qrcode[pil]", text_color="#222222")
        self._button(card, "COPY BIOPAY ID", lambda: self._copy_text(self.profile["bio_id"]), primary=False).pack(fill="x", padx=35, pady=(10, 22))
        ctk.CTkLabel(self.main_area, text="This QR works only inside the BIOPAY demo. It is not a UPI QR.", font=("Arial", 10), text_color=MUTED).pack(pady=8)

    def _copy_text(self, value):
        self.clipboard_clear()
        self.clipboard_append(value)
        messagebox.showinfo("Copied", "BIOPAY ID copied to clipboard.")

    # ---------------- TRANSACTIONS ----------------
    def _render_transactions(self, parent, rows, compact=False):
        if not rows:
            ctk.CTkLabel(parent, text="No transactions yet.", font=("Arial", 12), text_color=MUTED).pack(pady=28)
            return
        for row in rows:
            incoming = row["receiver_bio_id"] == self.profile["bio_id"]
            title = ("Received from " + row["sender_name"]) if incoming else ("Paid to " + row["receiver_name"])
            amount = ("+" if incoming else "−") + self._money(row["amount_paise"])
            line = ctk.CTkFrame(parent, fg_color="transparent")
            line.pack(fill="x", padx=18, pady=7)
            left = ctk.CTkFrame(line, fg_color="transparent")
            left.pack(side="left", fill="x", expand=True)
            ctk.CTkLabel(left, text=title, font=("Arial", 12, "bold"), text_color=TEXT).pack(anchor="w")
            ctk.CTkLabel(left, text=f"{row['transaction_id']}  ·  {row['created_at'][:19].replace('T',' ')}", font=("Arial", 9), text_color=MUTED).pack(anchor="w", pady=(2, 0))
            ctk.CTkLabel(line, text=amount, font=("Arial", 12, "bold"), text_color=ACCENT if incoming else TEXT).pack(side="right", padx=8)
            ctk.CTkLabel(line, text=row["status"], font=("Arial", 9, "bold"), text_color=ACCENT if row["status"] == "SUCCESS" else RED).pack(side="right", padx=8)
            ctk.CTkFrame(parent, height=1, fg_color=BORDER).pack(fill="x", padx=18)

    def show_history(self):
        if not self._clear_page("Transactions"):
            return
        self._header(self.main_area, "Transaction History", "All incoming and outgoing BIOPAY demo payments.")
        frame = ctk.CTkScrollableFrame(self.main_area, fg_color=CARD, corner_radius=14, border_width=1, border_color=BORDER)
        frame.pack(fill="both", expand=True, padx=38, pady=25)
        self._render_transactions(frame, self.account_manager.get_transactions(self.profile["bio_id"], 100))

    # ---------------- PROFILE & SECURITY ----------------
    def show_profile(self):
        if not self._clear_page("Profile & Security"):
            return
        self._header(self.main_area, "Profile & Security", "Manage your BIOPAY account, demo payment identifiers, and biometric status.")
        scroll = ctk.CTkScrollableFrame(self.main_area, fg_color="transparent")
        scroll.pack(fill="both", expand=True, padx=32, pady=(16, 20))

        details = ctk.CTkFrame(scroll, fg_color=CARD, corner_radius=14, border_width=1, border_color=BORDER)
        details.pack(fill="x", padx=8, pady=(0, 16))
        for label, value in (
            ("FULL NAME", self.profile["full_name"]),
            ("EMAIL", self.profile["email"]),
            ("BIOPAY ID", self.profile["bio_id"]),
            ("ACCOUNT STATUS", self.profile["account_status"]),
            ("AUTHENTICATION", self.profile["auth_provider"].upper()),
            ("BIOMETRIC PROFILE", "ENROLLED" if self.profile.get("biometric_registered") else "NOT ENROLLED"),
        ):
            row = ctk.CTkFrame(details, fg_color="transparent")
            row.pack(fill="x", padx=20, pady=8)
            ctk.CTkLabel(row, text=label, width=180, anchor="w", font=("Arial", 10, "bold"), text_color=MUTED).pack(side="left")
            ctk.CTkLabel(row, text=value, anchor="w", font=("Arial", 12, "bold"), text_color=TEXT).pack(side="left")

        pay_ids = ctk.CTkFrame(scroll, fg_color=CARD, corner_radius=14, border_width=1, border_color=BORDER)
        pay_ids.pack(fill="x", padx=8, pady=(0, 16))
        ctk.CTkLabel(
            pay_ids,
            text="PAYMENT IDENTIFIERS (DEMO ONLY)",
            font=("Arial", 10, "bold"),
            text_color=ACCENT,
        ).pack(anchor="w", padx=20, pady=(16, 4))
        ctk.CTkLabel(
            pay_ids,
            text="Optional simulated identifiers so other BIOPAY demo users can send money to your BIOPAY wallet using Mobile, UPI ID, or Demo Bank Account.",
            font=("Arial", 10),
            text_color=MUTED,
            wraplength=760,
            justify="left",
        ).pack(anchor="w", padx=20, pady=(0, 12))

        ctk.CTkLabel(pay_ids, text="MOBILE NUMBER (OPTIONAL)", font=("Arial", 9, "bold"), text_color=MUTED).pack(anchor="w", padx=20, pady=(2, 4))
        self.profile_mobile = self._entry(pay_ids, "10-digit mobile number")
        self.profile_mobile.pack(fill="x", padx=20, pady=(0, 8))
        if self.profile.get("mobile_number"):
            self.profile_mobile.insert(0, self.profile["mobile_number"])

        ctk.CTkLabel(pay_ids, text="DEMO UPI ID (OPTIONAL)", font=("Arial", 9, "bold"), text_color=MUTED).pack(anchor="w", padx=20, pady=(2, 4))
        self.profile_upi = self._entry(pay_ids, "Example: name@biopay")
        self.profile_upi.pack(fill="x", padx=20, pady=(0, 8))
        if self.profile.get("upi_id"):
            self.profile_upi.insert(0, self.profile["upi_id"])

        ctk.CTkLabel(pay_ids, text="DEMO BANK ACCOUNT NUMBER (OPTIONAL)", font=("Arial", 9, "bold"), text_color=MUTED).pack(anchor="w", padx=20, pady=(2, 4))
        self.profile_bank_account = self._entry(pay_ids, "9 to 18 digit demo account number")
        self.profile_bank_account.pack(fill="x", padx=20, pady=(0, 8))
        if self.profile.get("demo_bank_account"):
            self.profile_bank_account.insert(0, self.profile["demo_bank_account"])

        ctk.CTkLabel(pay_ids, text="DEMO IFSC CODE (OPTIONAL)", font=("Arial", 9, "bold"), text_color=MUTED).pack(anchor="w", padx=20, pady=(2, 4))
        self.profile_ifsc = self._entry(pay_ids, "Example: BPAY0001001")
        self.profile_ifsc.pack(fill="x", padx=20, pady=(0, 10))
        if self.profile.get("demo_ifsc"):
            self.profile_ifsc.insert(0, self.profile["demo_ifsc"])

        self._button(pay_ids, "SAVE PAYMENT IDENTIFIERS", self.handle_update_payment_identifiers).pack(anchor="e", padx=20, pady=(4, 16))

        if not self.account_manager.firebase:
            pw = ctk.CTkFrame(scroll, fg_color=CARD, corner_radius=14, border_width=1, border_color=BORDER)
            pw.pack(fill="x", padx=8, pady=(0, 16))
            ctk.CTkLabel(pw, text="CHANGE LOCAL DEMO PASSWORD", font=("Arial", 10, "bold"), text_color=ACCENT).pack(anchor="w", padx=20, pady=(17, 7))
            self.old_password = self._entry(pw, "Current password", show="●")
            self.old_password.pack(fill="x", padx=20, pady=5)
            self.new_password = self._entry(pw, "New password (8+ characters)", show="●")
            self.new_password.pack(fill="x", padx=20, pady=5)
            self._button(pw, "UPDATE PASSWORD", self.handle_change_password).pack(anchor="e", padx=20, pady=(8, 17))
        if self.profile.get("biometric_registered"):
            self._button(scroll, "MANAGE FACIAL PROFILE", self.show_enrollment, primary=False, width=230).pack(anchor="w", padx=8, pady=6)
        else:
            self._button(scroll, "ENROLL FACIAL PROFILE", self.show_enrollment, primary=True, width=230).pack(anchor="w", padx=8, pady=6)

    def handle_update_payment_identifiers(self):
        try:
            self.profile = self.account_manager.update_payment_identifiers(
                self.profile["firebase_uid"],
                mobile_number=self.profile_mobile.get(),
                upi_id=self.profile_upi.get(),
                demo_bank_account=self.profile_bank_account.get(),
                demo_ifsc=self.profile_ifsc.get(),
            )
            messagebox.showinfo(
                "Payment identifiers updated",
                "Your demo payment identifiers have been saved.",
            )
            self.show_profile()
        except Exception as error:
            messagebox.showerror("Could not update payment identifiers", str(error))

    def handle_change_password(self):
        try:
            self.account_manager.change_local_password(self.profile["firebase_uid"], self.old_password.get(), self.new_password.get())
            messagebox.showinfo("Password changed", "Your local demo password has been updated.")
            self.old_password.delete(0, "end")
            self.new_password.delete(0, "end")
        except Exception as error:
            messagebox.showerror("Could not update password", str(error))

    # ---------------- SESSION ----------------
    def logout(self):
        if (self.worker and self.worker.is_alive()) or (self.qr_worker and self.qr_worker.is_alive()):
            messagebox.showwarning("Camera active", "Cancel the current camera operation before logging out.")
            return
        self.session = None
        self.profile = None
        self.pending_payment = None
        self.selected_recipient = None
        self.show_login("You have been signed out.")

    def on_close(self):
        if self.worker and self.worker.is_alive():
            self.worker.cancel()
        if self.qr_worker and self.qr_worker.is_alive():
            self.qr_worker.cancel()
        if self.qr_poll_job:
            try:
                self.after_cancel(self.qr_poll_job)
            except Exception:
                pass
        if self.worker_poll_job:
            try:
                self.after_cancel(self.worker_poll_job)
            except Exception:
                pass
        self.destroy()


if __name__ == "__main__":
    app = BioPayApp()
    app.mainloop()
