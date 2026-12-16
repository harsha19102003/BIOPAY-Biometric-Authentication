"""BIOPAY account service.

Firebase Authentication is used when firebase_config.json is configured.
Without Firebase credentials the app runs in clearly-labelled local demo mode.
Passwords are never stored in plaintext; local mode uses PBKDF2-HMAC-SHA256.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_DB = ROOT / "database" / "biopay_app.db"
BIOMETRIC_DB = ROOT / "database" / "biometric.db"
FIREBASE_CONFIG = ROOT / "firebase_config.json"
INITIAL_DEMO_BALANCE_PAISE = 500_000  # ₹5,000 demo funds
PBKDF2_ROUNDS = 310_000


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _request_json(url: str, payload: dict | None = None, token: str | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, data=data, headers=headers, method="GET" if payload is None else "POST")
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            raw = response.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode("utf-8"))
            message = detail.get("error", {}).get("message", str(exc))
        except Exception:
            message = str(exc)
        raise ValueError(f"Firebase request failed: {message}") from exc
    except urllib.error.URLError as exc:
        raise ConnectionError(f"Could not reach Firebase: {exc.reason}") from exc



class FirebaseAuthClient:
    def __init__(self, config: dict):
        self.config = dict(config)
        self.api_key = str(config.get("apiKey", "")).strip()
        self.project_id = str(config.get("projectId", "")).strip()
        if not self.api_key:
            raise ValueError("Firebase apiKey is missing from firebase_config.json")

    def _auth_url(self, method: str) -> str:
        return f"https://identitytoolkit.googleapis.com/v1/accounts:{method}?key={urllib.parse.quote(self.api_key)}"

    def sign_up(self, email: str, password: str) -> dict:
        return _request_json(self._auth_url("signUp"), {
            "email": email, "password": password, "returnSecureToken": True
        })


    def sign_in(self, email: str, password: str) -> dict:
        """Authenticate with email/password and require prior email verification."""
        result = _request_json(self._auth_url("signInWithPassword"), {
            "email": email, "password": password, "returnSecureToken": True
        })
        lookup = _request_json(self._auth_url("lookup"), {"idToken": result["idToken"]})
        users = lookup.get("users", [])
        if not users:
            raise ValueError("Firebase could not find this account. Please try again.")
        if not users[0].get("emailVerified", False):
            raise ValueError(
                "EMAIL_NOT_VERIFIED: Verify your email using the link sent when you created your BIOPAY account, then sign in again."
            )
        return result

    def send_verification(self, id_token: str) -> None:
        _request_json(self._auth_url("sendOobCode"), {
            "requestType": "VERIFY_EMAIL", "idToken": id_token
        })

    def delete_current_user(self, id_token: str) -> None:
        _request_json(self._auth_url("delete"), {"idToken": id_token})

    def send_password_reset(self, email: str) -> None:
        _request_json(self._auth_url("sendOobCode"), {"requestType": "PASSWORD_RESET", "email": email})

    def firestore_set(self, uid: str, document: dict, id_token: str) -> None:
        if not self.project_id:
            return
        base = (
            f"https://firestore.googleapis.com/v1/projects/{self.project_id}"
            f"/databases/(default)/documents/users"
        )
        fields = {}
        for key, value in document.items():
            if isinstance(value, bool):
                fields[key] = {"booleanValue": value}
            elif isinstance(value, (int, float)):
                fields[key] = {"integerValue": str(value)}
            else:
                fields[key] = {"stringValue": str(value)}
        data = json.dumps({"fields": fields}).encode("utf-8")
        create_url = f"{base}?documentId={urllib.parse.quote(uid)}&key={urllib.parse.quote(self.api_key)}"
        request = urllib.request.Request(
            create_url, data=data, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {id_token}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=15):
                return
        except urllib.error.HTTPError as exc:
            if exc.code != 409:
                detail = exc.read().decode("utf-8", errors="replace")
                raise ValueError(f"Firestore profile sync failed: {detail[:300]}") from exc
        except urllib.error.URLError as exc:
            raise ConnectionError(f"Firestore profile sync failed: {exc.reason}") from exc
        # Document already exists: update the known profile fields.
        update_url = f"{base}/{urllib.parse.quote(uid)}?key={urllib.parse.quote(self.api_key)}"
        request = urllib.request.Request(
            update_url, data=data, method="PATCH",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {id_token}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=15):
                pass
        except Exception as exc:
            raise ValueError(f"Firestore profile update failed: {exc}") from exc


class AccountManager:
    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path) if db_path else APP_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        config = {}
        if FIREBASE_CONFIG.exists():
            try:
                config = json.loads(FIREBASE_CONFIG.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                config = {}
        self.firebase = None
        if config.get("useFirebase") and config.get("apiKey"):
            self.firebase = FirebaseAuthClient(config)
        self.auth_mode = "Firebase Authentication" if self.firebase else "Local Demo Authentication"
        self.cloud_warning = None
        self._initialize()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.db_path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self):
        with self._connect() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS accounts (
                    firebase_uid TEXT PRIMARY KEY,
                    bio_id TEXT NOT NULL UNIQUE,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    auth_provider TEXT NOT NULL,
                    biometric_registered INTEGER NOT NULL DEFAULT 0 CHECK(biometric_registered IN (0,1)),
                    biometric_link_verified INTEGER NOT NULL DEFAULT 1 CHECK(biometric_link_verified IN (0,1)),
                    account_status TEXT NOT NULL DEFAULT 'ACTIVE',
                    mobile_number TEXT,
                    upi_id TEXT,
                    demo_bank_account TEXT,
                    demo_ifsc TEXT,
                    created_at TEXT NOT NULL,
                    last_login_at TEXT
                );
                CREATE TABLE IF NOT EXISTS local_credentials (
                    firebase_uid TEXT PRIMARY KEY REFERENCES accounts(firebase_uid) ON DELETE CASCADE,
                    salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL,
                    rounds INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS wallets (
                    bio_id TEXT PRIMARY KEY REFERENCES accounts(bio_id) ON DELETE CASCADE,
                    balance_paise INTEGER NOT NULL DEFAULT 0 CHECK(balance_paise >= 0),
                    currency TEXT NOT NULL DEFAULT 'INR',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS transactions (
                    transaction_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    sender_bio_id TEXT NOT NULL,
                    receiver_bio_id TEXT NOT NULL,
                    amount_paise INTEGER NOT NULL CHECK(amount_paise > 0),
                    note TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    authentication_method TEXT NOT NULL,
                    arcface_similarity REAL,
                    grassmann_similarity REAL,
                    created_at TEXT NOT NULL,
                    completed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_transactions_sender ON transactions(sender_bio_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_transactions_receiver ON transactions(receiver_bio_id, created_at DESC);
                CREATE TABLE IF NOT EXISTS ledger_entries (
                    entry_id TEXT PRIMARY KEY,
                    transaction_id TEXT NOT NULL REFERENCES transactions(transaction_id),
                    bio_id TEXT NOT NULL,
                    entry_type TEXT NOT NULL CHECK(entry_type IN ('DEBIT','CREDIT')),
                    amount_paise INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(transaction_id, bio_id, entry_type)
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    event_id TEXT PRIMARY KEY,
                    bio_id TEXT,
                    event_type TEXT NOT NULL,
                    details TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS used_authorizations (
                    authorization_id TEXT PRIMARY KEY,
                    transaction_id TEXT NOT NULL UNIQUE,
                    used_at TEXT NOT NULL
                );
            """)
            # Safe forward-only schema migration for earlier BIOPAY demo databases.
            columns = {row[1] for row in con.execute("PRAGMA table_info(accounts)").fetchall()}
            if "biometric_link_verified" not in columns:
                con.execute("ALTER TABLE accounts ADD COLUMN biometric_link_verified INTEGER NOT NULL DEFAULT 1")
            if "mobile_number" not in columns:
                con.execute("ALTER TABLE accounts ADD COLUMN mobile_number TEXT")
            if "upi_id" not in columns:
                con.execute("ALTER TABLE accounts ADD COLUMN upi_id TEXT")
            if "demo_bank_account" not in columns:
                con.execute("ALTER TABLE accounts ADD COLUMN demo_bank_account TEXT")
            if "demo_ifsc" not in columns:
                con.execute("ALTER TABLE accounts ADD COLUMN demo_ifsc TEXT")

            # Partial unique indexes allow multiple accounts with NULL identifiers
            # while preventing duplicate non-null recipient identifiers.
            con.executescript("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_accounts_mobile_unique
                    ON accounts(mobile_number)
                    WHERE mobile_number IS NOT NULL;
                CREATE UNIQUE INDEX IF NOT EXISTS idx_accounts_upi_unique
                    ON accounts(upi_id COLLATE NOCASE)
                    WHERE upi_id IS NOT NULL;
                CREATE UNIQUE INDEX IF NOT EXISTS idx_accounts_bank_unique
                    ON accounts(demo_bank_account, demo_ifsc COLLATE NOCASE)
                    WHERE demo_bank_account IS NOT NULL AND demo_ifsc IS NOT NULL;
            """)

    @staticmethod
    def _hash_password(password: str, salt: bytes | None = None, rounds: int = PBKDF2_ROUNDS):
        salt = salt or secrets.token_bytes(16)
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, rounds)
        return salt, digest, rounds

    def _biometric_record_exists(self, bio_id: str) -> bool:
        if not BIOMETRIC_DB.exists():
            return False
        try:
            with sqlite3.connect(BIOMETRIC_DB) as con:
                row = con.execute("SELECT 1 FROM users WHERE user_id = ?", (bio_id,)).fetchone()
                return row is not None
        except sqlite3.Error:
            return False

    def _new_bio_id(self) -> str:
        with self._connect() as con:
            for _ in range(20):
                candidate = "BPY" + str(secrets.randbelow(90_000_000) + 10_000_000)
                exists = con.execute("SELECT 1 FROM accounts WHERE bio_id = ?", (candidate,)).fetchone()
                if not exists:
                    return candidate
        raise RuntimeError("Could not generate a unique BIOPAY ID. Please try again.")

    def create_account(self, full_name: str, email: str, password: str, existing_bio_id: str = "") -> dict:
        full_name = full_name.strip()
        email = email.strip().lower()
        existing_bio_id = existing_bio_id.strip()
        if len(full_name) < 2:
            raise ValueError("Enter the customer's full name.")
        if "@" not in email or "." not in email.rsplit("@", 1)[-1]:
            raise ValueError("Enter a valid email address.")
        if len(password) < 8:
            raise ValueError("Password must contain at least 8 characters.")
        if existing_bio_id and not self._biometric_record_exists(existing_bio_id):
            raise ValueError("That existing biometric ID was not found. Check the exact ID, or leave this field blank for a new account.")
        with self._connect() as con:
            existing_account = con.execute(
                "SELECT auth_provider, bio_id FROM accounts WHERE email = ? COLLATE NOCASE",
                (email,),
            ).fetchone()
        if existing_account:
            if existing_account["auth_provider"] == "firebase":
                raise ValueError("A BIOPAY account already exists for this email. Please sign in instead.")
            raise ValueError(
                "A local demo account already uses this email on this device. "
                "Please sign in with that account or contact BIOPAY support for migration."
            )
        if existing_bio_id:
            # A legacy biometric profile may be linked to exactly one BIOPAY account,
            # regardless of whether Firebase or local demo authentication is active.
            with self._connect() as con:
                linked = con.execute(
                    "SELECT 1 FROM accounts WHERE bio_id = ?", (existing_bio_id,)
                ).fetchone()
                if linked:
                    raise ValueError(
                        "That biometric profile is already linked to another BIOPAY account."
                    )

        bio_id = existing_bio_id or self._new_bio_id()
        firebase_result = None
        if self.firebase:
            firebase_result = self.firebase.sign_up(email, password)
            uid = firebase_result["localId"]
            provider = "firebase"
        else:
            uid = str(uuid.uuid4())
            provider = "local-demo"

        created_at = _utc_now()
        biometric_registered = bool(existing_bio_id)
        try:
            with self._connect() as con:
                con.execute("""
                    INSERT INTO accounts(firebase_uid,bio_id,full_name,email,auth_provider,
                                         biometric_registered,biometric_link_verified,account_status,created_at)
                    VALUES(?,?,?,?,?,?,?,?,?)
                """, (uid, bio_id, full_name, email, provider, int(biometric_registered),
                      0 if existing_bio_id else 1, "ACTIVE", created_at))
                if not self.firebase:
                    salt, digest, rounds = self._hash_password(password)
                    con.execute("INSERT INTO local_credentials VALUES(?,?,?,?)", (uid, salt, digest, rounds))
                con.execute("INSERT INTO wallets(bio_id,balance_paise,updated_at) VALUES(?,?,?)",
                            (bio_id, INITIAL_DEMO_BALANCE_PAISE, created_at))
                con.execute("INSERT INTO audit_events VALUES(?,?,?,?,?)",
                            (str(uuid.uuid4()), bio_id, "ACCOUNT_CREATED", "Demo account created", created_at))
        except sqlite3.IntegrityError as exc:
            # Firebase Auth may have created the remote account just before a
            # local uniqueness conflict. Remove that orphaned Auth user.
            if self.firebase and firebase_result:
                try:
                    self.firebase.delete_current_user(firebase_result["idToken"])
                except Exception:
                    pass
            raise ValueError(
                "This email or BIOPAY ID is already registered. Try logging in."
            ) from exc
        except Exception:
            if self.firebase and firebase_result:
                try:
                    self.firebase.delete_current_user(firebase_result["idToken"])
                except Exception:
                    pass
            raise

        warning = None
        verification_sent = False
        if self.firebase and firebase_result:
            try:
                self.firebase.send_verification(firebase_result["idToken"])
                verification_sent = True
            except Exception as exc:
                warning = f"Account created, but the verification email could not be sent: {exc}"
            try:
                self._sync_firestore(uid, bio_id, full_name, email, biometric_registered, created_at, firebase_result["idToken"])
            except Exception as exc:
                warning = (warning + " | " if warning else "") + f"Profile sync pending: {exc}"
        profile = self.get_profile(uid)
        profile["verification_sent"] = verification_sent
        if self.firebase:
            profile["message"] = (
                "A verification email has been sent. Verify your email once before signing in."
                if verification_sent else
                "Your account was created, but the verification email was not sent. Use Resend Verification on the next screen."
            )
        else:
            profile["message"] = "Local demo account created. Configure Firebase for cloud authentication."
        profile["warning"] = warning
        return profile

    def _sync_firestore(self, uid, bio_id, name, email, registered, created_at, token):
        if self.firebase:
            self.firebase.firestore_set(uid, {
                "bioId": bio_id, "fullName": name, "email": email,
                "biometricRegistered": registered, "accountStatus": "ACTIVE",
                "createdAt": created_at,
            }, token)

    def login(self, email: str, password: str) -> dict:
        email = email.strip().lower()
        if not email or not password:
            raise ValueError("Enter your email and password.")
        if self.firebase:
            result = self.firebase.sign_in(email, password)
            uid = result["localId"]
            token = result["idToken"]
            with self._connect() as con:
                row = con.execute("SELECT * FROM accounts WHERE firebase_uid = ?", (uid,)).fetchone()
            if row is None:
                raise ValueError("Your Firebase account exists, but the BIOPAY profile is missing on this device. Please create or restore the profile first.")
            with self._connect() as con:
                con.execute("UPDATE accounts SET last_login_at = ? WHERE firebase_uid = ?", (_utc_now(), uid))
            return {"profile": self.get_profile(uid), "session": {"uid": uid, "id_token": token, "refresh_token": result.get("refreshToken")}}

        with self._connect() as con:
            row = con.execute("""
                SELECT a.*, c.salt, c.password_hash, c.rounds
                FROM accounts a JOIN local_credentials c ON c.firebase_uid = a.firebase_uid
                WHERE a.email = ? COLLATE NOCASE
            """, (email,)).fetchone()
            if row is None:
                raise ValueError("Incorrect email or password.")
            if row["account_status"] != "ACTIVE":
                raise ValueError("This account is not active. Contact BIOPAY support.")
            _, candidate, _ = self._hash_password(password, bytes(row["salt"]), int(row["rounds"]))
            if not hmac.compare_digest(candidate, bytes(row["password_hash"])):
                raise ValueError("Incorrect email or password.")
            con.execute("UPDATE accounts SET last_login_at = ? WHERE firebase_uid = ?", (_utc_now(), row["firebase_uid"]))
            uid = row["firebase_uid"]
        return {"profile": self.get_profile(uid), "session": {"uid": uid, "id_token": None, "refresh_token": None}}

    def resend_verification_email(self, email: str, password: str) -> None:
        email = email.strip().lower()
        if not self.firebase:
            raise ValueError("Firebase is not configured. Verification emails are unavailable in local demo mode.")
        if not email or not password:
            raise ValueError("Enter your email and password first.")
        with self._connect() as con:
            row = con.execute(
                "SELECT firebase_uid, auth_provider FROM accounts WHERE email = ? COLLATE NOCASE",
                (email,),
            ).fetchone()
        if row is None or row["auth_provider"] != "firebase":
            raise ValueError("No Firebase BIOPAY account was found for this email.")
        result = _request_json(self.firebase._auth_url("signInWithPassword"), {
            "email": email, "password": password, "returnSecureToken": True,
        })
        if result.get("localId") != row["firebase_uid"]:
            raise ValueError("The Firebase account does not match this BIOPAY profile.")
        lookup = _request_json(self.firebase._auth_url("lookup"), {"idToken": result["idToken"]})
        users = lookup.get("users", [])
        if users and users[0].get("emailVerified", False):
            raise ValueError("This email is already verified. Return to BIOPAY and sign in with your password.")
        self.firebase.send_verification(result["idToken"])

    def _firestore_value(self, fields, key, default=None):
        value = fields.get(key, {})
        for field in ("stringValue", "booleanValue", "integerValue", "doubleValue", "timestampValue"):
            if field in value:
                raw = value[field]
                if field == "booleanValue":
                    return bool(raw)
                if field in ("integerValue", "doubleValue"):
                    return int(raw) if field == "integerValue" else float(raw)
                return raw
        return default

    def get_profile(self, uid: str) -> dict:
        with self._connect() as con:
            row = con.execute("SELECT * FROM accounts WHERE firebase_uid = ?", (uid,)).fetchone()
            if row is None:
                raise ValueError("BIOPAY account profile not found.")
            return dict(row)

    def get_account_by_bio_id(self, bio_id: str):
        with self._connect() as con:
            row = con.execute("SELECT * FROM accounts WHERE bio_id = ?", (bio_id.strip(),)).fetchone()
            return dict(row) if row else None

    @staticmethod
    def _normalize_mobile_number(mobile_number: str, *, required: bool = False) -> str | None:
        raw = str(mobile_number or "").strip()
        if not raw:
            if required:
                raise ValueError("Enter a 10-digit mobile number.")
            return None
        cleaned = re.sub(r"[\s\-()]", "", raw)
        if cleaned.startswith("+91") and len(cleaned) == 13:
            cleaned = cleaned[3:]
        elif cleaned.startswith("91") and len(cleaned) == 12:
            cleaned = cleaned[2:]
        if not re.fullmatch(r"\d{10}", cleaned):
            raise ValueError("Enter a valid 10-digit mobile number.")
        return cleaned

    @staticmethod
    def _normalize_upi_id(upi_id: str, *, required: bool = False) -> str | None:
        raw = str(upi_id or "").strip().lower()
        if not raw:
            if required:
                raise ValueError("Enter a UPI ID (for example, name@biopay).")
            return None
        if not re.fullmatch(r"[a-z0-9._-]{2,64}@[a-z0-9.-]{2,32}", raw):
            raise ValueError("Enter a valid demo UPI ID (for example, name@biopay).")
        return raw

    @staticmethod
    def _normalize_bank_details(
        demo_bank_account: str,
        demo_ifsc: str,
        *,
        required: bool = False,
    ) -> tuple[str | None, str | None]:
        acct = re.sub(r"[\s\-]", "", str(demo_bank_account or "").strip())
        ifsc = re.sub(r"\s+", "", str(demo_ifsc or "").strip()).upper()
        if not acct and not ifsc:
            if required:
                raise ValueError("Enter both a demo bank account number and demo IFSC code.")
            return None, None
        if not acct or not ifsc:
            raise ValueError("Both demo bank account number and demo IFSC code must be provided together.")
        if not re.fullmatch(r"\d{9,18}", acct):
            raise ValueError("Demo bank account number must contain 9 to 18 digits.")
        if not re.fullmatch(r"[A-Z]{4}0[A-Z0-9]{6}", ifsc):
            raise ValueError("Demo IFSC must be 11 characters (for example, BPAY0001001).")
        return acct, ifsc

    @staticmethod
    def _extract_qr_bio_id(payload: str) -> str:
        raw = str(payload or "").strip()
        if not raw:
            raise ValueError("Enter or scan a valid BIOPAY ID.")
        parsed = urllib.parse.urlparse(raw)
        if parsed.scheme == "biopay" and parsed.netloc == "pay":
            candidate = urllib.parse.parse_qs(parsed.query).get("to", [""])[0].strip()
        else:
            candidate = raw
        if not candidate.startswith("BPY") or len(candidate) != 11:
            raise ValueError("This is not a valid BIOPAY ID or payment QR.")
        return candidate

    def update_payment_identifiers(
        self,
        uid: str,
        mobile_number: str = "",
        upi_id: str = "",
        demo_bank_account: str = "",
        demo_ifsc: str = "",
    ) -> dict:
        """Update optional demo payment identifiers for an existing BIOPAY account."""
        norm_mobile = self._normalize_mobile_number(mobile_number, required=False)
        norm_upi = self._normalize_upi_id(upi_id, required=False)
        norm_acct, norm_ifsc = self._normalize_bank_details(
            demo_bank_account, demo_ifsc, required=False
        )

        with self._connect() as con:
            existing = con.execute(
                "SELECT bio_id FROM accounts WHERE firebase_uid = ?", (uid,)
            ).fetchone()
            if existing is None:
                raise ValueError("BIOPAY account not found.")

            if norm_mobile is not None:
                dup = con.execute(
                    "SELECT 1 FROM accounts WHERE mobile_number = ? AND firebase_uid != ?",
                    (norm_mobile, uid),
                ).fetchone()
                if dup:
                    raise ValueError("This mobile number is already linked to another BIOPAY account.")

            if norm_upi is not None:
                dup = con.execute(
                    "SELECT 1 FROM accounts WHERE upi_id = ? COLLATE NOCASE AND firebase_uid != ?",
                    (norm_upi, uid),
                ).fetchone()
                if dup:
                    raise ValueError("This UPI ID is already linked to another BIOPAY account.")

            if norm_acct is not None and norm_ifsc is not None:
                dup = con.execute(
                    "SELECT 1 FROM accounts WHERE demo_bank_account = ? "
                    "AND demo_ifsc = ? COLLATE NOCASE AND firebase_uid != ?",
                    (norm_acct, norm_ifsc, uid),
                ).fetchone()
                if dup:
                    raise ValueError("This demo bank account and IFSC are already linked to another BIOPAY account.")

            try:
                con.execute(
                    """
                    UPDATE accounts
                    SET mobile_number = ?, upi_id = ?, demo_bank_account = ?, demo_ifsc = ?
                    WHERE firebase_uid = ?
                    """,
                    (norm_mobile, norm_upi, norm_acct, norm_ifsc, uid),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(
                    "One of these payment identifiers is already linked to another BIOPAY account."
                ) from exc

            con.execute(
                "INSERT INTO audit_events VALUES(?,?,?,?,?)",
                (
                    str(uuid.uuid4()),
                    existing["bio_id"],
                    "PAYMENT_IDENTIFIERS_UPDATED",
                    f"mobile={bool(norm_mobile)} upi={bool(norm_upi)} bank={bool(norm_acct)}",
                    _utc_now(),
                ),
            )

        return self.get_profile(uid)

    def find_recipient_by_mobile(self, mobile_number: str) -> dict | None:
        """Find a BIOPAY account by its registered 10-digit demo mobile number."""
        norm_mobile = self._normalize_mobile_number(mobile_number, required=True)
        with self._connect() as con:
            row = con.execute(
                "SELECT * FROM accounts WHERE mobile_number = ?",
                (norm_mobile,),
            ).fetchone()
            return dict(row) if row else None

    def find_recipient_by_upi(self, upi_id: str) -> dict | None:
        """Find a BIOPAY account by its registered demo UPI ID."""
        norm_upi = self._normalize_upi_id(upi_id, required=True)
        with self._connect() as con:
            row = con.execute(
                "SELECT * FROM accounts WHERE upi_id = ? COLLATE NOCASE",
                (norm_upi,),
            ).fetchone()
            return dict(row) if row else None

    def find_recipient_by_bank_account(self, demo_bank_account: str, demo_ifsc: str) -> dict | None:
        """Find a BIOPAY account by its registered demo bank account number and IFSC."""
        norm_acct, norm_ifsc = self._normalize_bank_details(
            demo_bank_account, demo_ifsc, required=True
        )
        with self._connect() as con:
            row = con.execute(
                "SELECT * FROM accounts WHERE demo_bank_account = ? AND demo_ifsc = ? COLLATE NOCASE",
                (norm_acct, norm_ifsc),
            ).fetchone()
            return dict(row) if row else None

    def resolve_recipient(
        self,
        method: str,
        identifier: str = "",
        *,
        mobile_number: str = "",
        upi_id: str = "",
        demo_bank_account: str = "",
        demo_ifsc: str = "",
        sender_bio_id: str | None = None,
    ) -> dict:
        """Resolve any supported payment method into an active BIOPAY recipient account."""
        normalized_method = str(method or "").strip().lower()
        if normalized_method in ("mobile", "mobile_number"):
            account = self.find_recipient_by_mobile(mobile_number or identifier)
            not_found_msg = "No BIOPAY account is linked to this mobile number."
        elif normalized_method in ("upi", "upi_id"):
            account = self.find_recipient_by_upi(upi_id or identifier)
            not_found_msg = "No BIOPAY account is linked to this UPI ID."
        elif normalized_method in ("bank", "bank_account"):
            account = self.find_recipient_by_bank_account(demo_bank_account, demo_ifsc)
            not_found_msg = "No BIOPAY account is linked to this demo bank account and IFSC."
        elif normalized_method in ("qr", "bio_id"):
            bio_id = self._extract_qr_bio_id(identifier)
            account = self.get_account_by_bio_id(bio_id)
            not_found_msg = "No BIOPAY account exists with that BIOPAY ID."
        else:
            raise ValueError(f"Unsupported payment method: {method}")

        if account is None:
            raise ValueError(not_found_msg)
        if account.get("account_status") != "ACTIVE":
            raise ValueError("The recipient BIOPAY account is not active.")
        if sender_bio_id and account["bio_id"] == sender_bio_id.strip():
            raise ValueError("You cannot send money to your own account.")
        return account

    def mark_biometric_registered(self, uid: str, registered: bool = True, id_token: str | None = None):
        with self._connect() as con:
            row = con.execute("SELECT bio_id,full_name,email,created_at FROM accounts WHERE firebase_uid = ?", (uid,)).fetchone()
            if not row:
                raise ValueError("BIOPAY account not found.")
            con.execute("UPDATE accounts SET biometric_registered = ?, biometric_link_verified = ? WHERE firebase_uid = ?",
                        (int(registered), int(registered), uid))
            con.execute("INSERT INTO audit_events VALUES(?,?,?,?,?)",
                        (str(uuid.uuid4()), row["bio_id"], "BIOMETRIC_STATUS_CHANGED", str(bool(registered)), _utc_now()))
        if self.firebase and id_token:
            try:
                self._sync_firestore(uid, row["bio_id"], row["full_name"], row["email"], registered, row["created_at"], id_token)
                self.cloud_warning = None
            except Exception as exc:
                # Keep the local desktop workflow usable if profile mirroring is temporarily offline.
                self.cloud_warning = str(exc)

    def mark_biometric_link_verified(self, uid: str, verified: bool = True):
        with self._connect() as con:
            row = con.execute("SELECT bio_id,biometric_registered FROM accounts WHERE firebase_uid = ?", (uid,)).fetchone()
            if not row:
                raise ValueError("BIOPAY account not found.")
            if verified and not row["biometric_registered"]:
                raise ValueError("No existing biometric profile is linked to this account.")
            con.execute("UPDATE accounts SET biometric_link_verified = ? WHERE firebase_uid = ?", (int(verified), uid))
            con.execute("INSERT INTO audit_events VALUES(?,?,?,?,?)",
                        (str(uuid.uuid4()), row["bio_id"], "BIOMETRIC_LINK_VERIFIED", str(bool(verified)), _utc_now()))

    def get_wallet_balance(self, bio_id: str) -> int:
        with self._connect() as con:
            row = con.execute("SELECT balance_paise FROM wallets WHERE bio_id = ?", (bio_id,)).fetchone()
            if row is None:
                raise ValueError("Wallet not found.")
            return int(row[0])

    def get_transactions(self, bio_id: str, limit: int = 100):
        with self._connect() as con:
            rows = con.execute("""
                SELECT t.*, s.full_name AS sender_name, r.full_name AS receiver_name
                FROM transactions t
                JOIN accounts s ON s.bio_id = t.sender_bio_id
                JOIN accounts r ON r.bio_id = t.receiver_bio_id
                WHERE t.sender_bio_id = ? OR t.receiver_bio_id = ?
                ORDER BY t.created_at DESC LIMIT ?
            """, (bio_id, bio_id, limit)).fetchall()
            return [dict(row) for row in rows]

    def send_money(self, sender_bio_id: str, receiver_bio_id: str, amount_paise: int,
                   note: str = "", auth_result: dict | None = None, idempotency_key: str | None = None,
                   expected_context: str | None = None):
        if not auth_result or not auth_result.get("authenticated"):
            raise ValueError("A successful fresh biometric verification is required.")
        if auth_result.get("user_id") != sender_bio_id:
            raise ValueError("Biometric verification belongs to a different BIOPAY account.")
        if not auth_result.get("authorization_id"):
            raise ValueError("This biometric authorization is missing its one-time reference.")
        verified_at = float(auth_result.get("verified_at", 0))
        import time
        if verified_at <= 0 or time.time() - verified_at > 60 or verified_at - time.time() > 5:
            raise ValueError("Biometric authorization expired. Please verify again.")
        if expected_context is None or auth_result.get("transaction_context") != expected_context:
            raise ValueError("Biometric authorization does not match this payment's recipient and amount.")
        if isinstance(amount_paise, bool) or not isinstance(amount_paise, int) or amount_paise <= 0:
            raise ValueError("Enter a valid amount greater than zero, in whole paise.")
        if sender_bio_id == receiver_bio_id:
            raise ValueError("You cannot send money to your own account.")
        idempotency_key = idempotency_key or str(uuid.uuid4())
        transaction_id = "BPYTXN-" + uuid.uuid4().hex[:12].upper()
        now = _utc_now()
        amount_rupees = f"{amount_paise / 100:.2f}"
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            sender = con.execute("SELECT account_status FROM accounts WHERE bio_id = ?", (sender_bio_id,)).fetchone()
            receiver = con.execute("SELECT account_status FROM accounts WHERE bio_id = ?", (receiver_bio_id,)).fetchone()
            if not sender or not receiver:
                raise ValueError("Sender or recipient account was not found.")
            if sender["account_status"] != "ACTIVE" or receiver["account_status"] != "ACTIVE":
                raise ValueError("One of the accounts is not active.")
            duplicate = con.execute("SELECT transaction_id FROM transactions WHERE idempotency_key = ?", (idempotency_key,)).fetchone()
            if duplicate:
                raise ValueError(f"This payment request was already processed: {duplicate['transaction_id']}")
            sender_wallet = con.execute(
                "SELECT balance_paise FROM wallets WHERE bio_id = ?", (sender_bio_id,)
            ).fetchone()
            receiver_wallet = con.execute(
                "SELECT balance_paise FROM wallets WHERE bio_id = ?", (receiver_bio_id,)
            ).fetchone()
            if not sender_wallet or not receiver_wallet:
                raise ValueError("Sender or recipient demo wallet was not found.")
            if int(sender_wallet["balance_paise"]) < amount_paise:
                raise ValueError("Insufficient demo wallet balance.")
            con.execute("""
                INSERT INTO transactions(transaction_id,idempotency_key,sender_bio_id,receiver_bio_id,
                                         amount_paise,note,status,authentication_method,arcface_similarity,
                                         grassmann_similarity,created_at,completed_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
            """, (transaction_id, idempotency_key, sender_bio_id, receiver_bio_id, amount_paise,
                  note.strip()[:120], "SUCCESS", "ArcFace + Grassmann", auth_result.get("arcface_similarity"),
                  auth_result.get("grassmann_similarity"), now, now))
            debit = con.execute(
                "UPDATE wallets SET balance_paise = balance_paise - ?, updated_at = ? "
                "WHERE bio_id = ? AND balance_paise >= ?",
                (amount_paise, now, sender_bio_id, amount_paise),
            )
            if debit.rowcount != 1:
                raise ValueError("Payment could not be debited. Please retry.")

            credit = con.execute(
                "UPDATE wallets SET balance_paise = balance_paise + ?, updated_at = ? "
                "WHERE bio_id = ?",
                (amount_paise, now, receiver_bio_id),
            )
            if credit.rowcount != 1:
                raise ValueError("Recipient wallet could not be credited. Payment rolled back.")
            con.execute("INSERT INTO ledger_entries VALUES(?,?,?,?,?,?)",
                        (str(uuid.uuid4()), transaction_id, sender_bio_id, "DEBIT", -amount_paise, now))
            con.execute("INSERT INTO ledger_entries VALUES(?,?,?,?,?,?)",
                        (str(uuid.uuid4()), transaction_id, receiver_bio_id, "CREDIT", amount_paise, now))
            try:
                con.execute("INSERT INTO used_authorizations VALUES(?,?,?)",
                            (auth_result["authorization_id"], transaction_id, now))
            except sqlite3.IntegrityError as exc:
                raise ValueError("This biometric authorization has already been used.") from exc
            con.execute("INSERT INTO audit_events VALUES(?,?,?,?,?)",
                        (str(uuid.uuid4()), sender_bio_id, "PAYMENT_SENT", f"{transaction_id} INR {amount_rupees}", now))
        return self.get_transaction(transaction_id)

    def get_transaction(self, transaction_id: str):
        with self._connect() as con:
            row = con.execute("""
                SELECT t.*, s.full_name AS sender_name, r.full_name AS receiver_name
                FROM transactions t JOIN accounts s ON s.bio_id=t.sender_bio_id
                JOIN accounts r ON r.bio_id=t.receiver_bio_id WHERE t.transaction_id=?
            """, (transaction_id,)).fetchone()
            return dict(row) if row else None

    def change_local_password(self, uid: str, current_password: str, new_password: str):
        if self.firebase:
            raise ValueError("Change your password through the Firebase password-reset email.")
        if len(new_password) < 8:
            raise ValueError("New password must contain at least 8 characters.")
        with self._connect() as con:
            row = con.execute("SELECT salt,password_hash,rounds FROM local_credentials WHERE firebase_uid=?", (uid,)).fetchone()
            if not row:
                raise ValueError("Local credentials not found.")
            _, candidate, _ = self._hash_password(current_password, bytes(row["salt"]), int(row["rounds"]))
            if not hmac.compare_digest(candidate, bytes(row["password_hash"])):
                raise ValueError("Current password is incorrect.")
            salt, digest, rounds = self._hash_password(new_password)
            con.execute("UPDATE local_credentials SET salt=?,password_hash=?,rounds=? WHERE firebase_uid=?",
                        (salt, digest, rounds, uid))
