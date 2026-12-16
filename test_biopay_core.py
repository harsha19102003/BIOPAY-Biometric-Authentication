"""Isolated BIOPAY account, wallet and authentication tests; no webcam or Firebase traffic."""
import sqlite3
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

import src.account_manager as account_module
from src.account_manager import AccountManager, FirebaseAuthClient
from src.authentication_manager import AuthenticationManager
from src.grassmann_analysis import GrassmannAnalysis


class BioPayCoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.original_firebase_config = account_module.FIREBASE_CONFIG
        account_module.FIREBASE_CONFIG = Path(self.temp.name) / "no_firebase_for_tests.json"
        self.manager = AccountManager(Path(self.temp.name) / "biopay_test.db")
        self.alice = self.manager.create_account("Alice Example", "alice@example.test", "password123")
        self.bob = self.manager.create_account("Bob Example", "bob@example.test", "password456")

    def tearDown(self):
        account_module.FIREBASE_CONFIG = self.original_firebase_config
        self.temp.cleanup()

    def test_unique_ids_and_login(self):
        self.assertNotEqual(self.alice["bio_id"], self.bob["bio_id"])
        self.assertEqual(self.manager.login("alice@example.test", "password123")["profile"]["bio_id"], self.alice["bio_id"])

    def test_duplicate_email_rejected(self):
        with self.assertRaises(ValueError):
            self.manager.create_account("Duplicate", "ALICE@example.test", "anotherpass")

    def test_wrong_password_rejected(self):
        with self.assertRaises(ValueError):
            self.manager.login("alice@example.test", "wrong-password")

    def _auth(self, amount_paise, idempotency):
        context = f"{self.alice['bio_id']}|{self.bob['bio_id']}|{amount_paise}|{idempotency}"
        auth = {
            "authenticated": True,
            "user_id": self.alice["bio_id"],
            "authorization_id": f"auth-{idempotency}",
            "verified_at": time.time(),
            "transaction_context": context,
            "arcface_similarity": 0.99,
            "grassmann_similarity": 0.99,
        }
        return context, auth

    def test_transfer_is_atomic_and_balanced(self):
        context, auth = self._auth(12500, "once-1")
        tx = self.manager.send_money(self.alice["bio_id"], self.bob["bio_id"], 12500, "demo", auth, "idem-1", context)
        self.assertEqual(tx["status"], "SUCCESS")
        self.assertEqual(self.manager.get_wallet_balance(self.alice["bio_id"]), 487500)
        self.assertEqual(self.manager.get_wallet_balance(self.bob["bio_id"]), 512500)
        with self.manager._connect() as con:
            entries = con.execute("SELECT SUM(amount_paise) FROM ledger_entries WHERE transaction_id = ?", (tx["transaction_id"],)).fetchone()[0]
        self.assertEqual(entries, 0)

    def test_idempotency_prevents_duplicate_transfer(self):
        context, auth = self._auth(1000, "once-2")
        self.manager.send_money(self.alice["bio_id"], self.bob["bio_id"], 1000, "", auth, "idem-2", context)
        before = self.manager.get_wallet_balance(self.alice["bio_id"])
        with self.assertRaises(ValueError):
            self.manager.send_money(self.alice["bio_id"], self.bob["bio_id"], 1000, "", auth, "idem-2", context)
        self.assertEqual(self.manager.get_wallet_balance(self.alice["bio_id"]), before)

    def test_auth_cannot_be_reused(self):
        context, auth = self._auth(1000, "once-3")
        self.manager.send_money(self.alice["bio_id"], self.bob["bio_id"], 1000, "", auth, "idem-3", context)
        context2 = f"{self.alice['bio_id']}|{self.bob['bio_id']}|2000|nonce-2"
        reused = dict(auth, transaction_context=context2)
        with self.assertRaises(ValueError):
            self.manager.send_money(self.alice["bio_id"], self.bob["bio_id"], 2000, "", reused, "idem-4", context2)

    def test_insufficient_balance_rejected(self):
        context, auth = self._auth(600000, "once-4")
        before_a = self.manager.get_wallet_balance(self.alice["bio_id"])
        before_b = self.manager.get_wallet_balance(self.bob["bio_id"])
        with self.assertRaises(ValueError):
            self.manager.send_money(self.alice["bio_id"], self.bob["bio_id"], 600000, "", auth, "idem-5", context)
        self.assertEqual(self.manager.get_wallet_balance(self.alice["bio_id"]), before_a)
        self.assertEqual(self.manager.get_wallet_balance(self.bob["bio_id"]), before_b)

    def test_legacy_migration_preserves_existing_accounts_and_wallets(self):
        legacy_db = Path(self.temp.name) / "legacy.db"
        with closing(sqlite3.connect(legacy_db)) as con:
            with con:
                con.executescript("""
                    CREATE TABLE accounts (
                        firebase_uid TEXT PRIMARY KEY,
                        bio_id TEXT NOT NULL UNIQUE,
                        full_name TEXT NOT NULL,
                        email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                        auth_provider TEXT NOT NULL,
                        biometric_registered INTEGER NOT NULL DEFAULT 0,
                        account_status TEXT NOT NULL DEFAULT 'ACTIVE',
                        created_at TEXT NOT NULL,
                        last_login_at TEXT
                    );
                    CREATE TABLE wallets (
                        bio_id TEXT PRIMARY KEY REFERENCES accounts(bio_id) ON DELETE CASCADE,
                        balance_paise INTEGER NOT NULL DEFAULT 0,
                        currency TEXT NOT NULL DEFAULT 'INR',
                        updated_at TEXT NOT NULL
                    );
                    INSERT INTO accounts VALUES(
                        'uid-legacy', 'BPY11112222', 'Legacy User', 'legacy@example.test',
                        'local-demo', 1, 'ACTIVE', '2026-01-01T00:00:00Z', NULL
                    );
                    INSERT INTO wallets VALUES('BPY11112222', 250000, 'INR', '2026-01-01T00:00:00Z');
                """)

        migrated = AccountManager(legacy_db)
        profile = migrated.get_profile("uid-legacy")
        self.assertEqual(profile["bio_id"], "BPY11112222")
        self.assertEqual(profile["biometric_registered"], 1)
        self.assertIsNone(profile["mobile_number"])
        self.assertIsNone(profile["upi_id"])
        self.assertIsNone(profile["demo_bank_account"])
        self.assertIsNone(profile["demo_ifsc"])
        self.assertEqual(migrated.get_wallet_balance("BPY11112222"), 250000)

    def test_update_and_resolve_payment_identifiers(self):
        updated_bob = self.manager.update_payment_identifiers(
            self.bob["firebase_uid"],
            mobile_number="+91 98765-43210",
            upi_id="Bob.Pay@BIOPAY",
            demo_bank_account="123456789012",
            demo_ifsc="bpay0001001",
        )
        self.assertEqual(updated_bob["mobile_number"], "9876543210")
        self.assertEqual(updated_bob["upi_id"], "bob.pay@biopay")
        self.assertEqual(updated_bob["demo_bank_account"], "123456789012")
        self.assertEqual(updated_bob["demo_ifsc"], "BPAY0001001")

        # Resolve via every payment method
        self.assertEqual(
            self.manager.resolve_recipient("mobile", mobile_number="9876543210", sender_bio_id=self.alice["bio_id"])["bio_id"],
            self.bob["bio_id"],
        )
        self.assertEqual(
            self.manager.resolve_recipient("upi", upi_id="BOB.PAY@biopay", sender_bio_id=self.alice["bio_id"])["bio_id"],
            self.bob["bio_id"],
        )
        self.assertEqual(
            self.manager.resolve_recipient(
                "bank", demo_bank_account="123456789012", demo_ifsc="BPAY0001001", sender_bio_id=self.alice["bio_id"]
            )["bio_id"],
            self.bob["bio_id"],
        )
        self.assertEqual(
            self.manager.resolve_recipient("qr", f"biopay://pay?to={self.bob['bio_id']}", sender_bio_id=self.alice["bio_id"])["bio_id"],
            self.bob["bio_id"],
        )

        # Transfer using resolved recipient preserves all send_money safeguards
        recipient = self.manager.resolve_recipient("upi", upi_id="bob.pay@biopay", sender_bio_id=self.alice["bio_id"])
        context, auth = self._auth(2500, "once-upi")
        tx = self.manager.send_money(self.alice["bio_id"], recipient["bio_id"], 2500, "chai", auth, "idem-upi", context)
        self.assertEqual(tx["receiver_bio_id"], self.bob["bio_id"])
        self.assertEqual(self.manager.get_wallet_balance(self.bob["bio_id"]), 502500)

    def test_duplicate_and_invalid_payment_identifiers_rejected(self):
        self.manager.update_payment_identifiers(
            self.bob["firebase_uid"],
            mobile_number="9123456789",
            upi_id="bob@biopay",
            demo_bank_account="9988776655",
            demo_ifsc="BPAY0001001",
        )
        # Duplicate mobile
        with self.assertRaises(ValueError):
            self.manager.update_payment_identifiers(self.alice["firebase_uid"], mobile_number="9123456789")
        # Duplicate UPI (case-insensitive)
        with self.assertRaises(ValueError):
            self.manager.update_payment_identifiers(self.alice["firebase_uid"], upi_id="BOB@BIOPAY")
        # Duplicate bank + IFSC
        with self.assertRaises(ValueError):
            self.manager.update_payment_identifiers(
                self.alice["firebase_uid"], demo_bank_account="9988776655", demo_ifsc="bpay0001001"
            )
        # Partial bank details rejected
        with self.assertRaises(ValueError):
            self.manager.update_payment_identifiers(self.alice["firebase_uid"], demo_bank_account="1122334455")
        # Self-payment rejected during recipient resolution
        with self.assertRaises(ValueError):
            self.manager.resolve_recipient("qr", self.alice["bio_id"], sender_bio_id=self.alice["bio_id"])


class FirebaseEmailFlowTests(unittest.TestCase):
    def setUp(self):
        self.client = FirebaseAuthClient({"apiKey": "test-api-key", "projectId": "test-project"})

    @patch("src.account_manager._request_json")
    def test_password_login_rejects_unverified_email(self, request):
        request.side_effect = [
            {"idToken": "token", "localId": "uid"},
            {"users": [{"emailVerified": False}]},
        ]
        with self.assertRaisesRegex(ValueError, "EMAIL_NOT_VERIFIED"):
            self.client.sign_in("person@example.com", "password123")
        self.assertEqual(request.call_count, 2)
        self.assertIn("signInWithPassword", request.call_args_list[0].args[0])
        self.assertIn("lookup", request.call_args_list[1].args[0])

    @patch("src.account_manager._request_json")
    def test_password_login_allows_verified_email_without_sending_an_email(self, request):
        expected = {"idToken": "token", "localId": "uid", "refreshToken": "refresh"}
        request.side_effect = [expected, {"users": [{"emailVerified": True}]}]
        self.assertEqual(self.client.sign_in("person@example.com", "password123"), expected)
        self.assertEqual(request.call_count, 2)
        self.assertTrue(all("sendOobCode" not in call.args[0] for call in request.call_args_list))

    @patch("src.account_manager._request_json")
    def test_signup_verification_uses_verify_email_action(self, request):
        self.client.send_verification("fresh-id-token")
        payload = request.call_args.args[1]
        self.assertEqual(payload["requestType"], "VERIFY_EMAIL")
        self.assertEqual(payload["idToken"], "fresh-id-token")

    @patch("src.account_manager._request_json")
    def test_forgot_password_uses_password_reset_action(self, request):
        self.client.send_password_reset("person@example.com")
        payload = request.call_args.args[1]
        self.assertEqual(payload["requestType"], "PASSWORD_RESET")
        self.assertEqual(payload["email"], "person@example.com")


class FrontalAuthenticationTests(unittest.TestCase):
    @staticmethod
    def _synth_3d_face(rng):
        face = rng.normal(0.0, [35.0, 45.0, 18.0], (468, 3))
        face[33] = [-43.3, -32.7, 26.0]
        face[263] = [43.3, -32.7, 26.0]
        face[1] = [0.0, 0.0, 0.0]
        return face

    @staticmethod
    def _rotate_y(face, yaw_deg):
        angle = np.deg2rad(yaw_deg)
        rot = np.array([
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ])
        return face @ rot.T

    @patch("src.authentication_manager.RegistrationManager")
    def test_authenticate_frontal_accepts_genuine_and_rejects_impostor(self, mock_reg_cls):
        rng = np.random.default_rng(101)
        grassmann = GrassmannAnalysis(subspace_dimension=5)

        genuine_face = self._synth_3d_face(rng)
        impostor_face = self._synth_3d_face(rng)

        # Enroll with 3 poses (10 frontal, 10 left, 10 right) just like RegistrationWorker
        enroll_frames = np.array([
            self._rotate_y(genuine_face, yaw) + rng.normal(0.0, 0.6, (468, 3))
            for yaw in ([0.0] * 10 + [15.0] * 10 + [-15.0] * 10)
        ])
        stored_basis = grassmann.build_subspace(enroll_frames)
        self.assertEqual(stored_basis.shape, (1404, 5))
        self.assertTrue(np.allclose(stored_basis.T @ stored_basis, np.eye(5), atol=1e-6))

        stored_emb = rng.normal(0.0, 1.0, (512,)).astype(np.float32)
        stored_emb /= np.linalg.norm(stored_emb)
        self.assertEqual(stored_emb.shape, (512,))
        self.assertTrue(np.isclose(np.linalg.norm(stored_emb), 1.0, atol=1e-5))

        mock_reg_cls.return_value.get_registered_user.return_value = {
            "user_id": "BPY12345678",
            "full_name": "Test User",
            "arcface_embedding": stored_emb,
            "grassmann_basis": stored_basis,
        }

        auth = AuthenticationManager()

        # Genuine frontal sequence (10 frames) + matching ArcFace embedding
        genuine_frontal = np.array([
            genuine_face + rng.normal(0.0, 0.6, (468, 3))
            for _ in range(10)
        ])
        ok_res = auth.authenticate_frontal("BPY12345678", stored_emb, genuine_frontal)
        self.assertTrue(ok_res["authenticated"])
        self.assertTrue(ok_res["arcface_pass"])
        self.assertTrue(ok_res["grassmann_pass"])
        self.assertGreaterEqual(ok_res["grassmann_similarity"], 0.90)

        # Impostor frontal sequence must fail Grassmann even if ArcFace matches
        impostor_frontal = np.array([
            impostor_face + rng.normal(0.0, 0.6, (468, 3))
            for _ in range(10)
        ])
        fail_res = auth.authenticate_frontal("BPY12345678", stored_emb, impostor_frontal)
        self.assertFalse(fail_res["authenticated"])
        self.assertFalse(fail_res["grassmann_pass"])
        self.assertLess(fail_res["grassmann_similarity"], auth.grassmann_threshold)

        # Impostor ArcFace embedding must fail even if Grassmann landmarks match
        impostor_emb = rng.normal(0.0, 1.0, (512,)).astype(np.float32)
        impostor_emb /= np.linalg.norm(impostor_emb)
        fail_arc_res = auth.authenticate_frontal("BPY12345678", impostor_emb, genuine_frontal)
        self.assertFalse(fail_arc_res["authenticated"])
        self.assertFalse(fail_arc_res["arcface_pass"])

    @patch("src.authentication_manager.RegistrationManager")
    def test_failed_frontal_auth_cannot_authorize_payment(self, mock_reg_cls):
        rng = np.random.default_rng(202)
        grassmann = GrassmannAnalysis(subspace_dimension=5)
        genuine_face = self._synth_3d_face(rng)
        impostor_face = self._synth_3d_face(rng)
        enroll_frames = np.array([
            self._rotate_y(genuine_face, yaw) + rng.normal(0.0, 0.6, (468, 3))
            for yaw in ([0.0] * 10 + [15.0] * 10 + [-15.0] * 10)
        ])
        stored_basis = grassmann.build_subspace(enroll_frames)
        stored_emb = rng.normal(0.0, 1.0, (512,)).astype(np.float32)
        stored_emb /= np.linalg.norm(stored_emb)

        with tempfile.TemporaryDirectory() as tmpdir:
            orig_cfg = account_module.FIREBASE_CONFIG
            account_module.FIREBASE_CONFIG = Path(tmpdir) / "no_firebase.json"
            try:
                mgr = AccountManager(Path(tmpdir) / "test.db")
                alice = mgr.create_account("Alice Test", "alice_f@example.test", "password123")
                bob = mgr.create_account("Bob Test", "bob_f@example.test", "password456")

                mock_reg_cls.return_value.get_registered_user.return_value = {
                    "user_id": alice["bio_id"],
                    "full_name": alice["full_name"],
                    "arcface_embedding": stored_emb,
                    "grassmann_basis": stored_basis,
                }
                auth = AuthenticationManager()
                impostor_frontal = np.array([
                    impostor_face + rng.normal(0.0, 0.6, (468, 3))
                    for _ in range(10)
                ])
                failed = auth.authenticate_frontal(alice["bio_id"], stored_emb, impostor_frontal)
                self.assertFalse(failed["authenticated"])

                context = f"{alice['bio_id']}|{bob['bio_id']}|1000|idem-fail"
                failed["authorization_id"] = "auth-fail"
                failed["verified_at"] = time.time()
                failed["transaction_context"] = context

                before_a = mgr.get_wallet_balance(alice["bio_id"])
                before_b = mgr.get_wallet_balance(bob["bio_id"])
                with self.assertRaises(ValueError):
                    mgr.send_money(alice["bio_id"], bob["bio_id"], 1000, "blocked", failed, "idem-fail", context)
                self.assertEqual(mgr.get_wallet_balance(alice["bio_id"]), before_a)
                self.assertEqual(mgr.get_wallet_balance(bob["bio_id"]), before_b)
            finally:
                account_module.FIREBASE_CONFIG = orig_cfg


if __name__ == "__main__":
    unittest.main(verbosity=2)
