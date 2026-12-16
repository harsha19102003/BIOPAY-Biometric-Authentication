
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken


class EncryptionManager:

    def __init__(self):

        # Store the encryption key outside the project
        self.key_directory = (
            Path.home() / ".banking_biometric_auth"
        )

        self.key_path = (
            self.key_directory / "biometric.key"
        )

        # Create the key directory if necessary
        self.key_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        # Load existing key or generate a new one
        if self.key_path.exists():

            self.key = self.key_path.read_bytes()

        else:

            self.key = Fernet.generate_key()

            # Exclusive creation prevents accidental overwriting
            with self.key_path.open("xb") as key_file:
                key_file.write(self.key)

        # Initialize Fernet encryption
        try:
            self.cipher = Fernet(self.key)

        except (ValueError, TypeError) as error:
            raise RuntimeError(
                "Invalid encryption key."
            ) from error

        print("Encryption Manager initialized successfully!")

    def encrypt(self, data: bytes) -> bytes:

        if not isinstance(data, bytes):
            raise TypeError("Input must be bytes.")

        return self.cipher.encrypt(data)

    def decrypt(self, encrypted_data: bytes) -> bytes:

        if not isinstance(encrypted_data, bytes):
            raise TypeError("Encrypted input must be bytes.")

        try:
            return self.cipher.decrypt(encrypted_data)

        except InvalidToken as error:
            raise ValueError(
                "Decryption failed. The data or encryption key "
                "may be incorrect."
            ) from error
