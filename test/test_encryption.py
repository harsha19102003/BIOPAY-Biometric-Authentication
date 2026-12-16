
from src.encryption_manager import EncryptionManager


# Initialize encryption
encryption = EncryptionManager()

# Original test data
original_data = b"Banking Biometric Authentication Test"

# Encrypt the data
encrypted_data = encryption.encrypt(original_data)

# Decrypt the data
decrypted_data = encryption.decrypt(encrypted_data)

print("\nEncryption test results:")

print("Original data:", original_data)
print("Encrypted successfully:", encrypted_data != original_data)
print("Decrypted successfully:", decrypted_data == original_data)

if decrypted_data == original_data:
    print("\nEncryption test PASSED!")
else:
    print("\nEncryption test FAILED!")
