
from src.database_manager import DatabaseManager
from src.encryption_manager import EncryptionManager


# Initialize components
database = DatabaseManager()
encryption = EncryptionManager()

# Use a dummy test account
test_id = "TEST-USER-001"

# Remove previous test record, if present
database.delete_user(test_id)

# Create dummy template data
arcface_data = b"Dummy ArcFace template"
grassmann_data = b"Dummy Grassmann template"

# Encrypt both templates
encrypted_arcface = encryption.encrypt(arcface_data)
encrypted_grassmann = encryption.encrypt(grassmann_data)

# Register test user
database.create_user(
    user_id=test_id,
    full_name="Test User",
    encrypted_arcface=encrypted_arcface,
    encrypted_grassmann=encrypted_grassmann,
    arcface_version="ArcFace-w600k_r50-v1",
    grassmann_version="Grassmann-SVD-v1",
    consent_given=True
)

# Retrieve test user
user = database.get_user(test_id)

print("\nDatabase test results:")

if user:

    print("User found:", user["full_name"])

    # Decrypt stored templates
    restored_arcface = encryption.decrypt(
        user["arcface_template"]
    )

    restored_grassmann = encryption.decrypt(
        user["grassmann_template"]
    )

    print(
        "ArcFace template restored:",
        restored_arcface == arcface_data
    )

    print(
        "Grassmann template restored:",
        restored_grassmann == grassmann_data
    )

    print(
        "Consent recorded:",
        bool(user["consent_given"])
    )

    print("\nDatabase test PASSED!")

else:

    print("Database test FAILED!")

# Remove dummy test account
database.delete_user(test_id)

print("Dummy test account removed.")
