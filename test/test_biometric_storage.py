
import numpy as np

from src.biometric_storage import BiometricStorage


storage = BiometricStorage()

# Generate dummy ArcFace embedding
rng = np.random.default_rng(42)

embedding = rng.normal(size=512).astype(np.float32)

# Normalize embedding
embedding /= np.linalg.norm(embedding)

# Generate a valid orthonormal Grassmann basis
random_matrix = rng.normal(size=(1404, 5))

grassmann_basis, _ = np.linalg.qr(random_matrix)

grassmann_basis = grassmann_basis.astype(np.float32)

test_id = "TEST-BIOMETRIC-001"

# Remove previous test account
storage.database.delete_user(test_id)

# Register dummy biometric templates
storage.register_user(
    user_id=test_id,
    full_name="Biometric Test User",
    arcface_embedding=embedding,
    grassmann_basis=grassmann_basis,
    consent_given=True
)

print("\nRetrieving stored biometric templates...")

# Retrieve and decrypt
restored = storage.get_templates(test_id)

print("\nStorage test results:")

print(
    "ArcFace shape:",
    restored["arcface_embedding"].shape
)

print(
    "Grassmann shape:",
    restored["grassmann_basis"].shape
)

print(
    "ArcFace preserved:",
    np.allclose(
        embedding,
        restored["arcface_embedding"]
    )
)

print(
    "Grassmann preserved:",
    np.allclose(
        grassmann_basis,
        restored["grassmann_basis"]
    )
)

# Clean up dummy account
storage.database.delete_user(test_id)

print("\nBiometric storage test completed!")
