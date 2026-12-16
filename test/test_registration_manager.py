
import numpy as np

from src.registration_manager import RegistrationManager


# Initialize registration manager
manager = RegistrationManager()

rng = np.random.default_rng(42)

# Generate a dummy normalized ArcFace embedding
embedding = rng.normal(size=512).astype(np.float32)
embedding /= np.linalg.norm(embedding)

# Generate a dummy orthonormal Grassmann basis
random_matrix = rng.normal(size=(1404, 5))

grassmann_basis, _ = np.linalg.qr(random_matrix)
grassmann_basis = grassmann_basis.astype(np.float32)

test_id = "REGISTRATION-TEST-001"

# Remove an old test account if present
if manager.user_exists(test_id):
    manager.delete_user(test_id)

try:

    # Register test user
    manager.register_user(
        user_id=test_id,
        full_name="Registration Test User",
        arcface_embedding=embedding,
        grassmann_basis=grassmann_basis,
        consent_given=True
    )

    print("\nRetrieving registered user...")

    user = manager.get_registered_user(test_id)

    print("User ID:", user["user_id"])
    print("Name:", user["full_name"])

    print(
        "ArcFace dimensions:",
        user["arcface_embedding"].shape
    )

    print(
        "Grassmann dimensions:",
        user["grassmann_basis"].shape
    )

    print("\nRegistration test PASSED!")

finally:

    # Remove the temporary test account
    manager.delete_user(test_id)

    print("Temporary registration removed.")
