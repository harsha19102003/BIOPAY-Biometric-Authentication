
import numpy as np

from src.grassmann_analysis import GrassmannAnalysis


print("Starting Grassmann mathematics test...")

# Initialize Grassmann Analysis
grassmann = GrassmannAnalysis(
    subspace_dimension=5
)

# Generate 30 synthetic frames
# Each frame contains 468 landmarks with 3 coordinates
rng = np.random.default_rng(42)

landmark_sequence = rng.random(
    (30, 468, 3)
).astype(np.float64)

print("\nSynthetic landmark data created!")
print("Number of frames:", landmark_sequence.shape[0])
print("Landmark data shape:", landmark_sequence.shape)

# Build the Grassmann subspace
basis = grassmann.build_subspace(
    landmark_sequence
)

print("\nChecking orthonormality...")

# A valid orthonormal basis should satisfy B.T @ B = Identity
identity_matrix = np.eye(5)

orthogonality_check = basis.T @ basis

print(
    "Orthonormal basis:",
    np.allclose(
        orthogonality_check,
        identity_matrix,
        atol=1e-6
    )
)

# Compare the subspace with itself
results = grassmann.compare_subspaces(
    basis,
    basis
)

print("\nSelf-comparison results:")

print(
    "Principal angles:",
    results["principal_angles_degrees"]
)

print(
    "Subspace similarity:",
    results["subspace_similarity"]
)

print(
    "Projection distance:",
    results["projection_distance"]
)

print("\nGrassmann mathematics test completed!")
