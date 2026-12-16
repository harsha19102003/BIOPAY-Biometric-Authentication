from src.authentication_manager import AuthenticationManager

print("\n================================")
print(" BIOMETRIC MATCHING TEST")
print("================================")

app = AuthenticationManager()

# Your previously registered User ID
user_id = input("\nEnter registered User ID: ").strip()

# Retrieve stored biometric templates
templates = app.registration_manager.get_registered_user(user_id)

if templates is None:
    print("\nUser not found in database.")

else:
    print("\nUser retrieved:", templates["full_name"])

    # Compare the stored templates against themselves
    result = app.compare_templates(
        user_id=user_id,
        live_embedding=templates["arcface_embedding"],
        live_basis=templates["grassmann_basis"]
    )

    print("\n========== MATCHING RESULTS ==========")

    print(
        "ArcFace Similarity:",
        round(result["arcface_similarity"], 6)
    )

    print(
        "Grassmann Similarity:",
        round(result["grassmann_similarity"], 6)
    )

    print(
        "Grassmann Projection Distance:",
        round(result["grassmann_projection_distance"], 6)
    )

    print(
        "Principal Angles:",
        result["principal_angles_degrees"]
    )

    print("\nSelf-matching test completed!")