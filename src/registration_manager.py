
from src.biometric_storage import BiometricStorage


class RegistrationManager:

    def __init__(self):

        self.storage = BiometricStorage()

        print("Registration Manager initialized successfully!")

    def register_user(
        self,
        user_id,
        full_name,
        arcface_embedding,
        grassmann_basis,
        consent_given
    ):

        # Validate user consent
        if consent_given is not True:
            raise ValueError(
                "Explicit user consent is required."
            )

        # Check whether the user is already registered
        if self.storage.database.user_exists(user_id):

            raise ValueError(
                f"User ID '{user_id}' is already registered."
            )

        # Save encrypted biometric templates
        result = self.storage.register_user(
            user_id=user_id,
            full_name=full_name,
            arcface_embedding=arcface_embedding,
            grassmann_basis=grassmann_basis,
            consent_given=True
        )

        print("\nUser registration completed!")

        return result

    def get_registered_user(self, user_id):

        # Retrieve and decrypt stored templates
        return self.storage.get_templates(user_id)

    def get_all_users(self):

        return self.storage.database.list_users()

    def user_exists(self, user_id):

        return self.storage.database.user_exists(user_id)

    def delete_user(self, user_id):

        return self.storage.database.delete_user(user_id)
    def search_users(self, query):

        return self.storage.database.search_users(query)

    def get_user_details(self, user_id):

        return self.storage.database.get_user_details(user_id)

    def update_full_name(self, user_id, new_name):

        return self.storage.database.update_full_name(
            user_id,
            new_name
        )

    def update_user_id(self, old_user_id, new_user_id):

        return self.storage.database.update_user_id(
            old_user_id,
            new_user_id
        )

    def replace_user(
        self,
        user_id,
        full_name,
        arcface_embedding,
        grassmann_basis,
        consent_given
    ):
        if consent_given is not True:
            raise ValueError("Explicit user consent is required.")
        if not self.storage.database.user_exists(user_id):
            raise ValueError("No existing biometric profile is available to replace.")
        return self.storage.replace_user_templates(
            user_id=user_id,
            full_name=full_name,
            arcface_embedding=arcface_embedding,
            grassmann_basis=grassmann_basis,
            consent_given=True,
        )
