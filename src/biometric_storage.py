
import io
import numpy as np

from src.database_manager import DatabaseManager
from src.encryption_manager import EncryptionManager


class BiometricStorage:

    def __init__(self):

        self.database = DatabaseManager()
        self.encryption = EncryptionManager()

        print("Biometric Storage initialized successfully!")

    @staticmethod
    def _serialize_array(array):

        buffer = io.BytesIO()

        np.save(
            buffer,
            array,
            allow_pickle=False
        )

        return buffer.getvalue()

    @staticmethod
    def _deserialize_array(data):

        buffer = io.BytesIO(data)

        return np.load(
            buffer,
            allow_pickle=False
        )

    def register_user(
        self,
        user_id,
        full_name,
        arcface_embedding,
        grassmann_basis,
        consent_given
    ):

        # Convert templates into NumPy arrays
        arcface_embedding = np.asarray(
            arcface_embedding,
            dtype=np.float32
        )

        grassmann_basis = np.asarray(
            grassmann_basis,
            dtype=np.float32
        )

        # Validate ArcFace template
        if arcface_embedding.shape != (512,):
            raise ValueError(
                "ArcFace embedding must have 512 values."
            )

        # Validate Grassmann template
        if grassmann_basis.shape != (1404, 5):
            raise ValueError(
                "Grassmann basis must have shape (1404, 5)."
            )

        if not np.all(np.isfinite(arcface_embedding)):
            raise ValueError("Invalid ArcFace values.")

        if not np.all(np.isfinite(grassmann_basis)):
            raise ValueError("Invalid Grassmann values.")

        # Verify ArcFace normalization
        embedding_norm = np.linalg.norm(arcface_embedding)

        if not np.isclose(embedding_norm, 1.0, atol=1e-4):
            raise ValueError(
                "ArcFace embedding is not normalized."
            )

        # Serialize both templates
        arcface_bytes = self._serialize_array(
            arcface_embedding
        )

        grassmann_bytes = self._serialize_array(
            grassmann_basis
        )

        # Encrypt serialized templates
        encrypted_arcface = self.encryption.encrypt(
            arcface_bytes
        )

        encrypted_grassmann = self.encryption.encrypt(
            grassmann_bytes
        )

        # Store encrypted templates in SQLite
        return self.database.create_user(
            user_id=user_id,
            full_name=full_name,
            encrypted_arcface=encrypted_arcface,
            encrypted_grassmann=encrypted_grassmann,
            arcface_version="ArcFace-w600k_r50-v1",
            grassmann_version="Grassmann-SVD-k5-v1",
            consent_given=consent_given
        )

    def replace_user_templates(
        self,
        user_id,
        full_name,
        arcface_embedding,
        grassmann_basis,
        consent_given
    ):
        """Replace one user's templates only after a complete new capture succeeds."""
        import sqlite3
        from datetime import datetime, timezone

        if consent_given is not True:
            raise ValueError("Explicit user consent is required.")

        arcface_embedding = np.asarray(arcface_embedding, dtype=np.float32)
        grassmann_basis = np.asarray(grassmann_basis, dtype=np.float32)

        if arcface_embedding.shape != (512,):
            raise ValueError("ArcFace embedding must have 512 values.")
        if grassmann_basis.shape != (1404, 5):
            raise ValueError("Grassmann basis must have shape (1404, 5).")
        if not np.all(np.isfinite(arcface_embedding)):
            raise ValueError("Invalid ArcFace values.")
        if not np.all(np.isfinite(grassmann_basis)):
            raise ValueError("Invalid Grassmann values.")
        if not np.isclose(np.linalg.norm(arcface_embedding), 1.0, atol=1e-4):
            raise ValueError("ArcFace embedding is not normalized.")

        encrypted_arcface = self.encryption.encrypt(
            self._serialize_array(arcface_embedding)
        )
        encrypted_grassmann = self.encryption.encrypt(
            self._serialize_array(grassmann_basis)
        )
        updated_at = datetime.now(timezone.utc).isoformat()

        with sqlite3.connect(self.database.database_path, timeout=15) as connection:
            cursor = connection.execute(
                """UPDATE users
                   SET full_name = ?, arcface_template = ?, grassmann_template = ?,
                       arcface_model_version = ?, grassmann_method_version = ?,
                       consent_given = 1, created_at = ?
                   WHERE user_id = ?""",
                (full_name.strip(), encrypted_arcface, encrypted_grassmann,
                 "ArcFace-w600k_r50-v1", "Grassmann-SVD-k5-v1", updated_at, user_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("Existing biometric profile was not found; replacement was not performed.")
            connection.commit()

        return True

    def get_templates(self, user_id):

        user = self.database.get_user(user_id)

        if user is None:
            return None

        # Decrypt the stored templates
        arcface_bytes = self.encryption.decrypt(
            user["arcface_template"]
        )

        grassmann_bytes = self.encryption.decrypt(
            user["grassmann_template"]
        )

        # Restore NumPy arrays
        embedding = self._deserialize_array(
            arcface_bytes
        )

        basis = self._deserialize_array(
            grassmann_bytes
        )

        # Validate restored templates
        if embedding.shape != (512,):
            raise ValueError("Stored ArcFace template is invalid.")

        if basis.shape != (1404, 5):
            raise ValueError("Stored Grassmann template is invalid.")

        if not np.all(np.isfinite(embedding)):
            raise ValueError("Stored ArcFace values are invalid.")

        if not np.all(np.isfinite(basis)):
            raise ValueError("Stored Grassmann values are invalid.")

        return {
            "user_id": user["user_id"],
            "full_name": user["full_name"],
            "arcface_embedding": embedding,
            "grassmann_basis": basis,
            "created_at": user["created_at"]
        }
