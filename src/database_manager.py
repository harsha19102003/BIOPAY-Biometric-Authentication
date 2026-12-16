
import sqlite3

from pathlib import Path
from contextlib import closing
from datetime import datetime, timezone


class DatabaseManager:

    def __init__(self, database_path=None):

        # Locate the database folder in the project root
        project_root = Path(__file__).resolve().parent.parent

        self.database_directory = project_root / "database"

        self.database_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        if database_path is None:
            database_path = (
                self.database_directory / "biometric.db"
            )

        self.database_path = Path(database_path)

        # Create the database and its tables
        self.initialize_database()

    def initialize_database(self):

        with closing(
            sqlite3.connect(self.database_path)
        ) as connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS users (

                    user_id TEXT PRIMARY KEY,

                    full_name TEXT NOT NULL,

                    arcface_template BLOB NOT NULL,

                    grassmann_template BLOB NOT NULL,

                    arcface_model_version TEXT NOT NULL,

                    grassmann_method_version TEXT NOT NULL,

                    consent_given INTEGER NOT NULL
                        CHECK(consent_given IN (0, 1)),

                    created_at TEXT NOT NULL
                )
            """)

            connection.commit()

        print("Biometric database initialized successfully!")

    def create_user(
        self,
        user_id,
        full_name,
        encrypted_arcface,
        encrypted_grassmann,
        arcface_version,
        grassmann_version,
        consent_given
    ):

        # Validate basic user information
        if not user_id or not user_id.strip():
            raise ValueError("User ID cannot be empty.")

        if not full_name or not full_name.strip():
            raise ValueError("Full name cannot be empty.")

        if not isinstance(encrypted_arcface, bytes) or not encrypted_arcface:
            raise TypeError(
                "ArcFace template must be encrypted bytes."
            )

        if not isinstance(encrypted_grassmann, bytes) or not encrypted_grassmann:
            raise TypeError(
                "Grassmann template must be encrypted bytes."
            )

        if not consent_given:
            raise ValueError(
                "User consent is required before biometric storage."
            )

        created_at = datetime.now(
            timezone.utc
        ).isoformat()

        try:

            with closing(
                sqlite3.connect(self.database_path)
            ) as connection:

                connection.execute("""
                    INSERT INTO users (
                        user_id,
                        full_name,
                        arcface_template,
                        grassmann_template,
                        arcface_model_version,
                        grassmann_method_version,
                        consent_given,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    user_id.strip(),
                    full_name.strip(),
                    encrypted_arcface,
                    encrypted_grassmann,
                    arcface_version,
                    grassmann_version,
                    1,
                    created_at
                ))

                connection.commit()

            print(f"User {user_id} registered successfully!")

            return True

        except sqlite3.IntegrityError as error:

            raise ValueError(
                f"User ID '{user_id}' already exists."
            ) from error

    def get_user(self, user_id):

        with closing(
            sqlite3.connect(self.database_path)
        ) as connection:

            connection.row_factory = sqlite3.Row

            cursor = connection.execute("""
                SELECT *
                FROM users
                WHERE user_id = ?
            """, (user_id,))

            row = cursor.fetchone()

            if row is None:
                return None

            return dict(row)

    def user_exists(self, user_id):

        return self.get_user(user_id) is not None

    def list_users(self):

        with closing(
            sqlite3.connect(self.database_path)
        ) as connection:

            connection.row_factory = sqlite3.Row

            cursor = connection.execute("""
                SELECT user_id, full_name, created_at
                FROM users
                ORDER BY created_at DESC
            """)

            return [
                dict(row) for row in cursor.fetchall()
            ]

    def delete_user(self, user_id):

        with closing(
            sqlite3.connect(self.database_path)
        ) as connection:

            cursor = connection.execute("""
                DELETE FROM users
                WHERE user_id = ?
            """, (user_id,))

            connection.commit()

            return cursor.rowcount > 0

    def search_users(self, query):

        query = query.strip()

        if not query:
            return self.list_users()

        pattern = f"%{query}%"

        with closing(sqlite3.connect(self.database_path)) as connection:

            connection.row_factory = sqlite3.Row

            cursor = connection.execute("""
                SELECT user_id, full_name, created_at
                FROM users
                WHERE user_id LIKE ? COLLATE NOCASE
                   OR full_name LIKE ? COLLATE NOCASE
                ORDER BY created_at DESC
            """, (pattern, pattern))

            return [dict(row) for row in cursor.fetchall()]

    def get_user_details(self, user_id):

        with closing(sqlite3.connect(self.database_path)) as connection:

            connection.row_factory = sqlite3.Row

            cursor = connection.execute("""
                SELECT *
                FROM users
                WHERE user_id = ?
            """, (user_id,))

            row = cursor.fetchone()

            return dict(row) if row else None

    def update_full_name(self, user_id, new_name):

        new_name = new_name.strip()

        if not new_name:
            raise ValueError("Full name cannot be empty.")

        with closing(sqlite3.connect(self.database_path)) as connection:

            cursor = connection.execute("""
                UPDATE users
                SET full_name = ?
                WHERE user_id = ?
            """, (new_name, user_id))

            connection.commit()

            return cursor.rowcount > 0

    def update_user_id(self, old_user_id, new_user_id):

        old_user_id = old_user_id.strip()
        new_user_id = new_user_id.strip()

        if not new_user_id:
            raise ValueError("New User ID cannot be empty.")

        try:

            with closing(sqlite3.connect(self.database_path)) as connection:

                cursor = connection.execute("""
                    UPDATE users
                    SET user_id = ?
                    WHERE user_id = ?
                """, (new_user_id, old_user_id))

                connection.commit()

                return cursor.rowcount > 0

        except sqlite3.IntegrityError as error:

            raise ValueError(
                f"User ID '{new_user_id}' already exists."
            ) from error
