import os


class Settings:

    APP_NAME = "Spam Detection API"

    APP_VERSION = "1.0.0"

    MODEL_PATH = os.getenv(
        "MODEL_PATH",
        "models/spam_classifier.joblib"
    )

    MAX_TEXT_LENGTH = 10000

    MAX_BATCH_SIZE = 32


settings = Settings()
