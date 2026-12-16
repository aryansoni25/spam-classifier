import os
import logging
import joblib

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


DATA_PATH = "data/spam.csv"
MODEL_PATH = "models/spam_classifier.joblib"


def load_data():

    logger.info("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    required_columns = {"label", "message"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Dataset must contain label and message columns"
        )

    df = df[["label", "message"]].dropna()

    df["label"] = (
        df["label"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["message"] = (
        df["message"]
        .astype(str)
        .str.strip()
    )

    df = df[df["message"] != ""]

    label_mapping = {
        "ham": "not_spam",
        "not spam": "not_spam",
        "not_spam": "not_spam",
        "0": "not_spam",
        "spam": "spam",
        "1": "spam"
    }

    df["label"] = df["label"].map(label_mapping)

    df = df.dropna(subset=["label"])

    if df["label"].nunique() != 2:
        raise ValueError("Dataset must contain both classes")

    logger.info(f"Dataset loaded: {len(df)} records")

    return df


def train_model():

    df = load_data()

    X = df["message"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    logger.info("Building ML pipeline...")

    pipeline = Pipeline([

        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                stop_words="english",
                ngram_range=(1, 2),
                max_features=10000,
                min_df=2,
                max_df=0.95,
                sublinear_tf=True
            )
        ),

        (
            "classifier",
            LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )

    ])

    logger.info("Training model...")

    pipeline.fit(X_train, y_train)

    logger.info("Model training completed")

    # Predictions
    y_pred = pipeline.predict(X_test)

    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        pos_label="spam",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        pos_label="spam",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        pos_label="spam",
        zero_division=0
    )

    logger.info("Model Evaluation")

    logger.info(f"Accuracy: {accuracy:.4f}")
    logger.info(f"Precision: {precision:.4f}")
    logger.info(f"Recall: {recall:.4f}")
    logger.info(f"F1 Score: {f1:.4f}")

    print("\nClassification Report")

    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

    print("Confusion Matrix")

    print(confusion_matrix(
        y_test,
        y_pred,
        labels=["not_spam", "spam"]
    ))

    # Save model
    os.makedirs("models", exist_ok=True)

    joblib.dump(pipeline, MODEL_PATH)

    logger.info(f"Model saved at {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
