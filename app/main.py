import logging
import joblib

from contextlib import asynccontextmanager
from app.schemas import (
    PredictionRequest,
    PredictionResponse,
)
from fastapi import FastAPI, HTTPException, Request

from app.config import settings

from app.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse
)


# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# Global model reference
model = None


# Load model during application startup
@asynccontextmanager
async def lifespan(app: FastAPI):

    global model

    try:

        logger.info("Loading spam classification model...")

        model = joblib.load(settings.MODEL_PATH)

        logger.info("Model loaded successfully")

    except Exception:

        logger.exception("Model loading failed")

        raise RuntimeError("Unable to load ML model")

    yield

    logger.info("Shutting down Spam Detection API")


# Initialize FastAPI
app = FastAPI(

    title=settings.APP_NAME,

    version=settings.APP_VERSION,

    description="Production-oriented Spam Classification API",

    lifespan=lifespan

)


def predict_message(text: str):

    try:

        prediction = model.predict([text])[0]

        probabilities = model.predict_proba([text])[0]

        classes = model.classes_

        spam_index = list(classes).index("spam")

        spam_probability = float(
            probabilities[spam_index]
        )

        is_spam = prediction == "spam"

        return PredictionResponse(

            text=text,

            prediction=prediction,

            spam_probability=round(spam_probability, 4),

            is_spam=is_spam

        )

    except Exception:

        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error"
        )


# Root endpoint
@app.get("/")
async def root():

    return {

        "message": "Spam Detection API is running",

        "version": settings.APP_VERSION

    }


# Health check
@app.get("/health")
async def health_check():

    return {

        "status": "healthy" if model is not None else "unhealthy",

        "model_loaded": model is not None

    }


# Model information
@app.get("/model-info")
async def model_info():

    if model is None:

        raise HTTPException(
            status_code=503,
            detail="Model not loaded"
        )

    return {

        "model_type": type(
            model.named_steps["classifier"]
        ).__name__,

        "vectorizer": type(
            model.named_steps["tfidf"]
        ).__name__,

        "classes": list(model.classes_),

        "version": settings.APP_VERSION

    }


# Single prediction endpoint
@app.post(
    "/predict",
    response_model=PredictionResponse
)
async def predict(request: PredictionRequest):

    if model is None:

        raise HTTPException(
            status_code=503,
            detail="Model unavailable"
        )

    logger.info("Received prediction request")

    return predict_message(request.text)


# Batch prediction endpoint
@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse
)
async def predict_batch(request: BatchPredictionRequest):

    if model is None:

        raise HTTPException(
            status_code=503,
            detail="Model unavailable"
        )

    predictions = []

    for text in request.texts:

        text = text.strip()

        if not text or len(text) > settings.MAX_TEXT_LENGTH:

            raise HTTPException(
                status_code=422,
                detail="Invalid text in batch request"
            )

        predictions.append(
            predict_message(text)
        )

    return BatchPredictionResponse(
        predictions=predictions
    )
