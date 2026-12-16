from pydantic import BaseModel, Field, field_validator

from typing import List


class PredictionRequest(BaseModel):

    text: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Text message to classify"
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):

        value = value.strip()

        if not value:
            raise ValueError("Text cannot be empty")

        return value


class PredictionResponse(BaseModel):

    text: str

    prediction: str

    spam_probability: float

    is_spam: bool


class BatchPredictionRequest(BaseModel):

    texts: List[str] = Field(
        ...,
        min_length=1,
        max_length=32
    )


class BatchPredictionResponse(BaseModel):

    predictions: List[PredictionResponse]
