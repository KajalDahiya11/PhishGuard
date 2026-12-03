from typing import List, Optional

from pydantic import BaseModel, Field


class EmailRequest(BaseModel):
    subject: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)
    urls: Optional[List[str]] = Field(default_factory=list)


class PredictionResponse(BaseModel):
    predicted_class: str
    probabilities: dict
    risk_level: str
    explanation: List[str]
    alert: str
    suspicious_terms: List[str]
